"""
Training and evaluation protocols for ECMS-KD (Section IV-D):
1. Joint training from scratch: concurrent optimization of teacher and student with one-way gradient routing;
2. Length-only endpoint branch fitting at rho = 1.0 (freezes task checkpoint including classifier head
   and fits only e_empty and W_len via cross-entropy);
3. Inter-modality missingness evaluation ({l}, {a}, {v}, {l,a}, {l,v}, {a,v}, Avg., {l,a,v}, Table II & III);
4. Intra-modality missingness evaluation across rho in {0.1, 0.2, ..., 0.9, 1.0} (Table IV & V).
"""

import copy
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .config import MODALITY_KEYS
from .losses import compute_total_ecms_kd_loss
from .masking import (
    INTER_MODALITY_CONDITIONS,
    build_inter_modality_masks,
    build_intra_modality_masks,
    sample_training_masks,
)
from .metrics import (
    compute_class_f1_and_weighted_f1,
    compute_ece,
    compute_seven_class_metrics,
    compute_temporal_variation_batch,
)
from .model import ECMSKD, StudentModel


def _move_batch_to_device(
    batch: Dict[str, Any], device: torch.device
) -> Dict[str, Any]:
    return {
        "id": batch["id"].to(device),
        "inputs": {k: v.to(device) for k, v in batch["inputs"].items()},
        "valid_masks": {k: v.to(device) for k, v in batch["valid_masks"].items()},
        "lengths": {k: v.to(device) for k, v in batch["lengths"].items()},
        "labels": batch["labels"].to(device),
        "raw_scores": batch["raw_scores"].to(device),
    }


def train_joint_ecms_kd(
    model: ECMSKD,
    train_loader: DataLoader,
    val_loader: Optional[DataLoader] = None,
    epochs: Optional[int] = None,
    device: Optional[torch.device] = None,
    seed: int = 42,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Run joint training from scratch for ECMS-KD (Sec. IV-D):
    Uses Adam (lr=1e-4) + CosineAnnealingLR, disables L_proto during the first warm-up epoch,
    activates L_proto from epoch 2 onward, and selects the best checkpoint by validation average
    weighted F1 across the six incomplete-modality conditions.
    """
    cfg = model.config
    num_epochs = epochs if epochs is not None else cfg.epochs
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(dev)

    # Exclude the separate rho=1.0 endpoint branch during main training (fitted separately per Sec. IV-D)
    endpoint_param_ids = {id(p) for p in model.student.endpoint_branch.parameters()}
    main_params = [p for p in model.parameters() if id(p) not in endpoint_param_ids]

    optimizer = torch.optim.Adam(main_params, lr=cfg.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, num_epochs)
    )

    rng = torch.Generator(device=dev)
    rng.manual_seed(seed)

    best_val_f1 = -1.0
    best_state = copy.deepcopy(model.state_dict())
    history: List[Dict[str, Any]] = []

    for epoch in range(1, num_epochs + 1):
        model.train()
        epoch_sums: Dict[str, float] = {}
        num_batches = 0

        for raw_batch in train_loader:
            batch = _move_batch_to_device(raw_batch, dev)
            _, _, effective_masks = sample_training_masks(
                valid_masks=batch["valid_masks"],
                p_full=cfg.p_full,
                enable_frame_masking=cfg.enable_frame_masking,
                generator=rng,
            )

            optimizer.zero_grad()
            outputs = model(
                inputs=batch["inputs"],
                valid_masks=batch["valid_masks"],
                effective_masks=effective_masks,
                run_teacher=True,
            )
            loss_pack = compute_total_ecms_kd_loss(
                outputs=outputs,
                valid_masks=batch["valid_masks"],
                effective_masks=effective_masks,
                labels=batch["labels"],
                config=cfg,
                epoch=epoch,
                train_teacher=True,
            )
            loss_pack["loss"].backward()
            optimizer.step()

            for m_key, m_val in loss_pack["metrics"].items():
                if isinstance(m_val, (int, float)) and not isinstance(m_val, bool):
                    epoch_sums[m_key] = epoch_sums.get(m_key, 0.0) + float(m_val)
            num_batches += 1

        scheduler.step()
        avg_metrics = {k: v / max(1, num_batches) for k, v in epoch_sums.items()}
        avg_metrics["epoch"] = epoch
        avg_metrics["lr"] = float(scheduler.get_last_lr()[0])

        if val_loader is not None:
            val_inter = evaluate_inter_modality(model.student, val_loader, device=dev)
            val_avg_f1 = val_inter["Avg."]["weighted_f1"]
            avg_metrics["val_avg_f1"] = val_avg_f1
            if val_avg_f1 >= best_val_f1:
                best_val_f1 = val_avg_f1
                best_state = copy.deepcopy(model.state_dict())

        history.append(avg_metrics)
        if verbose:
            val_str = (
                f" | Val Avg F1: {avg_metrics['val_avg_f1']:.2f}%"
                if "val_avg_f1" in avg_metrics
                else ""
            )
            print(
                f"[Epoch {epoch:02d}/{num_epochs:02d}] "
                f"L_total={avg_metrics['total']:.4f} "
                f"(L_tea={avg_metrics['l_tea']:.4f}, L_task={avg_metrics['l_task']:.4f}, "
                f"L_ecs={avg_metrics['l_ecs']:.4f}, L_loc={avg_metrics['l_loc']:.4f}, "
                f"L_proto={avg_metrics['l_proto']:.4f}, L_bd={avg_metrics['l_bd']:.4f})"
                f"{val_str}"
            )

    if val_loader is not None:
        model.load_state_dict(best_state)

    return {"history": history, "best_val_avg_f1": best_val_f1}


def fit_length_endpoint_branch(
    student: StudentModel,
    train_loader: DataLoader,
    val_loader: Optional[DataLoader] = None,
    epochs: Optional[int] = None,
    device: Optional[torch.device] = None,
    verbose: bool = False,
) -> Dict[str, Any]:
    """
    Fit the rho = 1.0 length-only endpoint branch according to Section IV-D (p. 12):
    Freezes all task checkpoint parameters (including the student classification head W_c^s, b_c^s),
    fits only e_empty and W_len (512 parameters) by cross-entropy on valid utterance lengths
    (T_l, T_a, T_v) using Adam (lr=1e-4) and cosine annealing, and selects parameters by lowest
    validation cross-entropy.
    """
    cfg = student.config
    num_epochs = epochs if epochs is not None else cfg.endpoint_epochs
    dev = device or next(student.parameters()).device
    student.to(dev)

    # Save original requires_grad flags and freeze everything except endpoint_branch
    orig_grad_flags = {
        name: p.requires_grad for name, p in student.named_parameters()
    }
    for name, p in student.named_parameters():
        p.requires_grad = name.startswith("endpoint_branch.")

    optimizer = torch.optim.Adam(student.endpoint_branch.parameters(), lr=cfg.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, num_epochs)
    )

    best_val_ce = float("inf")
    best_ep_state = copy.deepcopy(student.endpoint_branch.state_dict())
    losses_log: List[float] = []

    student.eval()
    for epoch in range(1, num_epochs + 1):
        total_ce = 0.0
        n_samples = 0
        for raw_batch in train_loader:
            batch = _move_batch_to_device(raw_batch, dev)
            optimizer.zero_grad()
            _, logits_emp, _ = student.endpoint_branch(
                batch["lengths"], student.classifier
            )
            ce = F.cross_entropy(logits_emp, batch["labels"])
            ce.backward()
            optimizer.step()

            bs = batch["labels"].size(0)
            total_ce += float(ce.detach().item()) * bs
            n_samples += bs

        scheduler.step()
        train_ce = total_ce / max(1, n_samples)
        losses_log.append(train_ce)

        if val_loader is not None:
            val_ce = 0.0
            val_n = 0
            with torch.no_grad():
                for raw_batch in val_loader:
                    batch = _move_batch_to_device(raw_batch, dev)
                    _, logits_emp, _ = student.endpoint_branch(
                        batch["lengths"], student.classifier
                    )
                    ce = F.cross_entropy(logits_emp, batch["labels"])
                    bs = batch["labels"].size(0)
                    val_ce += float(ce.item()) * bs
                    val_n += bs
            val_ce /= max(1, val_n)
            if val_ce <= best_val_ce:
                best_val_ce = val_ce
                best_ep_state = copy.deepcopy(student.endpoint_branch.state_dict())
        else:
            best_ep_state = copy.deepcopy(student.endpoint_branch.state_dict())

        if verbose:
            print(
                f"[Endpoint Epoch {epoch:02d}/{num_epochs:02d}] "
                f"Train CE={train_ce:.4f}, Best Val CE={best_val_ce:.4f}"
            )

    student.endpoint_branch.load_state_dict(best_ep_state)
    # Restore original requires_grad flags
    for name, p in student.named_parameters():
        p.requires_grad = orig_grad_flags[name]

    return {"train_ce_history": losses_log, "best_val_ce": best_val_ce}


@torch.no_grad()
def evaluate_inter_modality(
    student: StudentModel,
    data_loader: DataLoader,
    device: Optional[torch.device] = None,
    compute_d_temp: bool = False,
    compute_seven_class: bool = False,
) -> Dict[str, Any]:
    """
    Evaluate inter-modality missingness and complete-modality conditions (Table II, III, VII, X):
    Returns metrics for { "{l}", "{a}", "{v}", "{l,a}", "{l,v}", "{a,v}", "Avg.", "{l,a,v}" }.
    Uses only the standalone StudentModel during inference (excluding the teacher branch).
    """
    dev = device or next(student.parameters()).device
    student.to(dev)
    student.eval()

    num_classes = student.config.num_classes
    results: Dict[str, Any] = {}
    d_temp_per_cond: List[float] = []

    for cond_name, retained_tuple in INTER_MODALITY_CONDITIONS.items():
        all_preds: List[np.ndarray] = []
        all_probs: List[np.ndarray] = []
        all_labels: List[np.ndarray] = []
        all_scores: List[np.ndarray] = []
        cond_seq_diffs: List[float] = []

        absent_mods = [
            MODALITY_KEYS[idx] for idx, flag in enumerate(retained_tuple) if flag == 0
        ]

        for raw_batch in data_loader:
            batch = _move_batch_to_device(raw_batch, dev)
            eff_masks = build_inter_modality_masks(batch["valid_masks"], retained_tuple)
            out = student(batch["inputs"], batch["valid_masks"], eff_masks)

            probs_np = out["probs"].cpu().numpy()
            preds_np = np.argmax(probs_np, axis=-1)
            all_probs.append(probs_np)
            all_preds.append(preds_np)
            all_labels.append(batch["labels"].cpu().numpy())
            all_scores.append(batch["raw_scores"].cpu().numpy())

            if compute_d_temp and len(absent_mods) > 0:
                cond_seq_diffs.extend(
                    compute_temporal_variation_batch(
                        out["substitute_seqs"], batch["valid_masks"], absent_mods
                    )
                )

        y_true = np.concatenate(all_labels, axis=0)
        y_pred = np.concatenate(all_preds, axis=0)
        probs_cat = np.concatenate(all_probs, axis=0)
        scores_cat = np.concatenate(all_scores, axis=0)

        cond_res = compute_class_f1_and_weighted_f1(y_true, y_pred, num_classes)
        cond_res["ece"] = compute_ece(probs_cat, y_true)

        if compute_seven_class and num_classes == 7:
            cond_res.update(compute_seven_class_metrics(probs_cat, y_true, scores_cat))

        if compute_d_temp and len(absent_mods) > 0:
            d_q = float(np.mean(cond_seq_diffs)) if len(cond_seq_diffs) > 0 else 0.0
            cond_res["d_temp"] = d_q
            d_temp_per_cond.append(d_q)

        results[cond_name] = cond_res

    # Compute arithmetic average across the six incomplete-modality conditions ("Avg.")
    incomplete_keys = ["{l}", "{a}", "{v}", "{l,a}", "{l,v}", "{a,v}"]
    avg_entry: Dict[str, Any] = {
        "weighted_f1": float(
            np.mean([results[k]["weighted_f1"] for k in incomplete_keys])
        ),
        "acc": float(np.mean([results[k]["acc"] for k in incomplete_keys])),
        "class_f1": [
            float(np.mean([results[k]["class_f1"][c] for k in incomplete_keys]))
            for c in range(num_classes)
        ],
    }
    if compute_seven_class and num_classes == 7:
        for m_name in ("acc_7", "mae", "corr"):
            avg_entry[m_name] = float(
                np.mean([results[k][m_name] for k in incomplete_keys])
            )
    if compute_d_temp and len(d_temp_per_cond) > 0:
        avg_entry["d_temp"] = float(np.mean(d_temp_per_cond))

    results["Avg."] = avg_entry
    return results


@torch.no_grad()
def evaluate_intra_modality(
    student: StudentModel,
    data_loader: DataLoader,
    ratios: Optional[List[float]] = None,
    device: Optional[torch.device] = None,
    base_seed: int = 2026,
) -> Dict[float, Dict[str, Any]]:
    """
    Evaluate intra-modality missingness across rho in {0.1, 0.2, ..., 0.9, 1.0} (Table IV & V, Sec. IV-D):
    - For rho in {0.1 .. 0.9}, reuses a fixed permutation per utterance and modality to mask the
      first floor(rho * T_k) valid positions;
    - For rho = 1.0, all valid positions are masked and StudentModel routes predictions through
      the fitted length-only endpoint branch.
    """
    if ratios is None:
        ratios = [round(0.1 * i, 1) for i in range(1, 11)]

    dev = device or next(student.parameters()).device
    student.to(dev)
    student.eval()
    num_classes = student.config.num_classes

    intra_results: Dict[float, Dict[str, Any]] = {}
    for rho in ratios:
        all_preds: List[np.ndarray] = []
        all_labels: List[np.ndarray] = []

        for raw_batch in data_loader:
            batch = _move_batch_to_device(raw_batch, dev)
            eff_masks = build_intra_modality_masks(
                valid_masks=batch["valid_masks"],
                missing_ratio=rho,
                sample_ids=batch["id"],
                base_seed=base_seed,
            )
            out = student(batch["inputs"], batch["valid_masks"], eff_masks)
            preds = torch.argmax(out["probs"], dim=-1).cpu().numpy()
            all_preds.append(preds)
            all_labels.append(batch["labels"].cpu().numpy())

        y_true = np.concatenate(all_labels, axis=0)
        y_pred = np.concatenate(all_preds, axis=0)
        intra_results[rho] = compute_class_f1_and_weighted_f1(
            y_true, y_pred, num_classes
        )

    return intra_results
