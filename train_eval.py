"""
Command-line training and evaluation entry point for ECMS-KD.
Supports both real preprocessed `.pkl` datasets and synthetic multimodal data across all paper settings:
- Joint training from scratch ('joint', default 50 epochs) and two-stage pretrained-and-frozen teacher
  ('frozen_teacher', 50 + 50 epochs, Table IX)
- All six missing-modality substitution strategies in Table X (--sub-mode)
- Binary polarity (CMU-MOSI/MOSEI), 7-class intensity (Acc-7/MAE/Corr), and 4-class emotion (IEMOCAP)

Example usage:
    # Fast 5-epoch verification run on synthetic data
    python train_eval.py --synthetic --epochs 5 --endpoint-epochs 10

    # Full 50-epoch paper configuration on a preprocessed CMU-MOSI .pkl file
    python train_eval.py --data-pkl path/to/mosi.pkl --task binary --epochs 50
"""

import argparse
import copy
import torch
import torch.nn.functional as F

from ecms_kd import (
    ECMSKD,
    ECMSKDConfig,
    create_dataloader,
    create_synthetic_mmsa_splits,
    evaluate_inter_modality,
    evaluate_intra_modality,
    fit_length_endpoint_branch,
    load_msa_pickle_dataset,
    sample_training_masks,
    train_joint_ecms_kd,
)
from ecms_kd.losses import compute_total_ecms_kd_loss
from ecms_kd.trainer import _move_batch_to_device


def train_two_stage_frozen_teacher(
    model: ECMSKD,
    train_loader,
    val_loader,
    epochs: int,
    device: torch.device,
    seed: int = 42,
) -> None:
    """
    Two-stage pretrained-and-frozen teacher comparison strategy (Sec. IV-D & Table IX):
    Stage 1: Pretrain the teacher branch on complete modalities for `epochs` epochs (including W_e^t);
    Stage 2: Freeze all teacher parameters and train the student branch under missing modalities for `epochs` epochs.
    """
    cfg = model.config
    model.to(device)

    # --- Stage 1: Teacher Pretraining ---
    print(f"\n[Stage 1/2] Pretraining full-modality teacher branch ({epochs} epochs)...")
    tea_opt = torch.optim.Adam(model.teacher.parameters(), lr=cfg.lr)
    tea_sched = torch.optim.lr_scheduler.CosineAnnealingLR(tea_opt, T_max=max(1, epochs))
    best_tea_loss = float("inf")
    best_tea_state = copy.deepcopy(model.teacher.state_dict())

    for ep in range(1, epochs + 1):
        model.teacher.train()
        tot_loss, n_cnt = 0.0, 0
        for raw_batch in train_loader:
            batch = _move_batch_to_device(raw_batch, device)
            tea_opt.zero_grad()
            t_out = model.teacher(batch["inputs"], batch["valid_masks"])
            loss_t = F.cross_entropy(t_out["logits"], batch["labels"])
            loss_t.backward()
            tea_opt.step()
            tot_loss += float(loss_t.item()) * batch["labels"].size(0)
            n_cnt += batch["labels"].size(0)
        tea_sched.step()
        avg_l = tot_loss / max(1, n_cnt)
        if avg_l <= best_tea_loss:
            best_tea_loss = avg_l
            best_tea_state = copy.deepcopy(model.teacher.state_dict())
        print(f"  [Teacher Epoch {ep:02d}/{epochs:02d}] L_tea = {avg_l:.4f}")

    model.teacher.load_state_dict(best_tea_state)
    for p in model.teacher.parameters():
        p.requires_grad = False
    model.teacher.eval()

    # --- Stage 2: Student Distillation with Frozen Teacher ---
    print(f"\n[Stage 2/2] Freezing teacher and training incomplete-modality student ({epochs} epochs)...")
    ep_ids = {id(p) for p in model.student.endpoint_branch.parameters()}
    stu_params = [p for p in model.student.parameters() if id(p) not in ep_ids]
    stu_opt = torch.optim.Adam(stu_params, lr=cfg.lr)
    stu_sched = torch.optim.lr_scheduler.CosineAnnealingLR(stu_opt, T_max=max(1, epochs))

    rng = torch.Generator(device=device)
    rng.manual_seed(seed)
    best_val_f1 = -1.0
    best_stu_state = copy.deepcopy(model.student.state_dict())

    for ep in range(1, epochs + 1):
        model.student.train()
        tot_stu, steps = 0.0, 0
        for raw_batch in train_loader:
            batch = _move_batch_to_device(raw_batch, device)
            _, _, eff_masks = sample_training_masks(
                batch["valid_masks"], cfg.p_full, cfg.enable_frame_masking, rng
            )
            stu_opt.zero_grad()
            with torch.no_grad():
                t_out = model.teacher(batch["inputs"], batch["valid_masks"])
            s_out = model.student(batch["inputs"], batch["valid_masks"], eff_masks)
            loss_pack = compute_total_ecms_kd_loss(
                {"teacher": t_out, "student": s_out},
                batch["valid_masks"],
                eff_masks,
                batch["labels"],
                cfg,
                epoch=ep,
                train_teacher=False,
            )
            loss_pack["l_stu"].backward()
            stu_opt.step()
            tot_stu += float(loss_pack["l_stu"].item())
            steps += 1
        stu_sched.step()
        val_res = evaluate_inter_modality(model.student, val_loader, device=device)
        val_f1 = val_res["Avg."]["weighted_f1"]
        if val_f1 >= best_val_f1:
            best_val_f1 = val_f1
            best_stu_state = copy.deepcopy(model.student.state_dict())
        print(
            f"  [Student Epoch {ep:02d}/{epochs:02d}] "
            f"L_stu = {tot_stu / max(1, steps):.4f} | Val Avg F1 = {val_f1:.2f}%"
        )

    model.student.load_state_dict(best_stu_state)


def main() -> None:
    parser = argparse.ArgumentParser(description="ECMS-KD Training and Evaluation CLI")
    parser.add_argument("--data-pkl", type=str, default=None, help="Path to preprocessed .pkl dataset")
    parser.add_argument("--synthetic", action="store_true", help="Use built-in synthetic multimodal dataset")
    parser.add_argument(
        "--task", choices=["binary", "seven_class", "iemocap"], default="binary"
    )
    parser.add_argument(
        "--strategy", choices=["joint", "frozen_teacher"], default="joint"
    )
    parser.add_argument(
        "--sub-mode",
        choices=["ecms", "ecms_no_pos", "fwfr", "unaligned", "learnable_token", "zero"],
        default="ecms",
    )
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--endpoint-epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save-student", type=str, default=None, help="Output path for standalone student weights")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    num_classes = {"binary": 2, "iemocap": 4, "seven_class": 7}[args.task]
    cfg = ECMSKDConfig(
        num_classes=num_classes,
        substitution_mode=args.sub_mode,
        lr=args.lr,
        batch_size=args.batch_size,
        epochs=args.epochs,
        endpoint_epochs=args.endpoint_epochs,
    )

    if args.data_pkl is not None:
        train_ds = load_msa_pickle_dataset(args.data_pkl, "train", task=args.task)
        val_ds = load_msa_pickle_dataset(args.data_pkl, "valid", task=args.task)
        test_ds = load_msa_pickle_dataset(args.data_pkl, "test", task=args.task)
    else:
        train_ds, val_ds, test_ds = create_synthetic_mmsa_splits(
            num_train=160, num_val=64, num_test=64, task=args.task, seed=args.seed
        )

    train_loader = create_dataloader(train_ds, batch_size=cfg.batch_size, shuffle=True)
    val_loader = create_dataloader(val_ds, batch_size=cfg.batch_size, shuffle=False)
    test_loader = create_dataloader(test_ds, batch_size=cfg.batch_size, shuffle=False)

    model = ECMSKD(cfg).to(device)
    print(
        f"ECMS-KD initialized | task={args.task} (C={num_classes}) | sub_mode={args.sub_mode} | "
        f"student_deployed_params={model.student.deployed_parameter_count():,}"
    )

    if args.strategy == "joint":
        train_joint_ecms_kd(
            model, train_loader, val_loader, epochs=cfg.epochs, device=device, seed=args.seed
        )
    else:
        train_two_stage_frozen_teacher(
            model, train_loader, val_loader, epochs=cfg.epochs, device=device, seed=args.seed
        )

    fit_length_endpoint_branch(
        model.student, train_loader, val_loader, epochs=cfg.endpoint_epochs, device=device
    )

    if args.save_student:
        torch.save(model.student.state_dict(), args.save_student)
        print(f"Saved standalone student checkpoint to: {args.save_student}")

    inter = evaluate_inter_modality(
        model.student,
        test_loader,
        device=device,
        compute_d_temp=True,
        compute_seven_class=(num_classes == 7),
    )
    intra = evaluate_intra_modality(model.student, test_loader, device=device)

    print("\n=== Inter-Modality Evaluation (Weighted F1 %) ===")
    for k in ["{l}", "{a}", "{v}", "{l,a}", "{l,v}", "{a,v}", "Avg.", "{l,a,v}"]:
        print(f"  {k:>7s}: {inter[k]['weighted_f1']:6.2f}%")

    print("\n=== Intra-Modality Evaluation (Weighted F1 %) ===")
    for rho, val in intra.items():
        print(f"  rho={rho:.1f}: {val['weighted_f1']:6.2f}%")


if __name__ == "__main__":
    main()
