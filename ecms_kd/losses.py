"""
Loss functions and multi-level knowledge distillation objectives for ECMS-KD:
- L_ecs = L_sub + lambda_ctx * L_ctx (Sec. III-D Eq. 16 & Sec. III-E Eq. 25-26, plus FWFR ablation)
- L_loc: Local neighborhood distillation loss (Sec. III-F, Eq. 27)
- L_proto: Multi-prototype relation distillation with class-wise spherical k-means (Sec. III-G, Eq. 28-32)
- L_bd: Reliability-aware boundary distillation loss (Sec. III-H, Eq. 33-39)
- L = L_tea + L_stu with one-way gradient routing (Sec. III-I, Eq. 40-43)
"""

import math
from typing import Any, Dict, List, Tuple

import torch
import torch.nn.functional as F

from .config import ECMSKDConfig, MODALITY_KEYS


def l2_normalize_safe(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    L2 normalization with numerical safeguard: norm(v) = v / max(||v||_2, eps) (Sec. III-G).
    """
    norms = torch.linalg.vector_norm(x, ord=2, dim=-1, keepdim=True).clamp_min(eps)
    return x / norms


def compute_ecs_loss(
    student_out: Dict[str, Any],
    teacher_out: Dict[str, Any],
    valid_masks: Dict[str, torch.Tensor],
    effective_masks: Dict[str, torch.Tensor],
    config: ECMSKDConfig,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Compute emotion-conditioned substitution regularization L_ecs = L_sub + lambda_ctx * L_ctx
    (Eq. 16, Eq. 25-26). All teacher targets are detached via stop-gradient sg(.).
    """
    mode = config.substitution_mode
    z_ref = student_out["z_s"]
    zero = z_ref.sum() * 0.0

    if mode == "zero":
        return zero, {"l_sub": 0.0, "l_ctx": 0.0, "l_ecs": 0.0}

    batch_size = z_ref.size(0)
    any_obs = student_out["any_observed"]  # (B,)
    needs_sub = student_out["needs_sub_mod"]  # Dict[k, BoolTensor(B,)]

    # 1. Context alignment loss L_ctx = ||e^s - sg(e^t)||_2^2 (Eq. 16)
    if mode in {"ecms", "ecms_no_pos", "fwfr"}:
        e_s = student_out["e_s"]
        e_t = teacher_out["e_t"].detach()
        sq_diff_ctx = ((e_s - e_t) ** 2).sum(dim=-1)  # (B,)
        sq_diff_ctx = sq_diff_ctx * any_obs.to(sq_diff_ctx.dtype)
        l_ctx = sq_diff_ctx.mean()
        lambda_ctx = config.lambda_ctx
    else:
        l_ctx = zero
        lambda_ctx = 0.0

    # 2. Semantic anchor regression L_sub (Eq. 25) or frame-wise reconstruction L_rec (Sec. V-B3 FWFR)
    per_sample_sub = z_ref.new_zeros((batch_size,))
    mod_count_u = z_ref.new_zeros((batch_size,))

    if mode == "fwfr":
        for u in MODALITY_KEYS:
            active_u = any_obs & needs_sub[u]  # u in U_i
            if not active_u.any():
                continue
            miss_pos = valid_masks[u] & (~effective_masks[u])  # (B, L_u) 1 - a_{u,t}
            d_u = miss_pos.sum(dim=-1).clamp_min(1).to(z_ref.dtype)  # D_u
            h_hat_seq = student_out["substitute_seqs"][u]
            h_tea_seq = teacher_out["seq_features"][u].detach()
            frame_sq = ((h_hat_seq - h_tea_seq) ** 2).sum(dim=-1)  # (B, L_u)
            seq_loss = (frame_sq * miss_pos.to(z_ref.dtype)).sum(dim=-1) / d_u
            per_sample_sub = per_sample_sub + seq_loss * active_u.to(z_ref.dtype)
            mod_count_u = mod_count_u + active_u.to(z_ref.dtype)
    else:
        for u in MODALITY_KEYS:
            active_u = any_obs & needs_sub[u]  # u in U_i
            if not active_u.any():
                continue
            h_hat_u = student_out["anchors_hat"][u]
            h_tea_u = teacher_out["pooled_features"][u].detach()
            anchor_sq = ((h_hat_u - h_tea_u) ** 2).sum(dim=-1)  # (B,)
            per_sample_sub = per_sample_sub + anchor_sq * active_u.to(z_ref.dtype)
            mod_count_u = mod_count_u + active_u.to(z_ref.dtype)

    # Divide by |U_i| when U_i is nonempty; set L_sub = 0 when U_i is empty (Eq. 25)
    has_u = mod_count_u > 0
    per_sample_sub = torch.where(
        has_u, per_sample_sub / mod_count_u.clamp_min(1.0), torch.zeros_like(per_sample_sub)
    )
    l_sub = per_sample_sub.mean()

    l_ecs = l_sub + lambda_ctx * l_ctx
    stats = {
        "l_sub": float(l_sub.detach().item()),
        "l_ctx": float(l_ctx.detach().item()),
        "l_ecs": float(l_ecs.detach().item()),
    }
    return l_ecs, stats


def compute_local_neighborhood_loss(
    z_s: torch.Tensor,
    z_t: torch.Tensor,
    labels: torch.Tensor,
    num_neighbors: int = 3,
    tau: float = 0.07,
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    Compute local neighborhood distillation loss L_loc (Sec. III-F, Eq. 27).
    Selects up to K highest-scoring same-class teacher neighbors in the detached teacher space
    together with the paired teacher embedding as the positive set P_i.
    """
    batch_size = z_s.size(0)
    if batch_size == 0 or num_neighbors < 0:
        return z_s.sum() * 0.0

    x_t = l2_normalize_safe(z_t.detach(), eps=eps)  # (B, d) detached
    x_s = l2_normalize_safe(z_s, eps=eps)           # (B, d) student gradients retained

    with torch.no_grad():
        sim_tt = x_t @ x_t.t()  # (B, B)

    logits_st = (x_s @ x_t.t()) / tau  # (B, B)
    losses: List[torch.Tensor] = []

    for i in range(batch_size):
        same_class_mask = labels == labels[i]
        same_class_mask[i] = False
        cand_idx = torch.nonzero(same_class_mask, as_tuple=False).squeeze(-1)

        if cand_idx.numel() > 0 and num_neighbors > 0:
            k_sel = min(num_neighbors, cand_idx.numel())
            top_rel = torch.topk(sim_tt[i, cand_idx], k=k_sel, largest=True).indices
            neighbor_idx = cand_idx[top_rel]
            pos_idx = torch.cat(
                [torch.tensor([i], device=z_s.device, dtype=torch.long), neighbor_idx],
                dim=0,
            )
        else:
            pos_idx = torch.tensor([i], device=z_s.device, dtype=torch.long)

        log_num = torch.logsumexp(logits_st[i, pos_idx], dim=0)
        log_den = torch.logsumexp(logits_st[i], dim=0)
        losses.append(-(log_num - log_den))

    return torch.stack(losses).mean()


@torch.no_grad()
def _spherical_kmeans_reference_centers(
    feats_c: torch.Tensor,
    max_clusters: int = 3,
    max_iters: int = 10,
    eps: float = 1e-8,
    dup_cos_thresh: float = 1.0 - 1e-5,
) -> torch.Tensor:
    """
    Run class-wise spherical k-means on normalized detached teacher features feats_c (N_c, d)
    (Sec. III-G & Sec. IV-C):
    - Uses distinct teacher features as initial centers;
    - Excludes clusters with numerically negligible mean norms (<= eps) before normalization;
    - Merges duplicate reference directions (cosine similarity > dup_cos_thresh).
    Returns normalized reference centers p_{c,r}^t of shape (R_c, d), with 0 <= R_c <= min(max_clusters, N_c).
    """
    n_c, d = feats_c.shape
    if n_c == 0 or max_clusters <= 0:
        return feats_c.new_zeros((0, d))

    # 1. Pick up to max_clusters distinct teacher directions as initial cluster centers
    distinct_centers: List[torch.Tensor] = []
    for i in range(n_c):
        vec = feats_c[i]
        if len(distinct_centers) == 0:
            distinct_centers.append(vec)
        else:
            stacked = torch.stack(distinct_centers, dim=0)
            if float((stacked @ vec).max().item()) <= dup_cos_thresh:
                distinct_centers.append(vec)
        if len(distinct_centers) >= max_clusters:
            break

    if len(distinct_centers) == 0:
        return feats_c.new_zeros((0, d))

    centers = torch.stack(distinct_centers, dim=0)  # (K_init, d)

    prev_assign = None
    for _ in range(max_iters):
        if centers.size(0) == 0:
            break
        sim = feats_c @ centers.t()  # (N_c, K_cur)
        assign = sim.argmax(dim=-1)  # (N_c,)
        if prev_assign is not None and torch.equal(assign, prev_assign):
            break
        prev_assign = assign

        new_centers: List[torch.Tensor] = []
        for r in range(centers.size(0)):
            member_mask = assign == r
            if not member_mask.any():
                continue
            mean_vec = feats_c[member_mask].mean(dim=0)
            mean_norm = float(torch.linalg.vector_norm(mean_vec, ord=2).item())
            if mean_norm <= eps:
                continue
            unit_vec = mean_vec / mean_norm
            # Merge duplicate reference directions
            if len(new_centers) == 0:
                new_centers.append(unit_vec)
            else:
                cur_stack = torch.stack(new_centers, dim=0)
                if float((cur_stack @ unit_vec).max().item()) <= dup_cos_thresh:
                    new_centers.append(unit_vec)

        if len(new_centers) == 0:
            return feats_c.new_zeros((0, d))
        centers = torch.stack(new_centers, dim=0)

    return centers


def compute_prototype_relation_loss(
    z_s: torch.Tensor,
    z_t: torch.Tensor,
    labels: torch.Tensor,
    max_prototypes: int = 3,
    tau_p: float = 0.1,
    kmeans_iters: int = 10,
    eps: float = 1e-8,
) -> Tuple[torch.Tensor, int]:
    """
    Compute multi-prototype relation distillation loss L_proto (Sec. III-G, Eq. 28-32).

    Returns:
        loss: Scalar tensor (0 when the number of valid prototype groups N_p < 2).
        num_valid_groups: Number of valid prototype groups N_p = |G|.
    """
    zero = z_s.sum() * 0.0
    if max_prototypes <= 0 or z_s.size(0) < 2:
        return zero, 0

    z_t_det = z_t.detach()
    raw_t_norms = torch.linalg.vector_norm(z_t_det, ord=2, dim=-1)
    x_t = l2_normalize_safe(z_t_det, eps=eps)  # detached
    x_s = l2_normalize_safe(z_s, eps=eps)      # differentiable w.r.t. student

    valid_mu_t: List[torch.Tensor] = []
    valid_mu_s: List[torch.Tensor] = []

    unique_classes = torch.unique(labels, sorted=True)
    for c in unique_classes:
        cls_mask = (labels == c) & (raw_t_norms > eps)
        cls_idx = torch.nonzero(cls_mask, as_tuple=False).squeeze(-1)
        if cls_idx.numel() == 0:
            continue

        feats_t_c = x_t[cls_idx]  # (N_c, d)
        feats_s_c = x_s[cls_idx]  # (N_c, d)

        ref_centers = _spherical_kmeans_reference_centers(
            feats_t_c,
            max_clusters=min(max_prototypes, cls_idx.numel()),
            max_iters=kmeans_iters,
            eps=eps,
        )
        r_c = ref_centers.size(0)
        if r_c == 0:
            continue

        # Eq. 28: Detached teacher-guided soft assignment alpha_{i,r}
        alpha_c = F.softmax((feats_t_c @ ref_centers.t()) / tau_p, dim=-1).detach()  # (N_c, R_c)
        mass_c = alpha_c.sum(dim=0)  # (R_c,) Eq. 29

        for r in range(r_c):
            m_cr = mass_c[r]
            if float(m_cr.item()) <= eps:
                continue
            weights_r = alpha_c[:, r : r + 1]  # (N_c, 1)
            mu_t_cr = ((weights_r * feats_t_c).sum(dim=0) / m_cr).detach()  # Eq. 30

            # Group eligibility is determined from the teacher side only: m_{c,r} > eps and ||mu_{c,r}^t||_2 > eps
            if float(torch.linalg.vector_norm(mu_t_cr, ord=2).item()) <= eps:
                continue

            mu_s_cr = (weights_r * feats_s_c).sum(dim=0) / m_cr  # Eq. 30 (retains student gradients)
            valid_mu_t.append(l2_normalize_safe(mu_t_cr, eps=eps))
            valid_mu_s.append(l2_normalize_safe(mu_s_cr, eps=eps))

    n_p = len(valid_mu_t)
    if n_p < 2:
        return zero, n_p

    u_t = torch.stack(valid_mu_t, dim=0).detach()  # (N_p, d)
    u_s = torch.stack(valid_mu_s, dim=0)           # (N_p, d)

    # Eq. 31-32: Prototype relation matrices R^b_{gh} = norm(mu^b_g)^T norm(mu^b_h)
    rel_t = (u_t @ u_t.t()).detach()
    rel_s = u_s @ u_s.t()
    loss_proto = ((rel_s - rel_t) ** 2).mean()
    return loss_proto, n_p


def compute_boundary_distillation_loss(
    probs_s: torch.Tensor,
    probs_t: torch.Tensor,
    labels: torch.Tensor,
    mode: str = "full",
    eps: float = 1e-8,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Compute reliability-aware boundary distillation loss L_bd (Sec. III-H, Eq. 33-39):
        u_i^{ent} = -(1 / log C) sum_c p_{i,c}^t log(p_{i,c}^t + eps)
        u_i^{mar} = 1 - (p_{i,(1)}^t - p_{i,(2)}^t)
        u_i       = sg( 0.5 * (u_i^{ent} + u_i^{mar}) )
        L_bd      = (1 / B) sum_i [ (1 - u_i) L_y^{(i)} + u_i L_{non}^{(i)} ]
    Supports Table XII ablation modes: "full" | "target_only" | "uniform" | "ent" | "mar" | "none".
    """
    zero = probs_s.sum() * 0.0
    if mode == "none" or probs_s.size(0) == 0:
        return zero, {"u_mean": 0.0, "l_target": 0.0, "l_non_target": 0.0}

    batch_size, num_classes = probs_s.shape
    assert num_classes >= 2, "Boundary distillation requires num_classes C >= 2"

    pt = probs_t.detach()

    # 1. Estimate teacher prediction uncertainty (Eq. 33-35)
    with torch.no_grad():
        u_ent = -(pt * torch.log(pt + eps)).sum(dim=-1) / math.log(num_classes)
        top2_vals = torch.topk(pt, k=2, dim=-1).values
        u_mar = 1.0 - (top2_vals[:, 0] - top2_vals[:, 1])

        if mode in {"full", "target_only"}:
            u = 0.5 * (u_ent + u_mar)
        elif mode == "ent":
            u = u_ent
        elif mode == "mar":
            u = u_mar
        elif mode == "uniform":
            u = torch.full_like(u_ent, 0.5)
        else:
            raise ValueError(f"Unknown boundary_mode: {mode}")
        u = u.detach()

    # 2. Target-category distillation term L_y^{(i)} (Eq. 36)
    pt_y = pt.gather(1, labels.unsqueeze(1)).squeeze(1)       # (B,) detached
    ps_y = probs_s.gather(1, labels.unsqueeze(1)).squeeze(1)  # (B,) student gradients
    l_y = -pt_y * torch.log(ps_y + eps)                       # (B,)

    # 3. Non-target-category distillation term L_{non}^{(i)} (Eq. 37-38)
    if mode == "target_only":
        l_non = torch.zeros_like(l_y)
        l_bd = ((1.0 - u) * l_y).mean()
    else:
        non_mask = torch.ones_like(pt, dtype=torch.bool)
        non_mask.scatter_(1, labels.unsqueeze(1), False)

        pt_non = pt[non_mask].view(batch_size, num_classes - 1)
        ps_non = probs_s[non_mask].view(batch_size, num_classes - 1)

        p_bar_t = (pt_non / (1.0 - pt_y.unsqueeze(1) + eps)).detach()
        p_bar_s = ps_non / (1.0 - ps_y.unsqueeze(1) + eps)

        l_non = (
            p_bar_t * (torch.log(p_bar_t.clamp_min(eps)) - torch.log(p_bar_s + eps))
        ).sum(dim=-1)
        l_bd = ((1.0 - u) * l_y + u * l_non).mean()

    info = {
        "u_mean": float(u.mean().item()),
        "l_target": float(l_y.mean().detach().item()),
        "l_non_target": float(l_non.mean().detach().item()),
    }
    return l_bd, info


def compute_total_ecms_kd_loss(
    outputs: Dict[str, Any],
    valid_masks: Dict[str, torch.Tensor],
    effective_masks: Dict[str, torch.Tensor],
    labels: torch.Tensor,
    config: ECMSKDConfig,
    epoch: int = 1,
    train_teacher: bool = True,
) -> Dict[str, Any]:
    """
    Assemble full teacher and student optimization objectives (Sec. III-I, Eq. 40-43):
        L_tea = CE(p^t, y)
        L_stu = L_task + alpha * L_ecs + beta * L_loc + gamma_eff * L_proto + delta * L_bd
        L     = L_tea + L_stu (or L_stu alone when train_teacher=False for frozen-teacher training)
    Note: `epoch` is 1-indexed; L_proto is disabled in epoch 1 as a warm-up and activated from epoch 2 onward.
    """
    teacher_out = outputs["teacher"]
    student_out = outputs["student"]

    # 1. Full-modality teacher cross-entropy loss (Eq. 40)
    if train_teacher:
        l_tea = F.cross_entropy(teacher_out["logits"], labels)
    else:
        l_tea = student_out["logits"].sum() * 0.0

    # 2. Student supervised task cross-entropy loss (Eq. 41)
    l_task = F.cross_entropy(student_out["logits"], labels)

    # 3. Emotion-conditioned substitution regularization L_ecs (Eq. 26)
    l_ecs, ecs_info = compute_ecs_loss(
        student_out, teacher_out, valid_masks, effective_masks, config
    )

    # 4. Local neighborhood distillation loss L_loc (Eq. 27)
    if config.beta > 0 and config.num_neighbors >= 0:
        l_loc = compute_local_neighborhood_loss(
            z_s=student_out["z_s"],
            z_t=teacher_out["z_t"],
            labels=labels,
            num_neighbors=config.num_neighbors,
            tau=config.tau_loc,
            eps=config.eps,
        )
    else:
        l_loc = l_task * 0.0

    # 5. Prototype relation distillation loss L_proto (Eq. 32, with 1-epoch warm-up)
    proto_active = (epoch > config.proto_warmup_epochs) and (config.gamma > 0)
    if proto_active:
        l_proto, num_proto_groups = compute_prototype_relation_loss(
            z_s=student_out["z_s"],
            z_t=teacher_out["z_t"],
            labels=labels,
            max_prototypes=config.max_prototypes_per_class,
            tau_p=config.tau_proto,
            kmeans_iters=config.kmeans_iters,
            eps=config.eps,
        )
        gamma_eff = config.gamma
    else:
        l_proto = l_task * 0.0
        num_proto_groups = 0
        gamma_eff = 0.0

    # 6. Reliability-aware boundary distillation loss L_bd (Eq. 39)
    if config.delta > 0 and config.boundary_mode != "none":
        l_bd, bd_info = compute_boundary_distillation_loss(
            probs_s=student_out["probs"],
            probs_t=teacher_out["probs"],
            labels=labels,
            mode=config.boundary_mode,
            eps=config.eps,
        )
    else:
        l_bd = l_task * 0.0
        bd_info = {"u_mean": 0.0, "l_target": 0.0, "l_non_target": 0.0}

    l_stu = (
        l_task
        + config.alpha * l_ecs
        + config.beta * l_loc
        + gamma_eff * l_proto
        + config.delta * l_bd
    )
    total_loss = l_tea + l_stu if train_teacher else l_stu

    return {
        "loss": total_loss,
        "l_tea": l_tea,
        "l_stu": l_stu,
        "l_task": l_task,
        "l_ecs": l_ecs,
        "l_loc": l_loc,
        "l_proto": l_proto,
        "l_bd": l_bd,
        "metrics": {
            "total": float(total_loss.detach().item()),
            "l_tea": float(l_tea.detach().item()),
            "l_stu": float(l_stu.detach().item()),
            "l_task": float(l_task.detach().item()),
            **ecs_info,
            "l_loc": float(l_loc.detach().item()),
            "l_proto": float(l_proto.detach().item()),
            "proto_groups": num_proto_groups,
            "proto_active": proto_active,
            "l_bd": float(l_bd.detach().item()),
            **bd_info,
        },
    }
