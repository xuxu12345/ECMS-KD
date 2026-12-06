"""
Random missing-modality simulation and evaluation mask generation.
Corresponds to Section III-B (Eq. 1-3) and Section IV-D (inter-modality and intra-modality missingness protocols).
Note: Sequence padding masks (valid_masks) and observation masks (effective_masks) are tracked separately;
zero-valued feature entries are never used to infer missingness.
"""

from typing import Dict, List, Optional, Tuple
import torch

from .config import MODALITY_KEYS


# Candidate modality-level mask set M (Eq. 1), excluding the all-zero mask [0, 0, 0]
CANDIDATE_MODALITY_MASKS: List[Tuple[int, int, int]] = [
    (1, 1, 1),  # Complete modalities
    (0, 1, 1),  # {a, v}
    (1, 0, 1),  # {l, v}
    (1, 1, 0),  # {l, a}
    (0, 0, 1),  # {v}
    (0, 1, 0),  # {a}
    (1, 0, 0),  # {l}
]

# Seven named conditions for inter-modality evaluation (Table II & Table III)
INTER_MODALITY_CONDITIONS: Dict[str, Tuple[int, int, int]] = {
    "{l}": (1, 0, 0),
    "{a}": (0, 1, 0),
    "{v}": (0, 0, 1),
    "{l,a}": (1, 1, 0),
    "{l,v}": (1, 0, 1),
    "{a,v}": (0, 1, 1),
    "{l,a,v}": (1, 1, 1),
}


def sample_training_masks(
    valid_masks: Dict[str, torch.Tensor],
    p_full: float = 0.2,
    enable_frame_masking: bool = True,
    generator: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    """
    Sample training modality-level masks M and frame-level masks F_k according to
    Section III-B and Section IV-D, and compute effective observation indicators
    a_{k,t} = m_k * f_{k,t} (Eq. 2).

    Args:
        valid_masks: Dict[k, BoolTensor(B, L_k)], True for valid temporal positions (0 <= t < T_k)
            and False for sequence padding.
        p_full: Probability of sampling [1, 1, 1] (default 0.2); remaining 6 incomplete masks
            each receive probability (1 - p_full) / 6.
        enable_frame_masking: Whether to randomly mask frames of one retained modality when at least
            two modalities remain available.
        generator: Optional torch.Generator for reproducible debugging.

    Returns:
        modality_mask: LongTensor(B, 3) corresponding to [m_l, m_a, m_v].
        frame_masks: Dict[k, BoolTensor(B, L_k)] corresponding to f_{k,t} (False at padding positions).
        effective_masks: Dict[k, BoolTensor(B, L_k)] corresponding to a_{k,t} = m_k * f_{k,t}.
    """
    device = valid_masks["l"].device
    batch_size = valid_masks["l"].size(0)

    # 1. Construct sampling distribution over M: [p_full, (1-p_full)/6, ..., (1-p_full)/6]
    probs = torch.full((7,), (1.0 - p_full) / 6.0, dtype=torch.float32, device=device)
    probs[0] = p_full
    candidates = torch.tensor(CANDIDATE_MODALITY_MASKS, dtype=torch.long, device=device)

    sampled_indices = torch.multinomial(
        probs, num_samples=batch_size, replacement=True, generator=generator
    )
    modality_mask = candidates[sampled_indices]  # (B, 3)

    # 2. Initialize frame-level observation masks F_k = valid_masks[k] (True on valid steps, False on padding)
    frame_masks: Dict[str, torch.Tensor] = {
        k: valid_masks[k].clone().bool() for k in MODALITY_KEYS
    }

    # 3. Intra-modality missingness simulation during training (Sec. IV-D):
    # When at least two modalities are retained by M, select one retained modality k uniformly at random,
    # sample rho_k uniformly from {0.1, 0.2, ..., 1.0}, and mask q_k = floor(rho_k * T_k) valid positions
    # without replacement. Skip when only one modality is retained so at least one modality stays observed.
    if enable_frame_masking:
        ratios = torch.linspace(0.1, 1.0, steps=10, device=device)
        for i in range(batch_size):
            retained = torch.nonzero(modality_mask[i], as_tuple=False).squeeze(-1)
            if retained.numel() >= 2:
                pick_idx = torch.randint(
                    0, retained.numel(), (1,), device=device, generator=generator
                ).item()
                mod_idx = int(retained[pick_idx].item())
                mod_key = MODALITY_KEYS[mod_idx]

                valid_len = int(valid_masks[mod_key][i].sum().item())
                if valid_len > 0:
                    r_idx = torch.randint(
                        0, 10, (1,), device=device, generator=generator
                    ).item()
                    rho = float(ratios[r_idx].item())
                    # Add 1e-6 to prevent float representation issues such as floor(0.3 * 10) == 2
                    q_k = int(torch.floor(torch.tensor(rho * valid_len + 1e-6)).item())
                    q_k = min(q_k, valid_len)
                    if q_k > 0:
                        perm = torch.randperm(
                            valid_len, device=device, generator=generator
                        )
                        masked_pos = perm[:q_k]
                        frame_masks[mod_key][i, masked_pos] = False

    # 4. Compute effective observation indicator a_{k,t} = m_k * f_{k,t} (Eq. 2)
    effective_masks: Dict[str, torch.Tensor] = {}
    for idx, k in enumerate(MODALITY_KEYS):
        m_k = modality_mask[:, idx].bool().unsqueeze(-1)  # (B, 1)
        effective_masks[k] = m_k & frame_masks[k] & valid_masks[k].bool()

    return modality_mask, frame_masks, effective_masks


def build_inter_modality_masks(
    valid_masks: Dict[str, torch.Tensor],
    retained_tuple: Tuple[int, int, int],
) -> Dict[str, torch.Tensor]:
    """
    Build effective observation masks a_{k,t} for inter-modality missingness evaluation (Table II & III).
    For example, retained_tuple = (1, 0, 0) retains only the language modality {l}.
    """
    effective_masks: Dict[str, torch.Tensor] = {}
    for idx, k in enumerate(MODALITY_KEYS):
        if retained_tuple[idx] == 1:
            effective_masks[k] = valid_masks[k].clone().bool()
        else:
            effective_masks[k] = torch.zeros_like(valid_masks[k], dtype=torch.bool)
    return effective_masks


def build_intra_modality_masks(
    valid_masks: Dict[str, torch.Tensor],
    missing_ratio: float,
    sample_ids: Optional[torch.Tensor] = None,
    base_seed: int = 2026,
) -> Dict[str, torch.Tensor]:
    """
    Build effective observation masks a_{k,t} for intra-modality missingness evaluation (Sec. IV-D, Table IV & V).
    Each utterance and modality uses a deterministic permutation reused across rho in {0.1, ..., 0.9, 1.0},
    so increasing rho masks additional positions in the exact same permutation order.
    """
    assert (
        0.0 <= missing_ratio <= 1.0
    ), f"missing_ratio must be in [0, 1], got {missing_ratio}"
    device = valid_masks["l"].device
    batch_size = valid_masks["l"].size(0)

    effective_masks: Dict[str, torch.Tensor] = {
        k: valid_masks[k].clone().bool() for k in MODALITY_KEYS
    }
    if missing_ratio <= 0.0:
        return effective_masks

    for i in range(batch_size):
        sid = int(sample_ids[i].item()) if sample_ids is not None else i
        for m_idx, k in enumerate(MODALITY_KEYS):
            valid_len = int(valid_masks[k][i].sum().item())
            if valid_len == 0:
                continue
            if missing_ratio >= 1.0:
                effective_masks[k][i, :valid_len] = False
            else:
                q_k = int(
                    torch.floor(torch.tensor(missing_ratio * valid_len + 1e-6)).item()
                )
                q_k = min(q_k, valid_len)
                if q_k > 0:
                    gen = torch.Generator(device="cpu")
                    gen.manual_seed(base_seed + sid * 17 + m_idx * 1009)
                    perm = torch.randperm(valid_len, generator=gen).to(device)
                    effective_masks[k][i, perm[:q_k]] = False

    return effective_masks


def apply_student_input_mask(
    inputs: Dict[str, torch.Tensor],
    effective_masks: Dict[str, torch.Tensor],
) -> Dict[str, torch.Tensor]:
    """
    Construct masked student inputs prior to modality encoding according to Eq. 3:
        X_tilde^k[t] = X^k[t] if a_{k,t} == 1 else 0
    while preserving original sequence lengths and temporal indices.
    """
    masked_inputs: Dict[str, torch.Tensor] = {}
    for k in MODALITY_KEYS:
        mask_float = effective_masks[k].unsqueeze(-1).to(inputs[k].dtype)
        masked_inputs[k] = inputs[k] * mask_float
    return masked_inputs
