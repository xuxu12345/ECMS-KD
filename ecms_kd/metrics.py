"""
Evaluation metrics for ECMS-KD (Section IV-A & Section V):
- Weighted F1 (%): Support-weighted F1 for CMU-MOSI, CMU-MOSEI, and IEMOCAP
- Class-specific F1 (%): Per-emotion F1 scores for IEMOCAP (Happy, Sad, Angry, Neutral)
- Seven-class sentiment metrics (Sec. V-A4, Eq. 44-45): Acc-7 (%), MAE, and Pearson Corr
- Expected Calibration Error (ECE, Table IX)
- Adjacent-step temporal feature variation D_temp (Sec. V-B3, Table X)
"""

from typing import Dict, List

import numpy as np
import torch


def compute_class_f1_and_weighted_f1(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int,
) -> Dict[str, object]:
    """
    Compute per-class F1 (%) and support-weighted F1 (%) without requiring scikit-learn.
    """
    y_true = np.asarray(y_true, dtype=np.int64).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.int64).reshape(-1)
    total = len(y_true)
    if total == 0:
        return {"weighted_f1": 0.0, "class_f1": [0.0] * num_classes, "acc": 0.0}

    class_f1: List[float] = []
    weighted_sum = 0.0

    for c in range(num_classes):
        tp = int(np.sum((y_true == c) & (y_pred == c)))
        fp = int(np.sum((y_true != c) & (y_pred == c)))
        fn = int(np.sum((y_true == c) & (y_pred != c)))
        support = int(np.sum(y_true == c))

        denom = 2 * tp + fp + fn
        f1_c = (2.0 * tp / denom * 100.0) if denom > 0 else 0.0
        class_f1.append(f1_c)
        weighted_sum += f1_c * (support / total)

    acc = float(np.mean(y_true == y_pred) * 100.0)
    return {
        "weighted_f1": float(weighted_sum),
        "class_f1": class_f1,
        "acc": acc,
    }


def compute_seven_class_metrics(
    probs: np.ndarray,
    y_true_7: np.ndarray,
    raw_continuous_scores: np.ndarray,
) -> Dict[str, float]:
    """
    Compute seven-class sentiment intensity metrics (Sec. V-A4, Eq. 44-45):
      - 1-indexed Eq. 45: s_hat_i = sum_{c=1}^7 (c - 4) p_{i,c}^s
      - 0-indexed Python equivalent: class values = [-3, -2, -1, 0, +1, +2, +3]
      - Returns Acc-7 (%), MAE, and Pearson correlation (Corr).
    """
    probs = np.asarray(probs, dtype=np.float64)
    y_true_7 = np.asarray(y_true_7, dtype=np.int64).reshape(-1)
    raw_scores = np.asarray(raw_continuous_scores, dtype=np.float64).reshape(-1)

    y_pred_7 = np.argmax(probs, axis=-1)
    acc_7 = float(np.mean(y_pred_7 == y_true_7) * 100.0)

    class_values = np.arange(-3.0, 4.0, dtype=np.float64)  # [-3, -2, -1, 0, 1, 2, 3]
    s_hat = probs @ class_values  # Eq. 45
    mae = float(np.mean(np.abs(s_hat - raw_scores)))

    if np.std(s_hat) < 1e-12 or np.std(raw_scores) < 1e-12:
        corr = 0.0
    else:
        corr = float(np.corrcoef(s_hat, raw_scores)[0, 1])

    return {
        "acc_7": acc_7,
        "mae": mae,
        "corr": corr,
    }


def compute_ece(
    probs: np.ndarray,
    y_true: np.ndarray,
    num_bins: int = 15,
) -> float:
    """
    Compute Expected Calibration Error (ECE, Table IX).
    """
    probs = np.asarray(probs, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.int64).reshape(-1)
    confidences = np.max(probs, axis=-1)
    predictions = np.argmax(probs, axis=-1)
    accuracies = (predictions == y_true).astype(np.float64)

    bin_boundaries = np.linspace(0.0, 1.0, num_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0

    for b in range(num_bins):
        low, high = bin_boundaries[b], bin_boundaries[b + 1]
        if b == 0:
            in_bin = (confidences >= low) & (confidences <= high)
        else:
            in_bin = (confidences > low) & (confidences <= high)
        prop = np.mean(in_bin)
        if prop > 0:
            acc_in_bin = np.mean(accuracies[in_bin])
            conf_in_bin = np.mean(confidences[in_bin])
            ece += np.abs(acc_in_bin - conf_in_bin) * prop
    return float(ece)


@torch.no_grad()
def compute_temporal_variation_batch(
    substitute_seqs: Dict[str, torch.Tensor],
    valid_masks: Dict[str, torch.Tensor],
    absent_modalities: List[str],
) -> List[float]:
    """
    Compute adjacent-step substitute feature variation for a missingness condition (Sec. V-B3, p. 16):
        (1 / (T_{q,n} - 1)) sum_{t=0}^{T_{q,n}-2} ||H_hat_{q,n}[t+1] - H_hat_{q,n}[t]||_2
    Evaluated over generated sequences for absent modalities with valid lengths T_{q,n} > 1, excluding padding.
    """
    seq_diffs: List[float] = []
    for u in absent_modalities:
        h_hat = substitute_seqs[u]  # (B, L_u, d)
        lengths = valid_masks[u].sum(dim=-1)  # (B,)
        for i in range(h_hat.size(0)):
            t_len = int(lengths[i].item())
            if t_len > 1:
                valid_seq = h_hat[i, :t_len]  # (T, d)
                step_norms = torch.linalg.vector_norm(
                    valid_seq[1:] - valid_seq[:-1], ord=2, dim=-1
                )
                seq_diffs.append(float(step_norms.mean().item()))
    return seq_diffs
