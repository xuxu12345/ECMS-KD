"""
Multimodal sentiment analysis dataset and dynamic padding utilities.
Supports:
1. Variable-length utterance sequences (language l, acoustic a, visual v) with explicit valid_masks
   that separate sequence padding from zero-valued feature entries;
2. Standard preprocessed pickle dataset loader compatible with CMU-MOSI / CMU-MOSEI / IEMOCAP;
3. Synthetic multimodal data generator with multi-prototype latent affective structure for fast
   debugging, unit testing, and standalone end-to-end verification.
"""

import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

from .config import MODALITY_KEYS


class MultimodalSentimentDataset(Dataset):
    """
    General multimodal sentiment dataset.
    Each item contains:
      - l: FloatTensor(T_l, d_l)
      - a: FloatTensor(T_a, d_a)
      - v: FloatTensor(T_v, d_v)
      - label: int (0 .. C - 1)
      - raw_score: float (continuous sentiment score, e.g., [-3, +3] on CMU-MOSI/MOSEI)
      - obs_masks (optional): explicit input-validity observation masks BoolTensor(T_k)
    """

    def __init__(
        self,
        language: List[torch.Tensor],
        acoustic: List[torch.Tensor],
        visual: List[torch.Tensor],
        labels: List[int],
        raw_scores: Optional[List[float]] = None,
        obs_masks: Optional[Dict[str, List[torch.Tensor]]] = None,
    ) -> None:
        assert len(language) == len(acoustic) == len(visual) == len(labels)
        self.language = [x.float() for x in language]
        self.acoustic = [x.float() for x in acoustic]
        self.visual = [x.float() for x in visual]
        self.labels = [int(y) for y in labels]
        self.raw_scores = (
            [float(s) for s in raw_scores]
            if raw_scores is not None
            else [float(y) for y in labels]
        )
        self.obs_masks = obs_masks

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item: Dict[str, Any] = {
            "id": idx,
            "l": self.language[idx],
            "a": self.acoustic[idx],
            "v": self.visual[idx],
            "label": self.labels[idx],
            "raw_score": self.raw_scores[idx],
        }
        if self.obs_masks is not None:
            item["obs_l"] = self.obs_masks["l"][idx].bool()
            item["obs_a"] = self.obs_masks["a"][idx].bool()
            item["obs_v"] = self.obs_masks["v"][idx].bool()
        return item


def multimodal_collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Collate variable-length multimodal utterances into a padded mini-batch while tracking
    sequence padding masks (valid_masks) explicitly and separately from feature values.
    """
    sample_ids = torch.tensor([b["id"] for b in batch], dtype=torch.long)
    labels = torch.tensor([b["label"] for b in batch], dtype=torch.long)
    raw_scores = torch.tensor([b["raw_score"] for b in batch], dtype=torch.float32)

    inputs: Dict[str, torch.Tensor] = {}
    valid_masks: Dict[str, torch.Tensor] = {}
    lengths: Dict[str, torch.Tensor] = {}
    init_obs_masks: Dict[str, torch.Tensor] = {}
    has_custom_obs = "obs_l" in batch[0]

    for k in MODALITY_KEYS:
        seqs = [b[k] for b in batch]
        lens = torch.tensor([s.size(0) for s in seqs], dtype=torch.long)
        padded = pad_sequence(seqs, batch_first=True, padding_value=0.0)  # (B, L_k, d_k)
        max_len = padded.size(1)
        arange = torch.arange(max_len).unsqueeze(0)  # (1, L_k)
        vmask = arange < lens.unsqueeze(1)  # (B, L_k)

        inputs[k] = padded
        valid_masks[k] = vmask
        lengths[k] = lens

        if has_custom_obs:
            obs_seqs = [b[f"obs_{k}"] for b in batch]
            init_obs_masks[k] = (
                pad_sequence(obs_seqs, batch_first=True, padding_value=False) & vmask
            )

    out: Dict[str, Any] = {
        "id": sample_ids,
        "inputs": inputs,
        "valid_masks": valid_masks,
        "lengths": lengths,
        "labels": labels,
        "raw_scores": raw_scores,
    }
    if has_custom_obs:
        out["init_obs_masks"] = init_obs_masks
    return out


def create_synthetic_mmsa_splits(
    num_train: int = 128,
    num_val: int = 64,
    num_test: int = 64,
    input_dims: Optional[Dict[str, int]] = None,
    task: str = "binary",
    seed: int = 42,
) -> Tuple[MultimodalSentimentDataset, MultimodalSentimentDataset, MultimodalSentimentDataset]:
    """
    Generate synthetic multimodal splits with cross-modal complementary cues and multi-prototype
    class structure for debugging and standalone verification:
      - task="binary": CMU-MOSI/MOSEI binary sentiment polarity protocol (nonzero scores, C=2)
      - task="seven_class": CMU-MOSI/MOSEI 7-class intensity protocol (Eq. 44, s_i in [-3, 3], C=7)
      - task="iemocap": IEMOCAP 4-class emotion recognition protocol (Happy, Sad, Angry, Neutral, C=4)
    """
    if input_dims is None:
        input_dims = {"l": 300, "a": 74, "v": 35}

    rng = np.random.default_rng(seed)

    # Latent affective factor space with R=3 intra-class sub-modes simulating speaker/intensity styles
    latent_dim = 16
    proj_l = rng.normal(0, 0.35, size=(latent_dim, input_dims["l"])).astype(np.float32)
    proj_a = rng.normal(0, 0.35, size=(latent_dim, input_dims["a"])).astype(np.float32)
    proj_v = rng.normal(0, 0.35, size=(latent_dim, input_dims["v"])).astype(np.float32)

    if task == "iemocap":
        num_classes = 4
    elif task == "seven_class":
        num_classes = 7
    else:
        num_classes = 2

    # Construct 3 sub-centers per class so modality contributions vary across samples and emotions
    class_subcenters = rng.normal(0, 1.2, size=(num_classes, 3, latent_dim)).astype(
        np.float32
    )

    def _build_split(n_samples: int) -> MultimodalSentimentDataset:
        lang_list, acou_list, vis_list = [], [], []
        labels, raw_scores = [], []

        for _ in range(n_samples):
            if task == "binary":
                score = float(
                    rng.choice([-2.6, -1.8, -0.9, 0.9, 1.8, 2.6]) + rng.normal(0, 0.25)
                )
                if abs(score) < 0.15:
                    score = 0.8 if score >= 0 else -0.8
                score = float(np.clip(score, -3.0, 3.0))
                y = 1 if score > 0 else 0
            elif task == "seven_class":
                score = float(np.clip(rng.uniform(-3.0, 3.0), -3.0, 3.0))
                y = int(np.round(score)) + 3  # 0..6 (0-indexed counterpart of Eq. 44)
            else:
                y = int(rng.integers(0, 4))
                score = float(y)

            mode_id = int(rng.integers(0, 3))
            z_base = class_subcenters[y, mode_id] + rng.normal(
                0, 0.25, size=(latent_dim,)
            ).astype(np.float32)

            # Sample valid sequence lengths T_l, T_a, T_v before padding
            t_l = int(rng.integers(8, 22))
            t_a = int(rng.integers(12, 30))
            t_v = int(rng.integers(10, 26))

            # Generate temporally varying sequences per modality
            t_wave_l = np.sin(np.linspace(0, np.pi, t_l, dtype=np.float32))[:, None]
            t_wave_a = np.cos(np.linspace(0, np.pi, t_a, dtype=np.float32))[:, None]
            t_wave_v = np.sin(np.linspace(0, 2 * np.pi, t_v, dtype=np.float32))[:, None]

            x_l = (0.7 + 0.5 * t_wave_l) * (z_base @ proj_l)[None, :] + rng.normal(
                0, 0.45, size=(t_l, input_dims["l"])
            ).astype(np.float32)
            x_a = (0.6 + 0.5 * t_wave_a) * (z_base @ proj_a)[None, :] + rng.normal(
                0, 0.55, size=(t_a, input_dims["a"])
            ).astype(np.float32)
            x_v = (0.5 + 0.5 * t_wave_v) * (z_base @ proj_v)[None, :] + rng.normal(
                0, 0.60, size=(t_v, input_dims["v"])
            ).astype(np.float32)

            lang_list.append(torch.from_numpy(x_l))
            acou_list.append(torch.from_numpy(x_a))
            vis_list.append(torch.from_numpy(x_v))
            labels.append(y)
            raw_scores.append(score)

        return MultimodalSentimentDataset(
            lang_list, acou_list, vis_list, labels, raw_scores
        )

    return _build_split(num_train), _build_split(num_val), _build_split(num_test)


def load_msa_pickle_dataset(
    pkl_path: Union[str, Path],
    split: str = "train",
    task: str = "binary",
) -> MultimodalSentimentDataset:
    """
    Load preprocessed MMSA `.pkl` files (e.g., CMU-MOSI / CMU-MOSEI).
    Expected dictionary keys under data[split]: 'text' (N, L_l, 300), 'audio' (N, L_a, 74),
    'vision' (N, L_v, 35), 'regression_labels' or 'labels' (N,), and optional
    'text_lengths' / 'audio_lengths' / 'vision_lengths'.
    """
    with open(pkl_path, "rb") as f:
        raw = pickle.load(f)
    part = raw[split]

    text_arr = np.asarray(part["text"], dtype=np.float32)
    audio_arr = np.asarray(part["audio"], dtype=np.float32)
    vision_arr = np.asarray(part["vision"], dtype=np.float32)
    scores_arr = np.asarray(
        part.get("regression_labels", part.get("labels")), dtype=np.float32
    ).reshape(-1)

    len_l = part.get("text_lengths", np.full(len(scores_arr), text_arr.shape[1]))
    len_a = part.get("audio_lengths", np.full(len(scores_arr), audio_arr.shape[1]))
    len_v = part.get("vision_lengths", np.full(len(scores_arr), vision_arr.shape[1]))

    lang_list, acou_list, vis_list, labels, raw_scores = [], [], [], [], []
    for i, s in enumerate(scores_arr):
        if task == "binary":
            # Sec. IV-A: Samples with zero sentiment scores are excluded from binary evaluation
            if abs(float(s)) < 1e-7:
                continue
            y = 1 if s > 0 else 0
        elif task == "seven_class":
            s_clipped = float(np.clip(s, -3.0, 3.0))
            y = int(np.round(s_clipped)) + 3
        else:
            y = int(s)

        tl = max(1, int(len_l[i]))
        ta = max(1, int(len_a[i]))
        tv = max(1, int(len_v[i]))

        lang_list.append(torch.from_numpy(text_arr[i, :tl]))
        acou_list.append(torch.from_numpy(audio_arr[i, :ta]))
        vis_list.append(torch.from_numpy(vision_arr[i, :tv]))
        labels.append(y)
        raw_scores.append(float(s))

    return MultimodalSentimentDataset(
        lang_list, acou_list, vis_list, labels, raw_scores
    )


def create_dataloader(
    dataset: MultimodalSentimentDataset,
    batch_size: int = 32,
    shuffle: bool = False,
) -> DataLoader:
    """Create a DataLoader configured with multimodal_collate_fn."""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=multimodal_collate_fn,
    )
