"""
Configuration definitions for ECMS-KD.
Strictly aligned with the default hyperparameter settings in Section III and Section IV-C/D of the paper.
"""

from dataclasses import dataclass, field
from typing import Dict, Tuple


MODALITY_KEYS: Tuple[str, str, str] = ("l", "a", "v")


@dataclass
class ECMSKDConfig:
    """Model and training hyperparameter configuration for ECMS-KD."""

    # 1. Input modality feature dimensions (Sec. IV-B: GloVe=300, COVAREP=74, Facet=35)
    input_dims: Dict[str, int] = field(
        default_factory=lambda: {"l": 300, "a": 74, "v": 35}
    )
    num_classes: int = 2  # 2 for binary CMU-MOSI/MOSEI, 7 for 7-class, 4 for IEMOCAP

    # 2. Encoder and shared hidden space dimensions (Sec. III-C & Table X)
    hidden_dim: int = 128          # d = 128
    num_heads: int = 8             # Number of attention heads in Transformer / Cross-Attention = 8
    num_encoder_layers: int = 2    # 2-layer Transformer Encoder per modality
    dim_feedforward: int = 256     # FFN dimension 2*d = 256 (matches exact 897,154 / 1,325,826 params in Table X)
    dropout: float = 0.1           # Dropout rate = 0.1 across all Transformer and MLP modules

    # 3. Modality substitution strategy configuration (Sec. III-E & Table X ablation variants)
    # Choices: "ecms" | "ecms_no_pos" | "fwfr" | "unaligned" | "learnable_token" | "zero"
    substitution_mode: str = "ecms"
    max_seq_len: int = 512         # Precomputed max sequence length for sinusoidal positional encoding

    # 4. Random missing-modality simulation parameters (Sec. III-B & Sec. IV-D)
    p_full: float = 0.2            # Sampling probability of complete mask [1,1,1] = 0.2; remaining 0.8 split uniformly across 6 incomplete masks
    enable_frame_masking: bool = True  # Enable intra-modality frame-level random corruption during training (Sec. IV-D)

    # 5. Multi-level knowledge distillation and substitution loss weights (Sec. III-F, III-G, III-H, III-I)
    alpha: float = 1.0             # Emotion-conditioned substitution loss weight alpha
    beta: float = 0.5              # Local neighborhood distillation loss weight beta
    gamma: float = 0.3             # Prototype relation distillation loss weight gamma
    delta: float = 0.5             # Reliability-aware boundary distillation loss weight delta
    lambda_ctx: float = 0.2        # Affective context alignment weight lambda_ctx

    num_neighbors: int = 3         # Neighborhood size K = 3 (Sec. III-F)
    tau_loc: float = 0.07          # Local neighborhood temperature tau = 0.07 (Sec. III-F)

    max_prototypes_per_class: int = 3  # Maximum prototypes per class R = 3 (Sec. III-G)
    tau_proto: float = 0.1         # Prototype assignment temperature tau_p = 0.1 (Sec. III-G)
    proto_warmup_epochs: int = 1   # Warm-up epochs for L_proto: disabled in epoch 1, activated from epoch 2 onward
    kmeans_iters: int = 10         # Maximum iterations for class-wise spherical k-means

    boundary_mode: str = "full"    # Boundary distillation mode: "full" | "target_only" | "uniform" | "ent" | "mar" | "none"
    eps: float = 1e-8              # Numerical stability safeguard epsilon

    # 6. Optimizer and training schedule parameters (Sec. IV-D)
    lr: float = 1e-4               # Initial Adam learning rate = 1e-4
    batch_size: int = 32           # Mini-batch size = 32
    epochs: int = 50               # Main training epochs = 50
    endpoint_epochs: int = 50      # Fitting epochs for the rho=1.0 length-only endpoint branch = 50
