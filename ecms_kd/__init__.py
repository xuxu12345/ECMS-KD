"""
ECMS-KD: Emotion-Conditioned Modality Substitution with Multi-Level Knowledge Distillation
for Missing-Modality Sentiment Analysis (IEEE Transactions on Affective Computing)
"""

from .config import ECMSKDConfig, MODALITY_KEYS
from .dataset import (
    MultimodalSentimentDataset,
    create_dataloader,
    create_synthetic_mmsa_splits,
    load_msa_pickle_dataset,
    multimodal_collate_fn,
)
from .losses import (
    compute_boundary_distillation_loss,
    compute_ecs_loss,
    compute_local_neighborhood_loss,
    compute_prototype_relation_loss,
    compute_total_ecms_kd_loss,
)
from .masking import (
    CANDIDATE_MODALITY_MASKS,
    INTER_MODALITY_CONDITIONS,
    apply_student_input_mask,
    build_inter_modality_masks,
    build_intra_modality_masks,
    sample_training_masks,
)
from .model import ECMSKD, StudentModel, TeacherModel
from .trainer import (
    evaluate_inter_modality,
    evaluate_intra_modality,
    fit_length_endpoint_branch,
    train_joint_ecms_kd,
)

__all__ = [
    "ECMSKDConfig",
    "MODALITY_KEYS",
    "MultimodalSentimentDataset",
    "multimodal_collate_fn",
    "create_dataloader",
    "create_synthetic_mmsa_splits",
    "load_msa_pickle_dataset",
    "CANDIDATE_MODALITY_MASKS",
    "INTER_MODALITY_CONDITIONS",
    "sample_training_masks",
    "build_inter_modality_masks",
    "build_intra_modality_masks",
    "apply_student_input_mask",
    "TeacherModel",
    "StudentModel",
    "ECMSKD",
    "compute_ecs_loss",
    "compute_local_neighborhood_loss",
    "compute_prototype_relation_loss",
    "compute_boundary_distillation_loss",
    "compute_total_ecms_kd_loss",
    "train_joint_ecms_kd",
    "fit_length_endpoint_branch",
    "evaluate_inter_modality",
    "evaluate_intra_modality",
]
