"""
Full model architectures for ECMS-KD:
- TeacherModel: Full-modality teacher branch (Sec. III-C & III-D, Eq. 6, 8-11)
- StudentModel: Incomplete-input student branch deployable standalone without the teacher (Sec. III-C..E & Table X)
- ECMSKD: Joint teacher-student wrapper for training
"""

from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ECMSKDConfig, MODALITY_KEYS
from .masking import apply_student_input_mask
from .modules import (
    LengthEndpointBranch,
    ModalityEncoder,
    ModalitySubstitutionGenerator,
    ObservedContextPredictor,
    SinusoidalPositionalEncoding,
    gather_observed_sequences,
    masked_mean_pool,
)


class TeacherModel(nn.Module):
    """
    Full-modality teacher branch (Sec. III-C & III-D):
        H_k^t = E_k^t(X^k),  h_k^t = MeanPool(H_k^t)
        z^t   = W_f^t [h_l^t; h_a^t; h_v^t] + b_f^t
        e^t   = tanh(W_e^t z^t + b_e^t)
        p^t   = softmax(W_c^t e^t + b_c^t)
    Note: The teacher classification head operates on e^t so L_tea directly supervises
    the teacher affective context projection (Eq. 10-11, Sec. III-I).
    """

    def __init__(self, config: ECMSKDConfig) -> None:
        super().__init__()
        self.config = config
        d = config.hidden_dim

        self.encoders = nn.ModuleDict(
            {
                k: ModalityEncoder(
                    in_dim=config.input_dims[k],
                    hidden_dim=d,
                    num_heads=config.num_heads,
                    num_layers=config.num_encoder_layers,
                    dim_feedforward=config.dim_feedforward,
                    dropout=config.dropout,
                )
                for k in MODALITY_KEYS
            }
        )
        self.fusion = nn.Linear(3 * d, d, bias=True)
        self.context_proj = nn.Linear(d, d, bias=True)
        self.classifier = nn.Linear(d, config.num_classes, bias=True)

    def forward(
        self,
        inputs: Dict[str, torch.Tensor],
        valid_masks: Dict[str, torch.Tensor],
    ) -> Dict[str, Any]:
        seq_features: Dict[str, torch.Tensor] = {}
        pooled_features: Dict[str, torch.Tensor] = {}

        for k in MODALITY_KEYS:
            h_seq = self.encoders[k](inputs[k], valid_masks[k])  # (B, L_k, d)
            h_pool = masked_mean_pool(h_seq, valid_masks[k])     # (B, d)
            seq_features[k] = h_seq
            pooled_features[k] = h_pool

        concat_h = torch.cat([pooled_features[k] for k in MODALITY_KEYS], dim=-1)
        z_t = self.fusion(concat_h)                  # (B, d) Eq. 9
        e_t = torch.tanh(self.context_proj(z_t))     # (B, d) Eq. 10
        logits_t = self.classifier(e_t)              # (B, C) Eq. 11
        probs_t = F.softmax(logits_t, dim=-1)

        return {
            "seq_features": seq_features,        # H_k^t
            "pooled_features": pooled_features,  # h_k^t
            "z_t": z_t,
            "e_t": e_t,
            "logits": logits_t,
            "probs": probs_t,
        }


class StudentModel(nn.Module):
    """
    Incomplete-modality student branch (Sec. III-C, III-D, III-E).
    Supports all six substitution configurations evaluated in Table X:
      - "ecms": Full emotion-conditioned dynamic modality substitution (1,325,826 params @ C=2)
      - "ecms_no_pos": ECMS-KD without query positional encoding P_u = 0 (1,325,826 params)
      - "fwfr": Frame-wise feature reconstruction replacing pooled-anchor regression (1,325,826 params)
      - "unaligned": Unaligned student context omitting teacher-context alignment (1,325,826 params)
      - "learnable_token": Shared learnable modality-specific token vector (897,538 params)
      - "zero": Zero-filling baseline (897,154 params)
    Also includes LengthEndpointBranch (512 params) for rho = 1.0 fully masked evaluation (Sec. IV-D).
    """

    def __init__(self, config: ECMSKDConfig) -> None:
        super().__init__()
        self.config = config
        self.mode = config.substitution_mode
        assert self.mode in {
            "ecms",
            "ecms_no_pos",
            "fwfr",
            "unaligned",
            "learnable_token",
            "zero",
        }, f"Unsupported substitution_mode: {self.mode}"

        d = config.hidden_dim
        self.encoders = nn.ModuleDict(
            {
                k: ModalityEncoder(
                    in_dim=config.input_dims[k],
                    hidden_dim=d,
                    num_heads=config.num_heads,
                    num_layers=config.num_encoder_layers,
                    dim_feedforward=config.dim_feedforward,
                    dropout=config.dropout,
                )
                for k in MODALITY_KEYS
            }
        )

        # Instantiate only the modules required by the selected substitution strategy to match Table X
        self.uses_ecs = self.mode in {"ecms", "ecms_no_pos", "fwfr", "unaligned"}
        if self.uses_ecs:
            self.context_predictor = ObservedContextPredictor(hidden_dim=d)
            self.pos_encoding = SinusoidalPositionalEncoding(
                d_model=d, max_len=config.max_seq_len
            )
            self.generators = nn.ModuleDict(
                {
                    k: ModalitySubstitutionGenerator(
                        hidden_dim=d,
                        num_heads=config.num_heads,
                        dropout=config.dropout,
                    )
                    for k in MODALITY_KEYS
                }
            )
        elif self.mode == "learnable_token":
            self.learnable_tokens = nn.ParameterDict(
                {k: nn.Parameter(torch.randn(d) * 0.02) for k in MODALITY_KEYS}
            )

        self.fusion = nn.Linear(3 * d, d, bias=True)
        self.classifier = nn.Linear(d, config.num_classes, bias=True)

        # Separate length-only endpoint branch (512 params, Sec. IV-D & Sec. V-D)
        self.endpoint_branch = LengthEndpointBranch(hidden_dim=d)

    def deployed_parameter_count(self, include_endpoint: bool = False) -> int:
        """
        Return the deployed student parameter count (matching Table X & Sec. V-D).
        When include_endpoint=False, returns the core student parameter count (1,325,826 for ECMS-KD @ C=2).
        """
        total = sum(p.numel() for p in self.parameters())
        if not include_endpoint:
            ep = sum(p.numel() for p in self.endpoint_branch.parameters())
            total -= ep
        return total

    def forward(
        self,
        inputs: Dict[str, torch.Tensor],
        valid_masks: Dict[str, torch.Tensor],
        effective_masks: Dict[str, torch.Tensor],
    ) -> Dict[str, Any]:
        """
        Student forward pass for both training and standalone inference (no teacher branch required).

        Args:
            inputs: Dict[k, FloatTensor(B, L_k, d_k)], multimodal input sequences
            valid_masks: Dict[k, BoolTensor(B, L_k)], valid temporal positions excluding padding
            effective_masks: Dict[k, BoolTensor(B, L_k)], effective observation indicators a_{k,t}
        """
        batch_size = inputs["l"].size(0)
        device = inputs["l"].device
        dtype = inputs["l"].dtype
        d = self.config.hidden_dim

        # 0. Compute valid lengths T_k and observed frame counts n_k (Eq. 2)
        lengths: Dict[str, torch.Tensor] = {
            k: valid_masks[k].sum(dim=-1) for k in MODALITY_KEYS
        }
        obs_counts: Dict[str, torch.Tensor] = {
            k: effective_masks[k].sum(dim=-1) for k in MODALITY_KEYS
        }
        has_obs_mod: Dict[str, torch.Tensor] = {
            k: obs_counts[k] > 0 for k in MODALITY_KEYS
        }
        needs_sub_mod: Dict[str, torch.Tensor] = {
            k: obs_counts[k] < lengths[k] for k in MODALITY_KEYS
        }
        any_observed = (
            obs_counts["l"] + obs_counts["a"] + obs_counts["v"]
        ) > 0  # sum_k n_k > 0

        # 1. Mask student inputs prior to encoding (Eq. 3) and pass through modality encoders (Eq. 7)
        masked_inputs = apply_student_input_mask(inputs, effective_masks)
        encoded_seqs: Dict[str, torch.Tensor] = {}
        pooled_obs: Dict[str, torch.Tensor] = {}
        for k in MODALITY_KEYS:
            encoded_seqs[k] = self.encoders[k](masked_inputs[k], effective_masks[k])
            pooled_obs[k] = masked_mean_pool(encoded_seqs[k], effective_masks[k])  # Eq. 12

        # 2. Affective context estimation and emotion-conditioned substitution (Sec. III-D & III-E)
        h_obs = inputs["l"].new_zeros((batch_size, d))
        e_s = inputs["l"].new_zeros((batch_size, d))
        alpha_weights = inputs["l"].new_zeros((batch_size, 3))

        anchors_hat: Dict[str, torch.Tensor] = {
            k: inputs["l"].new_zeros((batch_size, d)) for k in MODALITY_KEYS
        }
        substitute_seqs: Dict[str, torch.Tensor] = {
            k: inputs["l"].new_zeros((batch_size, inputs[k].size(1), d))
            for k in MODALITY_KEYS
        }
        completed_seqs: Dict[str, torch.Tensor] = {}

        obs_sample_idx = torch.nonzero(any_observed, as_tuple=False).squeeze(-1)

        if self.uses_ecs and obs_sample_idx.numel() > 0:
            h_obs, e_s, alpha_weights = self.context_predictor(pooled_obs, has_obs_mod)
            cond_g = torch.cat([h_obs, e_s], dim=-1)  # (B, 2*d)

            # Gather concatenated observed sequences H_obs^s for cross-attention keys/values (Eq. 20)
            obs_kv_all, obs_kv_pad_all = gather_observed_sequences(
                encoded_seqs, effective_masks, obs_sample_idx
            )
            # Map global batch indices -> local indices in obs_sample_idx
            row_map = torch.full((batch_size,), -1, dtype=torch.long, device=device)
            row_map[obs_sample_idx] = torch.arange(
                obs_sample_idx.numel(), device=device, dtype=torch.long
            )

            use_pos = self.mode != "ecms_no_pos"
            for k in MODALITY_KEYS:
                # Run generator G_k only on samples with (sum_m n_m > 0) and (n_k < T_k, i.e., k in U)
                sub_mask_b = any_observed & needs_sub_mod[k]
                sub_idx = torch.nonzero(sub_mask_b, as_tuple=False).squeeze(-1)
                if sub_idx.numel() > 0:
                    local_rows = row_map[sub_idx]
                    seq_len_k = inputs[k].size(1)
                    pos_k = self.pos_encoding(seq_len_k, device=device, dtype=dtype)
                    h_hat_k, h_seq_hat_k, _ = self.generators[k](
                        cond_g=cond_g[sub_idx],
                        target_len=seq_len_k,
                        obs_kv=obs_kv_all[local_rows],
                        obs_kv_padding_mask=obs_kv_pad_all[local_rows],
                        pos_enc=pos_k,
                        use_positional_encoding=use_pos,
                    )
                    anchors_hat[k][sub_idx] = h_hat_k
                    substitute_seqs[k][sub_idx] = h_seq_hat_k

        elif self.mode == "learnable_token" and obs_sample_idx.numel() > 0:
            for k in MODALITY_KEYS:
                tok = self.learnable_tokens[k]  # (d,)
                anchors_hat[k] = tok.unsqueeze(0).expand(batch_size, -1)
                substitute_seqs[k] = tok.view(1, 1, d).expand(
                    batch_size, inputs[k].size(1), d
                )

        # 3. Assemble completed sequences H_tilde_k position by position (Eq. 22) and mean-pool (Eq. 23)
        pooled_completed: Dict[str, torch.Tensor] = {}
        for k in MODALITY_KEYS:
            missing_valid_mask = valid_masks[k] & (~effective_masks[k])
            # Retain H_k^s[t] at observed positions, insert H_hat_k[t] at missing valid positions, keep 0 at padding
            h_tilde_k = torch.where(
                effective_masks[k].unsqueeze(-1),
                encoded_seqs[k],
                torch.where(
                    missing_valid_mask.unsqueeze(-1),
                    substitute_seqs[k],
                    torch.zeros_like(encoded_seqs[k]),
                ),
            )
            completed_seqs[k] = h_tilde_k
            pooled_completed[k] = masked_mean_pool(h_tilde_k, valid_masks[k])

        # 4. Multimodal fusion & prediction (Eq. 24); route fully masked samples (sum_k n_k == 0) to endpoint branch
        concat_tilde = torch.cat(
            [pooled_completed[k] for k in MODALITY_KEYS], dim=-1
        )  # (B, 3*d)
        z_s = self.fusion(concat_tilde)
        logits_s = self.classifier(z_s)

        if (~any_observed).any():
            empty_idx = torch.nonzero(~any_observed, as_tuple=False).squeeze(-1)
            sub_lengths = {k: lengths[k][empty_idx] for k in MODALITY_KEYS}
            z_emp, logits_emp, _ = self.endpoint_branch(sub_lengths, self.classifier)
            z_s = z_s.clone()
            logits_s = logits_s.clone()
            z_s[empty_idx] = z_emp
            logits_s[empty_idx] = logits_emp

        probs_s = F.softmax(logits_s, dim=-1)

        return {
            "encoded_seqs": encoded_seqs,            # H_k^s
            "pooled_obs": pooled_obs,                # h_k^s
            "alpha_weights": alpha_weights,          # alpha_k (B, 3)
            "h_obs": h_obs,                          # h_obs (B, d)
            "e_s": e_s,                              # e^s (B, d)
            "anchors_hat": anchors_hat,              # h_hat_u (B, d)
            "substitute_seqs": substitute_seqs,      # H_hat_u (B, L_u, d)
            "completed_seqs": completed_seqs,        # H_tilde_k (B, L_k, d)
            "pooled_completed": pooled_completed,    # h_tilde_k (B, d)
            "z_s": z_s,                              # z^s (B, d)
            "logits": logits_s,                      # (B, C)
            "probs": probs_s,                        # p^s (B, C)
            "obs_counts": obs_counts,                # n_k
            "lengths": lengths,                      # T_k
            "needs_sub_mod": needs_sub_mod,          # k in U
            "any_observed": any_observed,            # O != empty
        }


class ECMSKD(nn.Module):
    """
    Joint teacher-student framework for ECMS-KD:
    - During training: runs both TeacherModel (complete inputs) and StudentModel (masked inputs);
    - During inference: only `self.student(...)` is needed and can be saved/deployed standalone.
    """

    def __init__(self, config: Optional[ECMSKDConfig] = None) -> None:
        super().__init__()
        self.config = config or ECMSKDConfig()
        self.teacher = TeacherModel(self.config)
        self.student = StudentModel(self.config)

    def forward(
        self,
        inputs: Dict[str, torch.Tensor],
        valid_masks: Dict[str, torch.Tensor],
        effective_masks: Dict[str, torch.Tensor],
        run_teacher: bool = True,
    ) -> Dict[str, Any]:
        student_out = self.student(inputs, valid_masks, effective_masks)
        teacher_out = (
            self.teacher(inputs, valid_masks) if run_teacher else None
        )
        return {
            "teacher": teacher_out,
            "student": student_out,
        }
