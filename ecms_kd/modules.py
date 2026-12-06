"""
Core neural building blocks for ECMS-KD:
- ModalityEncoder: Modality-specific linear projection + 2-layer Transformer encoder (Sec. III-C, Eq. 4-7)
- ObservedContextPredictor: Affective importance weighting and student context predictor (Sec. III-D, Eq. 12-15)
- SinusoidalPositionalEncoding: Fixed sinusoidal positional encoding (Sec. III-E, Eq. 19)
- ModalitySubstitutionGenerator: Global semantic anchor & cross-attention refinement (Sec. III-E, Eq. 17-21)
- LengthEndpointBranch: Length-only endpoint branch for fully masked inputs at rho = 1.0 (Sec. IV-D)
"""

import math
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence

from .config import MODALITY_KEYS


def masked_mean_pool(seq: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """
    Masked temporal mean pooling (Eq. 8, Eq. 12, Eq. 23).
    Averages only over positions where mask == True; safely returns zeros if mask is all False.

    Args:
        seq: FloatTensor(B, L, d)
        mask: BoolTensor(B, L)
    Returns:
        pooled: FloatTensor(B, d)
    """
    mask_f = mask.unsqueeze(-1).to(seq.dtype)
    counts = mask_f.sum(dim=1).clamp_min(1.0)
    return (seq * mask_f).sum(dim=1) / counts


class SinusoidalPositionalEncoding(nn.Module):
    """
    Fixed sinusoidal positional encoding P_u in R^{T_u x d} (Sec. III-E, Eq. 19) with zero trainable parameters:
        P_u[t, 2r]   = sin(t / 10000^{2r/d})
        P_u[t, 2r+1] = cos(t / 10000^{2r/d})
    """

    def __init__(self, d_model: int = 128, max_len: int = 512) -> None:
        super().__init__()
        assert d_model % 2 == 0, "d_model must be even"
        self.d_model = d_model
        pe = self._build_pe(max_len, d_model, torch.device("cpu"), torch.float32)
        self.register_buffer("pe", pe, persistent=False)

    @staticmethod
    def _build_pe(
        length: int, d_model: int, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        position = torch.arange(0, length, device=device, dtype=dtype).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, device=device, dtype=dtype)
            * (-math.log(10000.0) / d_model)
        )
        pe = torch.zeros(length, d_model, device=device, dtype=dtype)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return pe

    def forward(
        self, seq_len: int, device: torch.device, dtype: torch.dtype = torch.float32
    ) -> torch.Tensor:
        if seq_len > self.pe.size(0):
            self.pe = self._build_pe(seq_len, self.d_model, device, dtype)
        return self.pe[:seq_len].to(device=device, dtype=dtype)


class ModalityEncoder(nn.Module):
    """
    Modality-specific encoder E_k(.) = Transformer_k(Proj_k(.)) (Sec. III-C, Eq. 4-7).
    - Teacher branch passes valid_mask, excluding sequence padding from attention;
    - Student branch passes effective observation mask a_k, excluding both missing positions and padding
      from self-attention keys/values. When n_k == 0 for a sample, that sample bypasses the encoder
      and outputs a zero tensor 0_{L_k x d} (Eq. 7).
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 128,
        num_heads: int = 8,
        num_layers: int = 2,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.proj = nn.Linear(in_dim, hidden_dim, bias=True)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer=encoder_layer,
            num_layers=num_layers,
            enable_nested_tensor=False,
        )

    def forward(self, x: torch.Tensor, obs_mask: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: FloatTensor(B, L, in_dim)
            obs_mask: BoolTensor(B, L), True where temporal positions are valid and observed
        Returns:
            h: FloatTensor(B, L, hidden_dim)
        """
        batch_size, seq_len, _ = x.shape
        out = x.new_zeros((batch_size, seq_len, self.hidden_dim))

        n_k = obs_mask.sum(dim=-1)  # (B,)
        active_idx = torch.nonzero(n_k > 0, as_tuple=False).squeeze(-1)
        if active_idx.numel() == 0:
            return out

        x_active = self.proj(x[active_idx])
        # In PyTorch src_key_padding_mask, True marks ignored positions (missing or padded).
        # Because active_idx satisfies n_k > 0, every row has at least one False, preventing all-masked NaNs.
        key_padding_mask = ~obs_mask[active_idx].bool()
        h_active = self.transformer(x_active, src_key_padding_mask=key_padding_mask)

        # Zero out missing and padded slots; missing valid slots are later filled by generated substitutes
        h_active = h_active * obs_mask[active_idx].unsqueeze(-1).to(h_active.dtype)
        out[active_idx] = h_active
        return out


class ObservedContextPredictor(nn.Module):
    """
    Student-side affective importance weighting and affective context predictor (Sec. III-D, Eq. 13-15):
        alpha_k = exp(w_alpha^T tanh(W_alpha h_k^s + b_alpha)) / sum_{j in O} exp(...)
        h_obs   = sum_{k in O} alpha_k h_k^s
        e^s     = tanh(W_e^s h_obs + b_e^s)
    Parameter count: (128*128 + 128 + 128) + (128*128 + 128) = 16,640 + 16,512 = 33,152.
    """

    def __init__(self, hidden_dim: int = 128) -> None:
        super().__init__()
        self.W_alpha = nn.Linear(hidden_dim, hidden_dim, bias=True)
        self.w_alpha = nn.Linear(hidden_dim, 1, bias=False)
        self.context_proj = nn.Linear(hidden_dim, hidden_dim, bias=True)

    def forward(
        self,
        pooled_obs: Dict[str, torch.Tensor],
        has_obs_mod: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            pooled_obs: Dict[k, FloatTensor(B, d)], masked pooled representations h_k^s (Eq. 12)
            has_obs_mod: Dict[k, BoolTensor(B,)], True iff k in O (i.e., n_k > 0)
        Returns:
            h_obs: FloatTensor(B, d)
            e_s: FloatTensor(B, d)
            alpha: FloatTensor(B, 3) corresponding to [alpha_l, alpha_a, alpha_v], strictly 0 for unobserved modalities
        """
        h_stack = torch.stack([pooled_obs[k] for k in MODALITY_KEYS], dim=1)  # (B, 3, d)
        m_stack = torch.stack([has_obs_mod[k] for k in MODALITY_KEYS], dim=1)  # (B, 3)

        raw_scores = self.w_alpha(torch.tanh(self.W_alpha(h_stack))).squeeze(-1)  # (B, 3)
        any_obs = m_stack.any(dim=-1)  # (B,)

        alpha = raw_scores.new_zeros(raw_scores.shape)
        if any_obs.any():
            valid_scores = raw_scores[any_obs].masked_fill(
                ~m_stack[any_obs], float("-inf")
            )
            alpha[any_obs] = F.softmax(valid_scores, dim=-1)

        h_obs = (alpha.unsqueeze(-1) * h_stack).sum(dim=1)  # (B, d)
        e_s = torch.tanh(self.context_proj(h_obs))  # (B, d)
        # Zero out completely unobserved samples (e.g., rho = 1.0)
        e_s = e_s * any_obs.unsqueeze(-1).to(e_s.dtype)
        return h_obs, e_s, alpha


class ModalitySubstitutionGenerator(nn.Module):
    """
    Modality-specific emotion-conditioned dynamic substitution generator G_u(.) (Sec. III-E, Eq. 17-21):
        h_hat_u = W_{u,2} GELU(W_{u,1} g + b_{u,1}) + b_{u,2}
        Q_u     = Repeat(W_q^u h_hat_u, T_u) + P_u
        DeltaH_u = MCA_u(Q_u, H_obs^s, H_obs^s)
        H_hat_u = Repeat(h_hat_u, T_u) + DeltaH_u
    Parameters per modality: 32,896 + 16,512 + 16,384 + 66,048 = 131,840.
    """

    def __init__(
        self,
        hidden_dim: int = 128,
        num_heads: int = 8,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.fc1 = nn.Linear(2 * hidden_dim, hidden_dim, bias=True)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim, bias=True)

        # Eq. 18: W_q^u in R^{d x d} without bias (matches exact 1,325,826 params in Table X)
        self.query_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )

    def forward(
        self,
        cond_g: torch.Tensor,
        target_len: int,
        obs_kv: torch.Tensor,
        obs_kv_padding_mask: torch.Tensor,
        pos_enc: torch.Tensor,
        use_positional_encoding: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            cond_g: FloatTensor(B_sub, 2*d), conditioning vector g = [h_obs; e^s]
            target_len: Target modality padded sequence length L_u
            obs_kv: FloatTensor(B_sub, L_obs_max, d), concatenated observed student sequence H_obs^s
            obs_kv_padding_mask: BoolTensor(B_sub, L_obs_max), True for batch-alignment padding in obs_kv
            pos_enc: FloatTensor(L_u, d), fixed sinusoidal positional encoding P_u
            use_positional_encoding: Whether to add query-side P_u (False for ECMS-KD w/o Pos. ablation)
        Returns:
            h_hat_u: FloatTensor(B_sub, d), global semantic anchor
            H_hat_u: FloatTensor(B_sub, L_u, d), refined substitute sequence
            delta_H_u: FloatTensor(B_sub, L_u, d), position-dependent cross-attention refinement
        """
        # 1. Generate global semantic anchor h_hat_u (Eq. 17)
        h_hat_u = self.fc2(self.drop(self.act(self.fc1(cond_g))))  # (B_sub, d)

        # 2. Construct modality-specific temporal queries Q_u (Eq. 18)
        q_rep = self.query_proj(h_hat_u).unsqueeze(1).expand(-1, target_len, -1)
        if use_positional_encoding:
            queries = q_rep + pos_enc.unsqueeze(0)
        else:
            queries = q_rep

        # 3. Cross-attend over observed student sequences MCA_u (Eq. 20)
        delta_h_u, _ = self.cross_attn(
            query=queries,
            key=obs_kv,
            value=obs_kv,
            key_padding_mask=obs_kv_padding_mask,
            need_weights=False,
        )

        # 4. Combine repeated anchor with position-dependent residual refinement (Eq. 21)
        h_seq_hat = h_hat_u.unsqueeze(1).expand(-1, target_len, -1) + delta_h_u
        return h_hat_u, h_seq_hat, delta_h_u


def gather_observed_sequences(
    encoded_seqs: Dict[str, torch.Tensor],
    effective_masks: Dict[str, torch.Tensor],
    sample_indices: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Implement H_obs^s = ConcatSeq({Select(H_k^s, a_k)}_{k in O}) from Eq. 20:
    For each sample in sample_indices (with at least one observed position), retain only
    positions with a_{k,t} == 1 in temporal order across modalities l -> a -> v, pad across
    the batch, and build the corresponding key_padding_mask.
    """
    selected_list: List[torch.Tensor] = []
    lengths: List[int] = []

    for idx in sample_indices.tolist():
        per_mod: List[torch.Tensor] = []
        for k in MODALITY_KEYS:
            mask_ik = effective_masks[k][idx]  # (L_k,)
            if mask_ik.any():
                per_mod.append(encoded_seqs[k][idx][mask_ik])  # (n_{i,k}, d)
        cat_seq = torch.cat(per_mod, dim=0)  # (sum_k n_{i,k}, d)
        selected_list.append(cat_seq)
        lengths.append(cat_seq.size(0))

    padded_kv = pad_sequence(selected_list, batch_first=True, padding_value=0.0)
    max_obs = padded_kv.size(1)
    len_tensor = torch.tensor(lengths, device=padded_kv.device, dtype=torch.long)
    kv_padding_mask = torch.arange(max_obs, device=padded_kv.device).unsqueeze(
        0
    ) >= len_tensor.unsqueeze(1)
    return padded_kv, kv_padding_mask


class LengthEndpointBranch(nn.Module):
    """
    Length-only endpoint prediction branch for fully masked inputs (rho = 1.0, sum_k n_k == 0)
    defined in Section IV-D (p. 11-12):
        l   = (log(1 + T_l), log(1 + T_a), log(1 + T_v))^T in R^3
        z_0 = e_0 + W_len l in R^{128}
        p_0 = softmax(W_c^s z_0 + b_c^s)
    W_len in R^{128 x 3} has no bias and e_0 in R^{128}, giving 3 * 128 + 128 = 512 trainable parameters.
    """

    def __init__(self, hidden_dim: int = 128) -> None:
        super().__init__()
        self.e_empty = nn.Parameter(torch.zeros(hidden_dim))
        self.W_len = nn.Linear(3, hidden_dim, bias=False)

    def forward(
        self, lengths: Dict[str, torch.Tensor], classifier: nn.Linear
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        l_vec = torch.stack(
            [
                torch.log1p(lengths["l"].float()),
                torch.log1p(lengths["a"].float()),
                torch.log1p(lengths["v"].float()),
            ],
            dim=-1,
        ).to(self.e_empty.device)  # (B, 3)
        z_empty = self.e_empty.unsqueeze(0) + self.W_len(l_vec)  # (B, d)
        logits = classifier(z_empty)  # (B, C)
        probs = F.softmax(logits, dim=-1)
        return z_empty, logits, probs
