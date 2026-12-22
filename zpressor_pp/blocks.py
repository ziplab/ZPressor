"""Elastic budget-modulated cross-view fusion blocks (Eqs. 8-9).

Retains ZPressor's clean architecture-agnostic Pre-LN Transformer structure
(Cross-Attention + Self-Attention + MLP) while adding:
  1. Elastic compression-ratio AdaLN-Zero conditioning from b_k = [log(V/N*), N*/V, log(1+M)].
  2. Additive log-affinity bias log(K_{a_k, s} + eps) inside Cross-Attention.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def _modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Apply AdaLN affine modulation: (1 + scale) * x + shift."""
    return x * (1.0 + scale) + shift


class AffinityBiasedCrossAttention(nn.Module):
    """Multi-head cross-attention with per-support-view additive log-affinity bias.

    Uses PyTorch native scaled_dot_product_attention (Flash/MemEfficient compatible).
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        learnable_affinity_scale: bool = True,
    ) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim={dim} must be divisible by num_heads={num_heads}")
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.q_proj = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv_proj = nn.Linear(dim, 2 * dim, bias=qkv_bias)
        self.out_proj = nn.Linear(dim, dim)
        self.attn_drop = attn_drop
        self.proj_drop = nn.Dropout(proj_drop)

        if learnable_affinity_scale:
            self.aff_scale = nn.Parameter(torch.ones(1, num_heads, 1, 1))
        else:
            self.register_buffer("aff_scale", torch.ones(1, 1, 1, 1))

    def forward(
        self,
        query: torch.Tensor,
        context: torch.Tensor,
        log_aff_bias: Optional[torch.Tensor] = None,
        key_valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            query: Anchor tokens [N_groups, P, C].
            context: Flattened support neighborhood tokens [N_groups, M * P, C].
            log_aff_bias: Optional per-token log-affinity bias [N_groups, 1, 1, M * P].
            key_valid_mask: Optional boolean mask [N_groups, 1, 1, M * P] (True = valid,
                False = padded/masked out with -inf; used by hard_top1 Voronoi routing).

        Returns:
            Updated anchor tokens [N_groups, P, C].
        """
        n_grp, p_q, c_dim = query.shape
        p_kv = context.shape[1]

        q = (
            self.q_proj(query)
            .reshape(n_grp, p_q, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )
        kv = (
            self.kv_proj(context)
            .reshape(n_grp, p_kv, 2, self.num_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
        )
        k, v = kv[0], kv[1]

        has_valid: Optional[torch.Tensor] = None
        if key_valid_mask is not None:
            # Explicit masked SDPA for hard_top1 Voronoi routing: padded keys receive -inf
            # so dummy views never leak into attention. For empty Voronoi clusters (all False),
            # temporarily unmask key 0 to avoid softmax(-inf) NaN and zero the output below.
            has_valid = key_valid_mask.any(dim=-1, keepdim=True)  # [N_groups, 1, 1, 1]
            safe_valid = key_valid_mask
            if not bool(has_valid.all()):
                safe_valid = key_valid_mask.clone()
                empty_rows = ~has_valid.view(n_grp)
                safe_valid[empty_rows, :, :, 0] = True
            if log_aff_bias is not None:
                attn_bias = self.aff_scale.to(dtype=q.dtype) * log_aff_bias.to(dtype=q.dtype)
                attn_bias = attn_bias.masked_fill(~safe_valid, float("-inf"))
            else:
                attn_bias = torch.zeros(
                    (n_grp, 1, 1, p_kv), device=q.device, dtype=q.dtype
                ).masked_fill(~safe_valid, float("-inf"))
            out = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=attn_bias,
                dropout_p=self.attn_drop if self.training else 0.0,
            )
        elif log_aff_bias is not None:
            # Exact rank-1 augmented-dimension embedding of per-key additive bias:
            #   (q . k + (sqrt(d) * aff_scale) * log_aff_bias) / sqrt(d)
            #   = (q . k) / sqrt(d) + aff_scale * log_aff_bias
            # Keeping attn_mask=None allows PyTorch SDPA to dispatch directly to
            # FlashAttention-2 / Memory-Efficient Attention (O(N) memory, exact
            # gradients for aff_scale) instead of falling back to O(N^2) math SDPA
            # when aff_scale.requires_grad is True.
            d = self.head_dim
            scale = 1.0 / math.sqrt(d)
            d_aug = ((d + 1 + 7) // 8) * 8
            pad_rest = d_aug - d - 1
            q_bias = (self.aff_scale.to(dtype=q.dtype) * math.sqrt(d)).expand(
                n_grp, self.num_heads, p_q, 1
            )
            k_bias = (
                log_aff_bias.to(dtype=k.dtype)
                .transpose(-2, -1)
                .expand(n_grp, self.num_heads, p_kv, 1)
            )
            if pad_rest > 0:
                q_aug = torch.cat(
                    [q, q_bias, q.new_zeros(n_grp, self.num_heads, p_q, pad_rest)],
                    dim=-1,
                )
                k_aug = torch.cat(
                    [k, k_bias, k.new_zeros(n_grp, self.num_heads, p_kv, pad_rest)],
                    dim=-1,
                )
            else:
                q_aug = torch.cat([q, q_bias], dim=-1)
                k_aug = torch.cat([k, k_bias], dim=-1)
            v_aug = F.pad(v, (0, d_aug - d))
            out = F.scaled_dot_product_attention(
                q_aug,
                k_aug,
                v_aug,
                attn_mask=None,
                dropout_p=self.attn_drop if self.training else 0.0,
                scale=scale,
            )[..., :d]
        else:
            out = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=None,
                dropout_p=self.attn_drop if self.training else 0.0,
            )
        out = out.transpose(1, 2).reshape(n_grp, p_q, c_dim)
        res = self.proj_drop(self.out_proj(out))
        if has_valid is not None and not bool(has_valid.all()):
            res = res * has_valid.squeeze(-1).to(dtype=res.dtype)
        return res


class MultiHeadSelfAttention(nn.Module):
    """Standard multi-head self-attention using PyTorch SDPA."""

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim={dim} must be divisible by num_heads={num_heads}")
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.qkv = nn.Linear(dim, 3 * dim, bias=qkv_bias)
        self.out_proj = nn.Linear(dim, dim)
        self.attn_drop = attn_drop
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n_grp, p_len, c_dim = x.shape
        qkv = (
            self.qkv(x)
            .reshape(n_grp, p_len, 3, self.num_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv[0], qkv[1], qkv[2]
        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.attn_drop if self.training else 0.0,
        )
        out = out.transpose(1, 2).reshape(n_grp, p_len, c_dim)
        return self.proj_drop(self.out_proj(out))


class ElasticZPressorPPBlock(nn.Module):
    """Single Pre-LN Cross-Attn + Self-Attn + MLP block with AdaLN-Zero conditioning."""

    def __init__(
        self,
        dim: int,
        cond_dim: int,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        use_adaln: bool = True,
        use_self_attn: bool = True,
        learnable_affinity_scale: bool = True,
    ) -> None:
        super().__init__()
        self.use_adaln = use_adaln
        self.use_self_attn = use_self_attn

        # Pre-LN layers (elementwise_affine=False when modulated by AdaLN-Zero)
        affine = not use_adaln
        self.norm_ca_q = nn.LayerNorm(dim, elementwise_affine=affine)
        self.norm_ca_kv = nn.LayerNorm(dim, elementwise_affine=True)
        self.cross_attn = AffinityBiasedCrossAttention(
            dim=dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            attn_drop=attn_drop,
            proj_drop=drop,
            learnable_affinity_scale=learnable_affinity_scale,
        )

        if use_self_attn:
            self.norm_sa = nn.LayerNorm(dim, elementwise_affine=affine)
            self.self_attn = MultiHeadSelfAttention(
                dim=dim,
                num_heads=num_heads,
                qkv_bias=qkv_bias,
                attn_drop=attn_drop,
                proj_drop=drop,
            )

        self.norm_mlp = nn.LayerNorm(dim, elementwise_affine=affine)
        hidden_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(approximate="tanh"),
            nn.Dropout(drop),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(drop),
        )

        if use_adaln:
            num_chunks = 9 if use_self_attn else 6
            self.adaln_proj = nn.Sequential(
                nn.SiLU(),
                nn.Linear(cond_dim, num_chunks * dim),
            )
            # Zero-initialize modulation projection (DiT AdaLN-Zero)
            nn.init.zeros_(self.adaln_proj[1].weight)
            nn.init.zeros_(self.adaln_proj[1].bias)

    def forward(
        self,
        anchor: torch.Tensor,
        context: torch.Tensor,
        cond_emb: Optional[torch.Tensor] = None,
        log_aff_bias: Optional[torch.Tensor] = None,
        key_valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            anchor: [N_groups, P, C]
            context: [N_groups, M * P, C]
            cond_emb: Optional budget conditioning embedding [N_groups, cond_dim]
            log_aff_bias: Optional log-affinity bias [N_groups, 1, 1, M * P]
            key_valid_mask: Optional boolean mask [N_groups, 1, 1, M * P]
        """
        ctx_norm = self.norm_ca_kv(context)

        if self.use_adaln:
            if cond_emb is None:
                raise ValueError("cond_emb is required when use_adaln=True")
            mod = self.adaln_proj(cond_emb).unsqueeze(1)  # [N_groups, 1, num_chunks * C]
            if self.use_self_attn:
                (
                    shift_ca,
                    scale_ca,
                    gate_ca,
                    shift_sa,
                    scale_sa,
                    gate_sa,
                    shift_mlp,
                    scale_mlp,
                    gate_mlp,
                ) = mod.chunk(9, dim=-1)
            else:
                (
                    shift_ca,
                    scale_ca,
                    gate_ca,
                    shift_mlp,
                    scale_mlp,
                    gate_mlp,
                ) = mod.chunk(6, dim=-1)

            q_in = _modulate(self.norm_ca_q(anchor), shift_ca, scale_ca)
            anchor = anchor + gate_ca * self.cross_attn(
                q_in, ctx_norm, log_aff_bias=log_aff_bias, key_valid_mask=key_valid_mask
            )

            if self.use_self_attn:
                sa_in = _modulate(self.norm_sa(anchor), shift_sa, scale_sa)
                anchor = anchor + gate_sa * self.self_attn(sa_in)

            mlp_in = _modulate(self.norm_mlp(anchor), shift_mlp, scale_mlp)
            anchor = anchor + gate_mlp * self.mlp(mlp_in)
        else:
            anchor = anchor + self.cross_attn(
                self.norm_ca_q(anchor),
                ctx_norm,
                log_aff_bias=log_aff_bias,
                key_valid_mask=key_valid_mask,
            )
            if self.use_self_attn:
                anchor = anchor + self.self_attn(self.norm_sa(anchor))
            anchor = anchor + self.mlp(self.norm_mlp(anchor))

        return anchor
