"""Unified ZPressorPPCompressor module shared across all six feed-forward NVS backbones.

Supports both:
  - Explicit feed-forward 3DGS (DepthSplat, MVSplat, pixelSplat)
  - Latent NVS (LagerNVS, LVSM Decoder-Only, CLiFT)
via a single architecture-agnostic view-compression module.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as ckpt_utils

from .blocks import ElasticZPressorPPBlock
from .kernel import (
    assign_hard_top1_neighbors,
    compute_affinity_kernel,
    estimate_adaptive_count,
    select_anchors_and_neighbors,
)


@dataclass
class ZPressorPPConfig:
    """Configuration for the unified ZPressorPPCompressor module."""

    dim: int = 256
    # Optional low-rank bottleneck working width (e.g., inner_dim=128 for dim=768
    # latent NVS backbones LagerNVS/LVSM/CLiFT -> ~1.8M params matching ZPressor;
    # None uses dim directly as in 128-dim explicit 3DGS backbones).
    inner_dim: Optional[int] = None
    num_blocks: int = 6
    num_heads: int = 8
    mlp_ratio: float = 4.0
    cond_dim: Optional[int] = None  # Defaults to min(work_dim, 256)
    # Pose-free spatial-pyramid kernel & adaptive sizing (Eqs. 3-4)
    pyramid_scales: Tuple[int, ...] = (1, 2, 4)
    pyramid_weights: Optional[Tuple[float, ...]] = None
    kernel_beta: float = 2.5
    gamma: float = 1.0
    n_min: int = 2
    # Optional ablation-only pose priors (strictly 0.0 -> 100% pose-free by default)
    alpha_rot: float = 0.0
    lambda_pos: float = 0.0
    # Anchor selection & overlapping soft neighborhoods (Eqs. 5-7)
    kappa: float = 4.0
    nbr_ratio: float = 2.0
    top_m_cap: Optional[int] = 16
    use_affinity_bias: bool = True
    affinity_eps: float = 1e-4
    # Optional Table VIII inference-only selection/routing ablations (defaults = ZPressor++)
    selection_mode: str = "kernel_fps"
    routing_mode: str = "soft_topm"
    selection_seed: int = 0
    # Elastic conditioning & manifold-preserving residual gating (Eqs. 8-9)
    use_adaln: bool = True
    use_self_attn: bool = True
    use_zero_init_gate: bool = True
    init_gate_logit: float = -2.0
    # Variational IB bottleneck (Eq. 10)
    use_vib: bool = True
    vib_logvar_bias: float = -6.0
    # Elastic random-N training range
    train_budget_choices: Optional[Tuple[int, ...]] = None
    drop: float = 0.0
    attn_drop: float = 0.0
    # Per-block activation checkpointing (enables full native resolution & deeper L=8 in 24GB VRAM)
    grad_checkpoint: bool = False


@dataclass
class ZPressorPPOutput:
    """Structured output returned by ZPressorPPCompressor.forward."""

    z: torch.Tensor  # Compressed anchor latents [B, N*, P, C]
    anchor_idx: torch.Tensor  # Selected anchor view indices [B, N*]
    nbr_idx: torch.Tensor  # Overlapping support neighbor indices [B, N*, M]
    nbr_aff: torch.Tensor  # Neighbor kernel affinities [B, N*, M]
    k_mat: torch.Tensor  # Multi-view similarity kernel [B, V, V]
    n_star_per_scene: torch.Tensor  # Per-scene spectral-entropy estimate [B]
    r_eff: torch.Tensor  # Continuous effective rank r_eff(K) [B]
    n_used: int  # Actual anchor count used in this forward pass
    kl_loss: torch.Tensor  # Scalar VIB KL divergence regularization term


class ZPressorPPCompressor(nn.Module):
    """Single unified adaptive bottleneck-aware multi-view compressor.

    Operates strictly along the view dimension while preserving each anchor
    view's spatial token layout (P tokens). Plugs into explicit 3DGS backbones
    and frozen latent NVS backbones without architectural changes.
    """

    def __init__(self, cfg: Optional[ZPressorPPConfig] = None, **kwargs) -> None:
        super().__init__()
        if cfg is None:
            cfg = ZPressorPPConfig(**kwargs)
        elif kwargs:
            raise ValueError("Pass either cfg or keyword arguments, not both.")
        self.cfg = cfg

        dim = cfg.dim
        work_dim = cfg.inner_dim if cfg.inner_dim is not None else dim
        self.work_dim = work_dim
        cond_dim = cfg.cond_dim if cfg.cond_dim is not None else min(work_dim, 256)

        # Optional bottleneck input projection (e.g., 768 -> 128 on latent NVS backbones)
        self.in_proj: nn.Module = (
            nn.Linear(dim, work_dim, bias=False) if work_dim != dim else nn.Identity()
        )

        # Eq. (8): 3D bottleneck descriptor b_k -> conditioning embedding
        if cfg.use_adaln:
            self.budget_mlp = nn.Sequential(
                nn.Linear(3, cond_dim),
                nn.SiLU(),
                nn.Linear(cond_dim, cond_dim),
            )
        else:
            self.budget_mlp = None

        self.blocks = nn.ModuleList(
            [
                ElasticZPressorPPBlock(
                    dim=work_dim,
                    cond_dim=cond_dim,
                    num_heads=cfg.num_heads,
                    mlp_ratio=cfg.mlp_ratio,
                    drop=cfg.drop,
                    attn_drop=cfg.attn_drop,
                    use_adaln=cfg.use_adaln,
                    use_self_attn=cfg.use_self_attn,
                    learnable_affinity_scale=cfg.use_affinity_bias,
                )
                for _ in range(cfg.num_blocks)
            ]
        )

        self.final_norm = nn.LayerNorm(work_dim)

        # Eq. (9): Manifold-preserving zero-initialized residual projection + scalar gate
        self.out_proj = nn.Linear(work_dim, dim)
        if cfg.use_zero_init_gate:
            nn.init.zeros_(self.out_proj.weight)
            nn.init.zeros_(self.out_proj.bias)
            self.res_gate = nn.Parameter(torch.tensor(float(cfg.init_gate_logit)))
            self.res_gate._no_weight_decay = True  # type: ignore[attr-defined]
        else:
            self.register_parameter("res_gate", None)

        # Eq. (10): Lightweight variational bottleneck head
        if cfg.use_vib:
            self.logvar_head = nn.Linear(work_dim, dim)
            nn.init.zeros_(self.logvar_head.weight)
            nn.init.constant_(self.logvar_head.bias, float(cfg.vib_logvar_bias))
        else:
            self.logvar_head = None

    def _sample_training_budget(
        self,
        num_views: int,
        budget_cap: Optional[int] = None,
        train_choices: Optional[Sequence[int]] = None,
    ) -> int:
        """Sample anchor count N uniformly for elastic single-checkpoint training.

        Strictly ensures N < V whenever V > n_min so at least 1 support view is
        compressed in every training step (prevents DDP unused-parameter errors).
        """
        choices = train_choices if train_choices is not None else self.cfg.train_budget_choices
        upper = num_views if budget_cap is None else min(int(budget_cap), num_views)
        lower = min(self.cfg.n_min, upper)
        hi = max(lower, min(upper, num_views - 1))

        if choices is not None:
            valid = [int(c) for c in choices if lower <= int(c) <= hi]
            if valid:
                idx = int(torch.randint(0, len(valid), (1,)).item())
                return valid[idx]

        # Default broad elastic range: [lower, hi]
        if hi <= lower:
            return lower
        return int(torch.randint(lower, hi + 1, (1,)).item())

    def forward(
        self,
        x: torch.Tensor,
        dirs: Optional[torch.Tensor] = None,
        positions: Optional[torch.Tensor] = None,
        target_rel: Optional[torch.Tensor] = None,
        grid_shape: Optional[Tuple[int, int]] = None,
        fixed_n: Optional[int] = None,
        budget_cap: Optional[int] = None,
        gamma_override: Optional[float] = None,
        top_m_override: Optional[int] = None,
        elastic_train_sample: bool = True,
    ) -> ZPressorPPOutput:
        """Compress V encoded source views into N* enriched anchor views.

        Args:
            x: Encoded source features [B, V, P, C].
            dirs: Optional unit camera viewing directions [B, V, 3]. Omit or set
                alpha_rot=0 for pose-free mode.
            positions: Optional camera centers [B, V, 3].
            target_rel: Optional source-target relevance [B, V] to activate
                zero-overhead query-guided selection (ZPressor++ (Query-Guided)) using identical weights.
            grid_shape: Optional (H_p, W_p) layout for 4x4 spatial descriptor pooling.
            fixed_n: Optional explicit integer anchor count (for matched-budget
                evaluation or ablations). When None at eval time, N* is automatically
                inferred from spectral entropy r_eff(K).
            budget_cap: Optional upper bound N_max <= V (e.g., matched decoder budget A).
            gamma_override: Optional continuous information-retention multiplier gamma.
            top_m_override: Optional override for support neighborhood size M.
            elastic_train_sample: When True during self.training and fixed_n is None,
                samples N uniformly for elastic single-checkpoint generalization.

        Returns:
            ZPressorPPOutput containing compressed latents Z [B, N*, P, C], indices,
            diagnostics (K, r_eff, N*), and VIB KL regularization loss.
        """
        if x.ndim != 4:
            raise ValueError(f"Expected x of shape [B, V, P, C], got {tuple(x.shape)}")
        bsz, num_views, num_tokens, dim = x.shape
        if dim != self.cfg.dim:
            raise ValueError(f"Expected feature dim={self.cfg.dim}, got {dim}")

        # 1. Pose-free multi-scale spatial-pyramid visual similarity kernel K (Eq. 3)
        k_mat = compute_affinity_kernel(
            x=x,
            pyramid_scales=self.cfg.pyramid_scales,
            pyramid_weights=self.cfg.pyramid_weights,
            grid_shape=grid_shape,
            kernel_beta=self.cfg.kernel_beta,
            dirs=dirs,
            alpha_rot=self.cfg.alpha_rot,
        )

        # 2. Spectral-entropy adaptive bottleneck sizing (Eq. 4)
        gamma = self.cfg.gamma if gamma_override is None else float(gamma_override)
        n_star_per_scene, r_eff = estimate_adaptive_count(
            k_mat=k_mat,
            gamma=gamma,
            n_min=self.cfg.n_min,
            n_max=budget_cap,
        )

        if fixed_n is not None:
            n_used = max(1, min(int(fixed_n), num_views))
        elif self.training and elastic_train_sample:
            n_used = self._sample_training_budget(num_views, budget_cap=budget_cap)
        else:
            # Batched execution: for B=1 uses exact per-scene N*; for B>1 uses max(N*)
            n_used = int(n_star_per_scene.max().item())

        # 3. Deterministic anchor selection & support neighborhoods (Eqs. 5-7)
        view_feats = x.mean(dim=2) if self.cfg.selection_mode == "feat_kmeans" else None
        anchor_idx, nbr_idx, nbr_aff = select_anchors_and_neighbors(
            k_mat=k_mat,
            num_anchors=n_used,
            positions=positions,
            lambda_pos=self.cfg.lambda_pos,
            target_rel=target_rel,
            kappa=self.cfg.kappa,
            top_m=top_m_override,
            nbr_ratio=self.cfg.nbr_ratio,
            top_m_cap=self.cfg.top_m_cap,
            selection_mode=self.cfg.selection_mode,
            dirs=dirs,
            view_feats=view_feats,
            selection_seed=self.cfg.selection_seed,
        )

        nbr_valid_mask: Optional[torch.Tensor] = None
        if self.cfg.routing_mode == "hard_top1":
            nbr_idx, nbr_aff, nbr_valid_mask = assign_hard_top1_neighbors(
                k_mat=k_mat,
                anchor_idx=anchor_idx,
            )
        elif self.cfg.routing_mode != "soft_topm":
            raise ValueError(
                f"Unknown routing_mode='{self.cfg.routing_mode}'. "
                "Expected 'soft_topm' or 'hard_top1'."
            )

        # Gather anchor features: [B, N*, P, C]
        gather_anc = anchor_idx[:, :, None, None].expand(-1, -1, num_tokens, dim)
        x_anc = x.gather(dim=1, index=gather_anc)

        # Edge case: no compression requested (N* == V -> zero support views)
        num_nbrs = nbr_idx.shape[-1]
        if num_nbrs == 0:
            zero_kl = x.new_zeros((), dtype=torch.float32)
            return ZPressorPPOutput(
                z=x_anc,
                anchor_idx=anchor_idx,
                nbr_idx=nbr_idx,
                nbr_aff=nbr_aff,
                k_mat=k_mat,
                n_star_per_scene=n_star_per_scene,
                r_eff=r_eff,
                n_used=n_used,
                kl_loss=zero_kl,
            )

        # Gather support features: [B, N*, M, P, C]
        flat_nbr_idx = nbr_idx.reshape(bsz, n_used * num_nbrs)
        gather_nbr = flat_nbr_idx[:, :, None, None].expand(-1, -1, num_tokens, dim)
        x_nbr = x.gather(dim=1, index=gather_nbr).reshape(
            bsz, n_used, num_nbrs, num_tokens, dim
        )

        # Flatten batch and anchor cluster dims and project to working bottleneck width
        n_groups = bsz * n_used
        h = self.in_proj(x_anc.reshape(n_groups, num_tokens, dim))
        ctx = self.in_proj(x_nbr.reshape(n_groups, num_nbrs * num_tokens, dim))

        # 4. Elastic compression-ratio conditioning vector b_k (Eq. 8)
        cond_emb = None
        if self.budget_mlp is not None:
            comp_ratio_log = math.log(float(num_views) / float(n_used))
            keep_ratio = float(n_used) / float(num_views)
            if nbr_valid_mask is None:
                fan_in_log = math.log(1.0 + float(num_nbrs))
                b_vec = x.new_tensor([comp_ratio_log, keep_ratio, fan_in_log]).expand(
                    n_groups, 3
                )
            else:
                m_per_anc = nbr_valid_mask.sum(dim=-1).reshape(n_groups).to(dtype=x.dtype)
                fan_in_vec = torch.log(1.0 + m_per_anc)
                b_vec = torch.stack(
                    [
                        x.new_full((n_groups,), comp_ratio_log),
                        x.new_full((n_groups,), keep_ratio),
                        fan_in_vec,
                    ],
                    dim=-1,
                )
            cond_emb = self.budget_mlp(b_vec)

        # Additive log-affinity attention bias: [B*N*, 1, 1, M*P]
        log_aff_bias = None
        if self.cfg.use_affinity_bias:
            log_aff = torch.log(nbr_aff.clamp_min(0.0) + self.cfg.affinity_eps)
            log_aff_bias = (
                log_aff.reshape(n_groups, num_nbrs, 1)
                .expand(-1, -1, num_tokens)
                .reshape(n_groups, 1, 1, num_nbrs * num_tokens)
            )

        # Per-token key validity mask for hard_top1 Voronoi padding: [B*N*, 1, 1, M*P]
        key_valid_mask = None
        if nbr_valid_mask is not None:
            key_valid_mask = (
                nbr_valid_mask.reshape(n_groups, num_nbrs, 1)
                .expand(-1, -1, num_tokens)
                .reshape(n_groups, 1, 1, num_nbrs * num_tokens)
            )

        # 5. L Pre-LN elastic cross-view fusion blocks
        use_blk_ckpt = (
            bool(self.cfg.grad_checkpoint)
            and self.training
            and torch.is_grad_enabled()
        )
        for block in self.blocks:
            if use_blk_ckpt:
                if key_valid_mask is None:
                    h = ckpt_utils.checkpoint(
                        block, h, ctx, cond_emb, log_aff_bias, use_reentrant=False
                    )
                else:
                    h = ckpt_utils.checkpoint(
                        block,
                        h,
                        ctx,
                        cond_emb,
                        log_aff_bias,
                        key_valid_mask,
                        use_reentrant=False,
                    )
            else:
                if key_valid_mask is None:
                    h = block(h, ctx, cond_emb=cond_emb, log_aff_bias=log_aff_bias)
                else:
                    h = block(
                        h,
                        ctx,
                        cond_emb=cond_emb,
                        log_aff_bias=log_aff_bias,
                        key_valid_mask=key_valid_mask,
                    )

        h = self.final_norm(h)

        # 6. Manifold-preserving zero-initialized gated residual + VIB bottleneck (Eqs. 9-10)
        delta_mu = self.out_proj(h).reshape(bsz, n_used, num_tokens, dim)

        if self.res_gate is not None:
            gate = torch.sigmoid(self.res_gate).to(dtype=delta_mu.dtype)
        else:
            gate = delta_mu.new_ones(())

        mu = x_anc + gate * delta_mu

        if self.logvar_head is not None:
            logvar = self.logvar_head(h).reshape(bsz, n_used, num_tokens, dim).clamp(-10.0, 2.0)
            # KL(N(delta_mu, sigma^2) || N(0, I)) regularizes injected fusion information
            # while remaining strictly zero-manifold-preserving at initialization.
            delta_fp32 = delta_mu.float()
            lv_fp32 = logvar.float()
            kl_loss = 0.5 * torch.mean(
                delta_fp32.pow(2) + torch.exp(lv_fp32) - 1.0 - lv_fp32
            )
            if self.training:
                std = torch.exp(0.5 * logvar).to(dtype=mu.dtype)
                z = mu + gate * std * torch.randn_like(mu)
            else:
                z = mu
        else:
            z = mu
            kl_loss = x.new_zeros((), dtype=torch.float32)

        return ZPressorPPOutput(
            z=z,
            anchor_idx=anchor_idx,
            nbr_idx=nbr_idx,
            nbr_aff=nbr_aff,
            k_mat=k_mat,
            n_star_per_scene=n_star_per_scene,
            r_eff=r_eff,
            n_used=n_used,
            kl_loss=kl_loss,
        )


class ZPressorPPDropIn(nn.Module):
    """Drop-in replacement for ZPressor in explicit 3DGS backbones
    (DepthSplat, MVSplat, pixelSplat).

    Accepts the exact [B, V, C, H, W] (or list of feature maps) interface of
    ZPressor while running the unified 100% pose-free ZPressorPPCompressor internally.
    Stores `last_kl_loss`, `last_n_used`, and `last_r_eff` after every forward pass
    so training wrappers can log adaptive N* and add beta * kl_loss cleanly.
    """

    def __init__(
        self,
        embed_dim: int = 128,
        num_heads: int = 4,
        num_layers: int = 8,
        no_self_attn: bool = False,
        gamma: float = 1.0,
        kernel_beta: float = 12.0,
        n_min: int = 2,
        n_max: Optional[int] = None,
        train_budget_choices: Optional[Tuple[int, ...]] = (4, 5, 6, 7, 8, 9, 10),
        adaptive_sizing: bool = True,
        alpha_rot: float = 0.0,
        lambda_pos: float = 0.0,
        use_vib: bool = True,
        max_spatial_tokens: Optional[int] = None,
        grad_checkpoint: bool = False,
        use_affinity_bias: bool = True,
        use_adaln: bool = True,
        use_zero_init_gate: bool = True,
        selection_mode: str = "kernel_fps",
        routing_mode: str = "soft_topm",
        fixed_n: Optional[int] = None,
    ) -> None:
        super().__init__()
        # Ensure num_heads divides embed_dim cleanly (e.g. ZPressor configs often set num_heads=1)
        valid_heads = num_heads if (embed_dim % num_heads == 0) else 1
        self.adaptive_sizing = adaptive_sizing
        self.n_max = n_max
        self.fixed_n: Optional[int] = (
            None if (fixed_n is None or int(fixed_n) <= 0) else int(fixed_n)
        )
        self.max_spatial_tokens: Optional[int] = (
            None
            if (max_spatial_tokens is None or int(max_spatial_tokens) <= 0)
            else int(max_spatial_tokens)
        )

        cfg = ZPressorPPConfig(
            dim=embed_dim,
            num_blocks=num_layers,
            num_heads=valid_heads,
            use_self_attn=not no_self_attn,
            kernel_beta=kernel_beta,
            gamma=gamma,
            n_min=n_min,
            alpha_rot=alpha_rot,
            lambda_pos=lambda_pos,
            use_affinity_bias=use_affinity_bias,
            use_adaln=use_adaln,
            use_zero_init_gate=use_zero_init_gate,
            use_vib=use_vib,
            selection_mode=selection_mode,
            routing_mode=routing_mode,
            train_budget_choices=train_budget_choices,
            grad_checkpoint=grad_checkpoint,
        )
        self.compressor = ZPressorPPCompressor(cfg)

        self.last_kl_loss: Optional[torch.Tensor] = None
        self.last_n_used: Optional[int] = None
        self.last_r_eff: Optional[torch.Tensor] = None

    def forward(
        self,
        x: torch.Tensor,
        extrinsics: Optional[torch.Tensor] = None,
        cls_token: Optional[torch.Tensor] = None,
        cluster_num: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: [B, V, C, H, W] feature maps (or single-element list).
            extrinsics: Ignored by default (100% pose-free!); only used if
                ablation flags alpha_rot > 0 or lambda_pos > 0 are explicitly set.
            cls_token: Unused (retained for ZPressor signature compatibility).
            cluster_num: When adaptive_sizing=False (or fixed matched-budget eval
                with cluster_num > 0), fixes anchor count to cluster_num.
                When adaptive_sizing=True (default ZPressor++), ignores fixed cluster_num
                during eval and infers N* automatically via spectral entropy r_eff(K),
                while sampling elastic random N during training.

        Returns:
            output: Compressed anchor feature maps [B, N*, C, H, W]
            centroids: Selected anchor view indices [B, N*]
        """
        is_list = isinstance(x, list)
        feat = x[0] if is_list else x
        bsz, num_views, c_dim, h_p, w_p = feat.shape

        # For full-resolution backbones (e.g. pixelSplat 256x256 -> 65,536 tokens),
        # compress residual deltas on a pooled working grid (<= max_spatial_tokens)
        # and bilinearly add back to full-resolution anchor features, preserving
        # exact zero-init identity and full-res high-frequency details.
        use_res_pool = (
            self.max_spatial_tokens is not None
            and self.max_spatial_tokens > 0
            and (h_p * w_p) > self.max_spatial_tokens
        )
        if use_res_pool:
            scale_factor = math.sqrt((h_p * w_p) / float(self.max_spatial_tokens))
            h_work = max(4, int(round(h_p / scale_factor)))
            w_work = max(4, int(round(w_p / scale_factor)))
            feat_work = F.adaptive_avg_pool2d(
                feat.reshape(bsz * num_views, c_dim, h_p, w_p), (h_work, w_work)
            ).reshape(bsz, num_views, c_dim, h_work, w_work)
        else:
            h_work, w_work = h_p, w_p
            feat_work = feat

        tokens = (
            feat_work.permute(0, 1, 3, 4, 2)
            .reshape(bsz, num_views, h_work * w_work, c_dim)
            .contiguous()
        )

        # Optional ablation-only pose extraction (default: strictly pose-free)
        dirs, positions = None, None
        if extrinsics is not None and (
            self.compressor.cfg.alpha_rot > 0.0
            or self.compressor.cfg.lambda_pos > 0.0
            or self.compressor.cfg.selection_mode in ("overlap", "cam_kmeans")
        ):
            positions = extrinsics[..., :3, 3]
            raw_dirs = extrinsics[..., :3, 2]
            dirs = raw_dirs / raw_dirs.norm(dim=-1, keepdim=True).clamp_min(1e-6)

        if self.adaptive_sizing:
            fixed_n = None
            budget_cap = self.n_max
        else:
            if self.fixed_n is not None and self.fixed_n > 0:
                fixed_n = int(self.fixed_n)
            else:
                fixed_n = cluster_num if (cluster_num is not None and cluster_num > 0) else None
            budget_cap = self.n_max

        out = self.compressor(
            x=tokens,
            dirs=dirs,
            positions=positions,
            grid_shape=(h_work, w_work),
            fixed_n=fixed_n,
            budget_cap=budget_cap,
            elastic_train_sample=self.adaptive_sizing,
        )

        self.last_kl_loss = out.kl_loss
        self.last_n_used = out.n_used
        self.last_r_eff = out.r_eff.detach()

        z_work = (
            out.z.reshape(bsz, out.n_used, h_work, w_work, c_dim)
            .permute(0, 1, 4, 2, 3)
            .contiguous()
        )
        if use_res_pool:
            anc_idx_exp = out.anchor_idx[:, :, None, None, None]
            x_anc_work = feat_work.gather(
                1, anc_idx_exp.expand(-1, -1, c_dim, h_work, w_work)
            )
            x_anc_full = feat.gather(
                1, anc_idx_exp.expand(-1, -1, c_dim, h_p, w_p)
            )
            delta_up = F.interpolate(
                (z_work - x_anc_work).reshape(bsz * out.n_used, c_dim, h_work, w_work),
                size=(h_p, w_p),
                mode="bilinear",
                align_corners=False,
            ).reshape(bsz, out.n_used, c_dim, h_p, w_p)
            z_maps = x_anc_full + delta_up
        else:
            z_maps = z_work
        return ([z_maps] if is_list else z_maps), out.anchor_idx
