"""CLiFT (DL3DV) + Unified 100% Pose-Free ZPressor++ / ZPressor++ (Query-Guided) Drop-In Replacement.

Replaces CLiFT's native FAISS K-means + NeuralCondenser compression pathway with
the unified ZPressorPPCompressor while keeping CLiFT's pretrained encoder and renderer
strictly frozen (Sec. III-E & Table III).
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn.functional as F
from einops import rearrange

from src.model.squeezer_decoder_dl3dv import SqueezerDecoder
from zpressor_pp import ZPressorPPCompressor, ZPressorPPConfig, compute_target_relevance


def _center_ray_from_plucker(plucker: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Extract center pixel ray direction and moment from CLiFT channel-last Plucker [B, V, H, W, 6]."""
    h, w = plucker.shape[2], plucker.shape[3]
    c = plucker[:, :, h // 2, w // 2, :].float()  # [B, V, 6]
    p0, p1 = c[..., :3], c[..., 3:6]
    if abs(float(p1.norm(dim=-1).mean().item()) - 1.0) <= abs(float(p0.norm(dim=-1).mean().item()) - 1.0):
        return F.normalize(p1, p=2, dim=-1, eps=1e-6), p0
    return F.normalize(p0, p=2, dim=-1, eps=1e-6), p1


class SqueezerDecoderZPressorPP(SqueezerDecoder):
    """Frozen CLiFT encoder+renderer with unified ZPressor++ replacing K-means+squeezer."""

    def __init__(
        self,
        cfg,
        inner_dim: Optional[int] = None,
        num_zpressor_pp_blocks: int = 8,
        num_zpressor_pp_heads: int = 12,
        train_budgets: Tuple[int, ...] = (2, 4, 6, 8),
        freeze_backbone: bool = True,
        zpressor_pp_mode: str = "global",
        zpressor_pp_budget_cap: Optional[int] = 6,
        zpressor_pp_gamma: float = 1.0,
        lambda_d: float = 0.5,
    ):
        super().__init__(cfg)
        self.freeze_backbone = freeze_backbone
        self.zpressor_pp_mode = zpressor_pp_mode
        self.zpressor_pp_budget_cap = zpressor_pp_budget_cap
        self.lambda_d = lambda_d

        if freeze_backbone:
            for p in self.parameters():
                p.requires_grad_(False)

        comp_cfg = ZPressorPPConfig(
            dim=self.hidden_dim,
            inner_dim=inner_dim,
            num_blocks=num_zpressor_pp_blocks,
            num_heads=num_zpressor_pp_heads,
            gamma=zpressor_pp_gamma,
            n_min=2,
            train_budget_choices=train_budgets,
            use_adaln=True,
            use_zero_init_gate=True,
            use_vib=True,
        )
        self.zpressor_pp = ZPressorPPCompressor(comp_cfg)
        self.last_kl_loss: Optional[torch.Tensor] = None
        self.last_n_used: Optional[int] = None

    def train(self, mode: bool = True):
        if self.freeze_backbone:
            super().train(False)
            self.training = mode
            self.zpressor_pp.train(mode)
        else:
            super().train(mode)
        return self

    def forward_zpressor_pp(
        self,
        input_image: torch.Tensor,
        input_view_plucker_coords: torch.Tensor,
        target_view_plucker_coords: torch.Tensor,
        num_context_views: Optional[torch.Tensor] = None,
        mode: Optional[str] = None,
        budget_cap: Optional[int] = None,
        fixed_n: Optional[int] = None,
    ):
        """End-to-end CLiFT encoding -> unified ZPressor++ compression -> frozen CLiFT rendering."""
        run_mode = mode or self.zpressor_pp_mode
        cap = self.zpressor_pp_budget_cap if budget_cap is None else budget_cap

        # CLiFT uses channel-last tensors: input_image [B, V, H, W, 3], plucker [B, V, H, W, 6]
        bs, v_input, h_img, w_img, _ = input_image.shape
        if self.freeze_backbone:
            with torch.no_grad():
                features = self.encode_scene(
                    input_image, input_view_plucker_coords, num_context_views
                ).detach()
        else:
            features = self.encode_scene(
                input_image, input_view_plucker_coords, num_context_views
            )

        # features: [B, V * P, C] -> [B, V, P, C]
        n_tokens_per_view = features.shape[1] // v_input
        # Recover exact (H_p, W_p) spatial grid for 256x448 or 256x256
        patch_size = getattr(self, "patch_size", 16)
        grid_shape = (
            (h_img // patch_size, w_img // patch_size)
            if (h_img // patch_size) * (w_img // patch_size) == n_tokens_per_view
            else None
        )
        src_tokens = features.reshape(bs, v_input, n_tokens_per_view, self.hidden_dim)
        # If DL3DV batch has right-padded context views, trim to shared min valid views
        if num_context_views is not None:
            min_v = int(num_context_views.min().item())
            if 0 < min_v < v_input:
                src_tokens = src_tokens[:, :min_v]
                input_view_plucker_coords = input_view_plucker_coords[:, :min_v]
        num_target_views = target_view_plucker_coords.shape[1]

        if run_mode == "global":
            z_out = self.zpressor_pp(
                x=src_tokens,
                grid_shape=grid_shape,
                fixed_n=fixed_n,
                budget_cap=cap,
            )
            self.last_kl_loss = z_out.kl_loss
            self.last_n_used = z_out.n_used
            comp_flat = rearrange(z_out.z, "b n p c -> b (n p) c")
            comp_rep = comp_flat.repeat_interleave(num_target_views, dim=0)
            pred = self.render(comp_rep, target_view_plucker_coords, bs, padding_mask=None)
        elif run_mode == "query_guided":
            src_dir, src_mom = _center_ray_from_plucker(input_view_plucker_coords)
            tgt_dir, tgt_mom = _center_ray_from_plucker(target_view_plucker_coords)
            preds = []
            kl_acc = src_tokens.new_zeros((), dtype=torch.float32)
            for t_idx in range(num_target_views):
                rel = compute_target_relevance(
                    src_dirs=src_dir,
                    tgt_dir=tgt_dir[:, t_idx],
                    src_geo=src_mom,
                    tgt_geo=tgt_mom[:, t_idx],
                    lambda_d=self.lambda_d,
                )
                z_out = self.zpressor_pp(
                    x=src_tokens,
                    target_rel=rel,
                    grid_shape=grid_shape,
                    fixed_n=fixed_n,
                    budget_cap=cap,
                )
                kl_acc = kl_acc + z_out.kl_loss
                self.last_n_used = z_out.n_used
                comp_t = rearrange(z_out.z, "b n p c -> b (n p) c")
                pred_t = self.render(
                    comp_t,
                    target_view_plucker_coords[:, t_idx : t_idx + 1],
                    bs,
                    padding_mask=None,
                )
                preds.append(pred_t)
            self.last_kl_loss = kl_acc / max(1, num_target_views)
            pred = torch.cat(preds, dim=1)
        else:
            raise ValueError(f"Unknown zpressor_pp mode: {run_mode}")

        return {
            "pred_sampled_views": pred,
            "kl_loss": self.last_kl_loss,
            "n_used": self.last_n_used,
        }
