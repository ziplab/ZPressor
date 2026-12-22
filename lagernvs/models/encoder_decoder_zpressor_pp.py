"""LagerNVS + Unified 100% Pose-Free ZPressor++ / ZPressor++ (Query-Guided) Wrapper.

Plugs the unified ZPressorPPCompressor directly between the frozen VGGT Reconstructor
and the frozen Renderer (Sec. III-E). Supports:
  - mode="global": 100% pose-free one-shot scene compression shared across all targets
  - mode="query_guided" (ZPressor++ (Query-Guided)): zero-overhead target-relevance anchor weighting
    using the exact same trained ZPressor++ weights
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import einops
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.encoder_decoder import EncDec_VitB8, EncoderDecoder
from zpressor_pp import ZPressorPPCompressor, ZPressorPPConfig, compute_target_relevance


def _center_ray_dir_from_plucker(rays: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Extract per-view unit center-ray direction [B, V, 3] and moment [B, V, 3]
    from LagerNVS Plucker ray maps [B, V, 6, H, W] (first 3: dir or moment).
    """
    # rays: [B, V, 6, H, W] -> sample center pixel
    h, w = rays.shape[-2], rays.shape[-1]
    center = rays[:, :, :, h // 2, w // 2].float()  # [B, V, 6]
    # LagerNVS stores [ray_o x ray_d, ray_d] or [ray_d, ray_o x ray_d]; unit norm picks direction
    part0 = center[..., :3]
    part1 = center[..., 3:6]
    n0 = part0.norm(dim=-1).mean()
    n1 = part1.norm(dim=-1).mean()
    if abs(float(n1.item()) - 1.0) <= abs(float(n0.item()) - 1.0):
        ray_dir = F.normalize(part1, p=2, dim=-1, eps=1e-6)
        ray_mom = part0
    else:
        ray_dir = F.normalize(part0, p=2, dim=-1, eps=1e-6)
        ray_mom = part1
    return ray_dir, ray_mom


class LagerNVSZPressorPP(nn.Module):
    """Frozen pretrained LagerNVS backbone + trainable unified ZPressorPPCompressor."""

    def __init__(
        self,
        backbone: EncoderDecoder,
        hidden_size: int = 768,
        inner_dim: Optional[int] = None,
        num_zpressor_pp_blocks: int = 8,
        num_zpressor_pp_heads: int = 12,
        train_budget_choices: Tuple[int, ...] = (4, 6, 8, 10, 12),
        freeze_backbone: bool = True,
        zpressor_pp_gamma: float = 1.0,
        zpressor_pp_n_min: int = 2,
        zpressor_pp_mode: str = "global",  # "global" | "query_guided"
        zpressor_pp_budget_cap: Optional[int] = 10,
        zpressor_pp_fixed_n: Optional[int] = None,
        lambda_d: float = 0.5,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.freeze_backbone = freeze_backbone
        self.zpressor_pp_mode = zpressor_pp_mode
        self.zpressor_pp_budget_cap = zpressor_pp_budget_cap
        self.zpressor_pp_fixed_n = zpressor_pp_fixed_n
        self.lambda_d = lambda_d

        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad_(False)
            self.backbone.eval()

        cfg = ZPressorPPConfig(
            dim=hidden_size,
            inner_dim=inner_dim,
            num_blocks=num_zpressor_pp_blocks,
            num_heads=num_zpressor_pp_heads,
            gamma=zpressor_pp_gamma,
            n_min=zpressor_pp_n_min,
            train_budget_choices=train_budget_choices,
            use_adaln=True,
            use_zero_init_gate=True,
            use_vib=True,
        )
        self.zpressor_pp = ZPressorPPCompressor(cfg)
        self.last_kl_loss: Optional[torch.Tensor] = None
        self.last_n_used: Optional[int] = None
        self.last_r_eff: Optional[torch.Tensor] = None

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_backbone:
            self.backbone.eval()
        return self

    def encode_source(self, input_images: torch.Tensor, cam_token: torch.Tensor) -> torch.Tensor:
        if self.freeze_backbone:
            with torch.no_grad():
                return self.backbone.reconstructor(input_images, cam_token).detach()
        return self.backbone.reconstructor(input_images, cam_token)

    def forward(
        self,
        images: torch.Tensor,
        rays: torch.Tensor,
        cam_token: torch.Tensor,
        num_cond_views: int,
        mode: Optional[str] = None,
        budget_cap: Optional[int] = None,
        fixed_n: Optional[int] = None,
        return_teacher: bool = False,
        timeit: bool = False,
    ):
        """Forward pass matching LagerNVS EncoderDecoder signature.

        Args:
            images: [B, V_total, 3, H, W]
            rays: [B, V_total, 6, H, W]
            cam_token: [B, V_total, 11]
            num_cond_views: Number of source views V
            mode: Override ("global" | "query_guided")
            budget_cap: Override matched decoder budget A (e.g., 10 or 6)
            fixed_n: Override explicit anchor count
            return_teacher: If True, also renders frozen uncompressed teacher RGB
                for quality-gated distillation (Eq. 10).
        """
        run_mode = mode or self.zpressor_pp_mode
        cap = self.zpressor_pp_budget_cap if budget_cap is None else budget_cap
        fn = self.zpressor_pp_fixed_n if fixed_n is None else fixed_n

        input_images = images[:, :num_cond_views, ...]
        src_cam_token = cam_token[:, :num_cond_views]
        src_rays = rays[:, :num_cond_views]
        target_rays = rays[:, num_cond_views:]
        bsz, v_target = target_rays.shape[0], target_rays.shape[1]

        rec_tokens = self.encode_source(input_images, src_cam_token)  # [B, V, P, C]
        num_tokens = rec_tokens.shape[2]
        side = int(math.isqrt(num_tokens))
        grid_shape = (side, side) if side * side == num_tokens else None

        if run_mode == "global":
            # 100% Pose-Free one-shot scene compression shared across all target views
            z_out = self.zpressor_pp(
                x=rec_tokens,
                grid_shape=grid_shape,
                fixed_n=fn,
                budget_cap=cap,
            )
            self.last_kl_loss = z_out.kl_loss
            self.last_n_used = z_out.n_used
            self.last_r_eff = z_out.r_eff.detach()

            comp_tokens = einops.rearrange(z_out.z, "b n p c -> b (n p) c")
            comp_tokens = einops.repeat(
                comp_tokens, "b np d -> (b v_target) np d", v_target=v_target
            )
            rendered = self.backbone.renderer(comp_tokens, target_rays, timeit=timeit)
        elif run_mode == "query_guided":
            # ZPressor++ (Query-Guided): identical weights, zero-overhead target-relevance weighted selection
            src_dirs, src_mom = _center_ray_dir_from_plucker(src_rays)
            tgt_dirs, tgt_mom = _center_ray_dir_from_plucker(target_rays)

            rendered_views = []
            kl_acc = rec_tokens.new_zeros((), dtype=torch.float32)
            for t_idx in range(v_target):
                rel = compute_target_relevance(
                    src_dirs=src_dirs,
                    tgt_dir=tgt_dirs[:, t_idx],
                    src_geo=src_mom,
                    tgt_geo=tgt_mom[:, t_idx],
                    lambda_d=self.lambda_d,
                )
                z_out = self.zpressor_pp(
                    x=rec_tokens,
                    target_rel=rel,
                    grid_shape=grid_shape,
                    fixed_n=fn,
                    budget_cap=cap,
                )
                kl_acc = kl_acc + z_out.kl_loss
                self.last_n_used = z_out.n_used
                self.last_r_eff = z_out.r_eff.detach()

                comp_t = einops.rearrange(z_out.z, "b n p c -> b (n p) c")
                out_t = self.backbone.renderer(
                    comp_t, target_rays[:, t_idx : t_idx + 1], timeit=False
                )
                rendered_views.append(out_t)
            self.last_kl_loss = kl_acc / max(1, v_target)
            rendered = torch.cat(rendered_views, dim=1)
        else:
            raise ValueError(f"Unknown zpressor_pp mode: {run_mode}")

        if timeit and isinstance(rendered, tuple):
            rendered_images, time_t = rendered
            cond_and_rendered = torch.cat([input_images, rendered_images], dim=1)
            return cond_and_rendered, time_t

        cond_and_rendered = torch.cat([input_images, rendered], dim=1)

        if return_teacher:
            with torch.no_grad():
                full_tokens = einops.rearrange(rec_tokens, "b v p c -> b (v p) c")
                full_tokens = einops.repeat(
                    full_tokens, "b np d -> (b v_target) np d", v_target=v_target
                )
                teacher_rgb = self.backbone.renderer(full_tokens, target_rays, timeit=False)
            return cond_and_rendered, teacher_rgb

        return cond_and_rendered


def build_lagernvs_zpressor_pp(
    pretrained_ckpt: Optional[str] = None,
    attention_to_features_type: str = "bidirectional_cross_attention",
    **zpressor_pp_kwargs,
) -> LagerNVSZPressorPP:
    """Instantiate EncDec_VitB8, load official pretrained checkpoint, and wrap with ZPressor++."""
    backbone = EncDec_VitB8(
        freeze_vggt=True,
        pretrained_vggt=pretrained_ckpt is None,
        attention_to_features_type=attention_to_features_type,
    )
    if pretrained_ckpt is not None:
        state = torch.load(pretrained_ckpt, map_location="cpu")
        sd = state.get("model", state.get("state_dict", state))
        missing, unexpected = backbone.load_state_dict(sd, strict=False)
        print(f"[LagerNVSZPressorPP] Loaded backbone {pretrained_ckpt} (missing={len(missing)}, unexpected={len(unexpected)})")
    return LagerNVSZPressorPP(backbone=backbone, hidden_size=768, **zpressor_pp_kwargs)
