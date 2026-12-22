"""Unified variational IB + optional quality-gated distillation loss (Eq. 10)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class QualityGatedDistillationLoss(nn.Module):
    """Quality-gated RGB teacher distillation loss for frozen latent NVS backbones.

    Only distills from the uncompressed teacher rendering on pixels/samples where
    the teacher outperforms or matches a quality threshold relative to ground truth,
    preventing distillation from degraded dense-context full-attention teachers.
    """

    def __init__(self, margin_db: float = 0.0, use_l1: bool = True) -> None:
        super().__init__()
        self.margin_db = margin_db
        self.use_l1 = use_l1

    def forward(
        self,
        pred_rgb: torch.Tensor,
        teacher_rgb: torch.Tensor,
        gt_rgb: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            pred_rgb: Rendered RGB from ZPressor++ compressed latents [B, ..., C].
            teacher_rgb: Rendered RGB from uncompressed / anchor teacher [B, ..., C].
            gt_rgb: Ground-truth RGB [B, ..., C].
        """
        reduce_dims = tuple(range(1, pred_rgb.ndim))
        teacher_mse = (teacher_rgb.detach() - gt_rgb).pow(2).mean(dim=reduce_dims)
        pred_mse = (pred_rgb.detach() - gt_rgb).pow(2).mean(dim=reduce_dims)

        # Gate = 1 when teacher error is lower than (or within margin of) student error
        factor = 10.0 ** (self.margin_db / 10.0)
        gate = (teacher_mse <= pred_mse * factor).to(dtype=pred_rgb.dtype)

        if self.use_l1:
            per_sample = F.l1_loss(pred_rgb, teacher_rgb.detach(), reduction="none").mean(
                dim=reduce_dims
            )
        else:
            per_sample = F.mse_loss(pred_rgb, teacher_rgb.detach(), reduction="none").mean(
                dim=reduce_dims
            )

        denom = gate.sum().clamp_min(1.0)
        return (per_sample * gate).sum() / denom


@dataclass
class ZPressorPPLossConfig:
    beta_kl: float = 1e-5
    lambda_distill: float = 0.0  # 0.0 for end-to-end explicit 3DGS; >0 for frozen latent NVS
    distill_margin_db: float = 0.0


class ZPressorPPUnifiedLoss(nn.Module):
    """Eq. (10): L = L_render + beta * L_KL + lambda_dist * L_distill."""

    def __init__(self, cfg: Optional[ZPressorPPLossConfig] = None, **kwargs) -> None:
        super().__init__()
        if cfg is None:
            cfg = ZPressorPPLossConfig(**kwargs)
        self.cfg = cfg
        self.distill_fn = QualityGatedDistillationLoss(margin_db=cfg.distill_margin_db)

    def forward(
        self,
        render_loss: torch.Tensor,
        kl_loss: torch.Tensor,
        pred_rgb: Optional[torch.Tensor] = None,
        teacher_rgb: Optional[torch.Tensor] = None,
        gt_rgb: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        total = render_loss + self.cfg.beta_kl * kl_loss
        logs = {
            "loss_render": render_loss.detach(),
            "loss_kl": kl_loss.detach(),
        }

        if (
            self.cfg.lambda_distill > 0.0
            and pred_rgb is not None
            and teacher_rgb is not None
            and gt_rgb is not None
        ):
            distill_loss = self.distill_fn(pred_rgb, teacher_rgb, gt_rgb)
            total = total + self.cfg.lambda_distill * distill_loss
            logs["loss_distill"] = distill_loss.detach()

        logs["loss_total"] = total.detach()
        return total, logs
