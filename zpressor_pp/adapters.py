"""Architecture-agnostic drop-in adapters wiring the SINGLE ZPressorPPCompressor class
into all six evaluated feed-forward NVS backbones (Sec. III-E):

  1. Explicit3DGSAdapter -> DepthSplat, MVSplat, pixelSplat
  2. LagerNVSAdapter     -> LagerNVS (Global & ZPressor++ (Query-Guided))
  3. LVSMAdapter         -> LVSM Decoder-Only (Global & ZPressor++ (Query-Guided))
  4. CLiFTAdapter        -> CLiFT (drop-in replacement for native compression)
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn

from .compressor import ZPressorPPCompressor, ZPressorPPOutput
from .kernel import compute_target_relevance


def _extract_dirs_and_pos_from_c2w(
    c2w: torch.Tensor,
    forward_axis: int = 2,
    forward_sign: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Extract camera centers [B, V, 3] and unit viewing directions [B, V, 3] from c2w."""
    pos = c2w[..., :3, 3]
    dirs = forward_sign * c2w[..., :3, forward_axis]
    dirs = dirs / dirs.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    return pos, dirs


class Explicit3DGSAdapter(nn.Module):
    """Drop-in wrapper for DepthSplat, MVSplat, and pixelSplat.

    Plugs directly after monocular/multi-view feature extraction and prior to
    cost-volume / epipolar Gaussian prediction. Handles standard [B, V, C, H, W]
    feature maps and returns compressed anchor feature maps + selected anchor
    extrinsics/intrinsics so downstream 3DGS decoders run unmodified.
    """

    def __init__(
        self,
        compressor: ZPressorPPCompressor,
        forward_axis: int = 2,
        forward_sign: float = 1.0,
    ) -> None:
        super().__init__()
        self.compressor = compressor
        self.forward_axis = forward_axis
        self.forward_sign = forward_sign

    def forward(
        self,
        feat_maps: torch.Tensor,
        extrinsics: Optional[torch.Tensor] = None,
        intrinsics: Optional[torch.Tensor] = None,
        fixed_n: Optional[int] = None,
        budget_cap: Optional[int] = None,
        gamma_override: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Args:
            feat_maps: [B, V, C, H, W] backbone feature maps.
            extrinsics: Optional [B, V, 4, 4] camera-to-world matrices (omit for pose-free).
            intrinsics: Optional [B, V, 3, 3] camera intrinsics.
        """
        bsz, num_views, c_dim, h_p, w_p = feat_maps.shape
        tokens = (
            feat_maps.permute(0, 1, 3, 4, 2)
            .reshape(bsz, num_views, h_p * w_p, c_dim)
            .contiguous()
        )

        # Core ZPressor++ compression is 100% pose-free: extrinsics are only gathered
        # for downstream posed 3DGS decoders (not required by compression itself).
        out: ZPressorPPOutput = self.compressor(
            x=tokens,
            grid_shape=(h_p, w_p),
            fixed_n=fixed_n,
            budget_cap=budget_cap,
            gamma_override=gamma_override,
        )

        n_used = out.n_used
        z_maps = (
            out.z.reshape(bsz, n_used, h_p, w_p, c_dim)
            .permute(0, 1, 4, 2, 3)
            .contiguous()
        )

        result: Dict[str, Any] = {
            "feat_maps": z_maps,
            "anchor_idx": out.anchor_idx,
            "kl_loss": out.kl_loss,
            "n_used": n_used,
            "n_star_per_scene": out.n_star_per_scene,
            "r_eff": out.r_eff,
        }
        if extrinsics is not None:
            idx_ext = out.anchor_idx[:, :, None, None].expand(-1, -1, 4, 4)
            result["extrinsics"] = extrinsics.gather(1, idx_ext)
        if intrinsics is not None:
            idx_int = out.anchor_idx[:, :, None, None].expand(-1, -1, 3, 3)
            result["intrinsics"] = intrinsics.gather(1, idx_int)
        return result


class _FrozenLatentNVSAdapterBase(nn.Module):
    """Shared base for frozen latent NVS backbones.

    Supports both:
      - Global mode (compress once per scene -> share across all target views;
        0 s tree build, ~N*/V cache footprint)
      - ZPressor++ (Query-Guided) query-guided mode (same weights, target-relevance weighted
        selection at render time; 0 s tree build, 1x raw source cache)
    """

    def __init__(
        self,
        compressor: ZPressorPPCompressor,
        grid_shape: Optional[Tuple[int, int]] = None,
        lambda_d: float = 0.5,
    ) -> None:
        super().__init__()
        self.compressor = compressor
        self.grid_shape = grid_shape
        self.lambda_d = lambda_d

    def compress_global(
        self,
        source_tokens: torch.Tensor,
        source_dirs: Optional[torch.Tensor] = None,
        source_pos: Optional[torch.Tensor] = None,
        budget_cap: Optional[int] = None,
        fixed_n: Optional[int] = None,
        gamma_override: Optional[float] = None,
    ) -> ZPressorPPOutput:
        """Scene-wide single-pass compression shared across all target queries."""
        return self.compressor(
            x=source_tokens,
            dirs=source_dirs,
            positions=source_pos,
            target_rel=None,
            grid_shape=self.grid_shape,
            fixed_n=fixed_n,
            budget_cap=budget_cap,
            gamma_override=gamma_override,
        )

    def compress_for_target(
        self,
        source_tokens: torch.Tensor,
        source_dirs: torch.Tensor,
        target_dir: torch.Tensor,
        source_geo: Optional[torch.Tensor] = None,
        target_geo: Optional[torch.Tensor] = None,
        source_pos: Optional[torch.Tensor] = None,
        budget_cap: Optional[int] = None,
        fixed_n: Optional[int] = None,
        gamma_override: Optional[float] = None,
    ) -> ZPressorPPOutput:
        """Zero-overhead query-guided compression (ZPressor++ (Query-Guided)) using identical weights."""
        target_rel = compute_target_relevance(
            src_dirs=source_dirs,
            tgt_dir=target_dir,
            src_geo=source_geo,
            tgt_geo=target_geo,
            lambda_d=self.lambda_d,
        )
        return self.compressor(
            x=source_tokens,
            dirs=source_dirs,
            positions=source_pos,
            target_rel=target_rel,
            grid_shape=self.grid_shape,
            fixed_n=fixed_n,
            budget_cap=budget_cap,
            gamma_override=gamma_override,
        )

    @staticmethod
    def flatten_for_decoder(z: torch.Tensor) -> torch.Tensor:
        """Flatten [B, N*, P, C] -> [B, N* * P, C] for global-attention decoders."""
        bsz, n_star, num_tokens, dim = z.shape
        return z.reshape(bsz, n_star * num_tokens, dim)


class LagerNVSAdapter(_FrozenLatentNVSAdapterBase):
    """Plugs between LagerNVS Reconstructor and frozen Renderer."""


class LVSMAdapter(_FrozenLatentNVSAdapterBase):
    """Plugs after posed-image patch tokenization and before frozen LVSM Decoder-Only."""


class CLiFTAdapter(_FrozenLatentNVSAdapterBase):
    """Drop-in replacement for CLiFT's native compression-and-retrieval pathway."""
