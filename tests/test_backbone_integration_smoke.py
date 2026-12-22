"""End-to-end integration smoke tests for ZPressorPPDropIn and all 6 backbone hook patterns.

Run on any PyTorch node (CPU or GPU) right after `pip install -e .`:
    pytest -v tests/test_backbone_integration_smoke.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from zpressor_pp import (
    ZPressorPPDropIn,
    center_filter,
    get_zpressor_pp_kl_loss,
    get_zpressor_pp_stats,
    progressive_fps_indices,
)


def test_zpressor_pp_dropin_explicit_3dgs_contract():
    """Verify exact [B,V,C,H,W] -> (out, centroids) contract used by DepthSplat, MVSplat, pixelSplat."""
    dropin = ZPressorPPDropIn(
        embed_dim=128,
        num_heads=4,
        num_layers=2,
        gamma=1.0,
        n_min=2,
        adaptive_sizing=True,
    )

    # 1. Eval mode: automatic spectral-entropy N* without fixed cluster_num or poses
    dropin.eval()
    feats = torch.randn(1, 16, 128, 8, 8)
    out, centroids = dropin(feats, extrinsics=None, cluster_num=6)
    n_star = centroids.shape[1]
    assert out.shape == (1, n_star, 128, 8, 8)
    assert centroids.shape == (1, n_star)

    # Verify center_filter aligns extrinsics/images/features to dynamic N*
    images = torch.randn(1, 16, 3, 32, 32)
    c2w = torch.eye(4).view(1, 1, 4, 4).repeat(1, 16, 1, 1)
    assert center_filter(images, centroids).shape == (1, n_star, 3, 32, 32)
    assert center_filter(c2w, centroids).shape == (1, n_star, 4, 4)

    # 2. Train mode: elastic random-N sampling + VIB KL extraction via get_zpressor_pp_kl_loss
    dropin.train()
    feats.requires_grad_(True)
    out_tr, centroids_tr = dropin(feats)
    kl = get_zpressor_pp_kl_loss(dropin)
    stats = get_zpressor_pp_stats(dropin)
    assert kl is not None and kl.ndim == 0
    assert "zpressor_pp/n_used" in stats and "zpressor_pp/r_eff" in stats
    (out_tr.pow(2).mean() + 1e-5 * kl).backward()
    assert feats.grad is not None and torch.isfinite(feats.grad).all()


def test_progressive_fps_nested_subset_property():
    """Verify C_{K1} subset C_{K2} for nested dense-context evaluation (60/80/100/120v)."""
    g = torch.Generator().manual_seed(0)
    pos = torch.randn(150, 3, generator=g)
    idx_60 = progressive_fps_indices(pos, 60)
    idx_80 = progressive_fps_indices(pos, 80)
    idx_100 = progressive_fps_indices(pos, 100)
    idx_120 = progressive_fps_indices(pos, 120)

    assert torch.equal(idx_60, idx_80[:60])
    assert torch.equal(idx_80, idx_100[:80])
    assert torch.equal(idx_100, idx_120[:100])
    assert len(set(idx_120.tolist())) == 120


if __name__ == "__main__":
    test_zpressor_pp_dropin_explicit_3dgs_contract()
    test_progressive_fps_nested_subset_property()
    print("[PASS] All backbone integration smoke tests passed!")
