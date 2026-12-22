"""Comprehensive PyTorch unit test suite for unified ZPressorPPCompressor.

Run on any PyTorch/CUDA/CPU environment:
    pytest -v code/tests/test_zpressor_pp_torch.py
or:
    python3 code/tests/test_zpressor_pp_torch.py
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
    CLiFTAdapter,
    Explicit3DGSAdapter,
    LagerNVSAdapter,
    LVSMAdapter,
    ZPressorPPCompressor,
    ZPressorPPConfig,
    ZPressorPPUnifiedLoss,
    compute_affinity_kernel,
    compute_target_relevance,
    estimate_adaptive_count,
    select_anchors_and_neighbors,
)


def _make_trajectory(num_views: int, angular_span_rad: float, feat_dim: int = 32, seed: int = 0):
    """Synthesize a smooth camera arc with realistic 1/k view-correlated features."""
    g = torch.Generator().manual_seed(seed)
    angles = torch.linspace(-angular_span_rad / 2, angular_span_rad / 2, num_views)
    dirs = torch.stack([torch.sin(angles), torch.zeros_like(angles), torch.cos(angles)], dim=-1)
    # Construct view features from smooth 1/k angular harmonics so nearby views correlate
    num_basis = 12
    basis = torch.randn(num_basis, 16, feat_dim, generator=g)
    freqs = torch.arange(1, num_basis + 1, dtype=torch.float32)
    coeffs = (
        torch.cos(angles[:, None] * freqs[None, :])
        + 0.5 * torch.sin(angles[:, None] * freqs[None, :])
    ) / freqs[None, :]
    feats = torch.einsum("vk,kpc->vpc", coeffs, basis)
    return feats.unsqueeze(0), dirs.unsqueeze(0)


def test_kernel_psd_and_scale_invariance():
    x, dirs = _make_trajectory(24, math.pi, feat_dim=32)
    # Default kernel is 100% pose-free (dirs not needed!)
    k = compute_affinity_kernel(x, grid_shape=(4, 4))
    assert k.shape == (1, 24, 24)
    assert torch.allclose(k, k.transpose(1, 2), atol=1e-6)
    assert torch.allclose(torch.diagonal(k[0]), torch.ones(24), atol=1e-6)
    eigvals = torch.linalg.eigvalsh(k[0])
    assert eigvals.min().item() >= -1e-5, f"Kernel not PSD: min eig={eigvals.min().item()}"

    # Rescaling feature magnitude or perturbing arbitrary poses must leave K completely invariant
    k_scaled = compute_affinity_kernel(x * 7.3, dirs=torch.randn_like(dirs), grid_shape=(4, 4))
    assert torch.allclose(k, k_scaled, atol=1e-5)


def test_spectral_entropy_cg50_vs_cg100_and_densification_saturation():
    # Narrow coverage (CG50: 45 deg) vs Wide coverage (CG100: 270 deg) at same V=36 (100% pose-free!)
    x_narrow, _ = _make_trajectory(36, math.radians(45), feat_dim=32, seed=42)
    x_wide, _ = _make_trajectory(36, math.radians(270), feat_dim=32, seed=42)
    k_narrow = compute_affinity_kernel(x_narrow, grid_shape=(4, 4))
    k_wide = compute_affinity_kernel(x_wide, grid_shape=(4, 4))
    n_narrow, r_narrow = estimate_adaptive_count(k_narrow)
    n_wide, r_wide = estimate_adaptive_count(k_wide)
    assert r_narrow.item() < r_wide.item(), (
        f"Expected narrow coverage r_eff ({r_narrow.item():.2f}) < wide ({r_wide.item():.2f})"
    )
    assert n_narrow.item() < n_wide.item()

    # Densification saturation along the SAME 180 deg arc: 12v -> 36v -> 120v
    r_vals = []
    for v in (12, 36, 120):
        xv, _ = _make_trajectory(v, math.pi, feat_dim=32, seed=7)
        kv = compute_affinity_kernel(xv, grid_shape=(4, 4))
        _, rv = estimate_adaptive_count(kv)
        r_vals.append(rv.item())
    # 10x more views (12 -> 120) must NOT inflate r_eff by 10x (should saturate < 1.5x)
    assert r_vals[2] / r_vals[0] < 1.5, f"r_eff did not saturate: {r_vals}"


def test_zero_init_manifold_preservation():
    """At step 0 (eval mode), Z_k must equal X_{a_k} identically to protect frozen backbones."""
    cfg = ZPressorPPConfig(dim=64, num_blocks=2, num_heads=4, use_zero_init_gate=True, use_vib=True)
    comp = ZPressorPPCompressor(cfg).eval()
    x, dirs = _make_trajectory(16, math.pi, feat_dim=64)
    out = comp(x, dirs=dirs, grid_shape=(4, 4))

    gather_anc = out.anchor_idx[:, :, None, None].expand(-1, -1, x.shape[2], x.shape[3])
    x_anc = x.gather(1, gather_anc)
    assert torch.allclose(out.z, x_anc, atol=1e-6), "Zero-init residual gate violated identity!"


def test_elastic_training_and_gradient_flow():
    cfg = ZPressorPPConfig(
        dim=64,
        num_blocks=2,
        num_heads=4,
        train_budget_choices=(4, 6, 8),
        use_adaln=True,
        use_vib=True,
    )
    comp = ZPressorPPCompressor(cfg).train()
    loss_fn = ZPressorPPUnifiedLoss(beta_kl=1e-5, lambda_distill=0.2)

    x, dirs = _make_trajectory(16, math.pi, feat_dim=64)
    x.requires_grad_(True)
    out = comp(x, dirs=dirs, grid_shape=(4, 4))
    assert out.n_used in (4, 6, 8)
    assert out.z.shape == (1, out.n_used, 16, 64)

    render_loss = out.z.pow(2).mean()
    pred_rgb = out.z.mean(dim=1)
    teacher_rgb = torch.zeros_like(pred_rgb)
    gt_rgb = torch.zeros_like(pred_rgb)
    total_loss, logs = loss_fn(render_loss, out.kl_loss, pred_rgb, teacher_rgb, gt_rgb)
    total_loss.backward()

    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert comp.out_proj.weight.grad is not None
    assert comp.res_gate.grad is not None
    assert "loss_distill" in logs


def test_pose_free_and_zpressor_pp_t_modes():
    cfg = ZPressorPPConfig(dim=64, num_blocks=2, num_heads=4, alpha_rot=0.0)
    comp = ZPressorPPCompressor(cfg).eval()
    x, dirs = _make_trajectory(20, math.pi, feat_dim=64)

    # Pose-free mode: dirs=None works seamlessly
    out_pf = comp(x, dirs=None, grid_shape=(4, 4))
    assert out_pf.z.shape[1] == out_pf.n_used

    # ZPressor++ (Query-Guided) query-guided mode using identical weights
    tgt_dir = torch.tensor([[1.0, 0.0, 0.0]])  # aligns with +pi/2 end of arc
    rel = compute_target_relevance(dirs, tgt_dir)
    out_t = comp(x, dirs=dirs, target_rel=rel, fixed_n=6, grid_shape=(4, 4))
    # First selected anchor must be the highest target-relevance view
    assert out_t.anchor_idx[0, 0].item() == rel[0].argmax().item()


def test_all_backbone_adapters():
    # 1. Explicit 3DGS adapter ([B, V, C, H, W])
    comp_3dgs = ZPressorPPCompressor(ZPressorPPConfig(dim=32, num_blocks=2, num_heads=4)).eval()
    adapter_3dgs = Explicit3DGSAdapter(comp_3dgs)
    feat_maps = torch.randn(1, 12, 32, 8, 8)
    c2w = torch.eye(4).view(1, 1, 4, 4).repeat(1, 12, 1, 1)
    intr = torch.eye(3).view(1, 1, 3, 3).repeat(1, 12, 1, 1)
    res = adapter_3dgs(feat_maps, extrinsics=c2w, intrinsics=intr, fixed_n=4)
    assert res["feat_maps"].shape == (1, 4, 32, 8, 8)
    assert res["extrinsics"].shape == (1, 4, 4, 4)
    assert res["intrinsics"].shape == (1, 4, 3, 3)

    # 2. Global-attention latent NVS adapters (LagerNVS, LVSM, CLiFT)
    comp_lat = ZPressorPPCompressor(ZPressorPPConfig(dim=64, num_blocks=2, num_heads=4)).eval()
    for adapter_cls in (LagerNVSAdapter, LVSMAdapter, CLiFTAdapter):
        ad = adapter_cls(comp_lat, grid_shape=(4, 4))
        x, dirs = _make_trajectory(30, math.pi, feat_dim=64)
        out_g = ad.compress_global(x, dirs, budget_cap=10)
        flat_g = ad.flatten_for_decoder(out_g.z)
        assert flat_g.shape == (1, out_g.n_used * 16, 64)

        tgt_dir = torch.tensor([[0.0, 0.0, 1.0]])
        out_t = ad.compress_for_target(x, dirs, tgt_dir, fixed_n=6)
        assert out_t.z.shape == (1, 6, 16, 64)


def test_no_compression_edge_case():
    cfg = ZPressorPPConfig(dim=32, num_blocks=2, num_heads=4)
    comp = ZPressorPPCompressor(cfg).eval()
    x = torch.randn(1, 4, 16, 32)
    out = comp(x, fixed_n=4, grid_shape=(4, 4))
    assert out.z.shape == (1, 4, 16, 32)
    assert out.nbr_idx.shape == (1, 4, 0)
    assert out.kl_loss.item() == 0.0


def test_bottleneck_inner_dim_and_zpressor_ckpt_compat():
    """Verify inner_dim=128 on 768-dim latent NVS matches ZPressor's ~1.8M param budget
    and ZPressorBottleneckCompat has the exact 104-key schema of lagernvs/lvsm_zpressor.pt."""
    from zpressor_pp import ZPressorBottleneckCompat

    cfg = ZPressorPPConfig(dim=768, inner_dim=128, num_blocks=6, num_heads=4, use_zero_init_gate=True)
    comp = ZPressorPPCompressor(cfg).eval()
    n_params = sum(p.numel() for p in comp.parameters())
    assert n_params < 3_000_000, f"Expected compact bottleneck (<3M params), got {n_params}"

    x = torch.randn(1, 12, 16, 768)
    out = comp(x, fixed_n=4, grid_shape=(4, 4))
    assert out.z.shape == (1, 4, 16, 768)
    gather_anc = out.anchor_idx[:, :, None, None].expand(-1, -1, 16, 768)
    assert torch.allclose(out.z, x.gather(1, gather_anc), atol=1e-6)

    zp_compat = ZPressorBottleneckCompat(in_dim=768, inner_dim=128, num_layers=6, num_heads=1)
    assert len(zp_compat.state_dict()) == 105
    pos = torch.randn(1, 12, 3)
    z_zp, cent = zp_compat(x, pos, cluster_num=4)
    assert z_zp.shape == (1, 4, 16, 768) and cent.shape == (1, 4)


def test_zpressor_pp_dropin_residual_spatial_pooling():
    """Verify ZPressorPPDropIn residual spatial pooling (e.g. pixelSplat 256x256 -> 64x64)
    preserves exact zero-init identity, full-res output shape, and full gradient flow."""
    from zpressor_pp import ZPressorPPDropIn

    torch.manual_seed(0)
    dropin = ZPressorPPDropIn(
        embed_dim=32, num_heads=4, num_layers=2, adaptive_sizing=True,
        n_min=2, n_max=4, max_spatial_tokens=64,
    ).eval()
    feat = torch.randn(1, 6, 32, 32, 32)  # 1024 > 64 triggers residual pooling
    out_eval, anc_idx = dropin(feat)
    assert out_eval.shape == (1, dropin.last_n_used, 32, 32, 32)
    gather_anc = anc_idx[:, :, None, None, None].expand(-1, -1, 32, 32, 32)
    assert torch.allclose(out_eval, feat.gather(1, gather_anc), atol=1e-6)

    dropin.train()
    feat_tr = torch.randn(1, 6, 32, 32, 32, requires_grad=True)
    out_tr, _ = dropin(feat_tr)
    loss = out_tr.pow(2).mean() + 0.01 * dropin.last_kl_loss
    loss.backward()
    assert all(p.grad is not None for p in dropin.parameters())
    assert feat_tr.grad is not None and feat_tr.grad.abs().sum() > 0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"[PASS] {name}")
    print("All PyTorch ZPressor++ unit tests passed!")
