"""Strict-compatible loader for TACC-benchmark ZPressor bottleneck checkpoints
(`lagernvs_zpressor.pt` and `lvsm_zpressor.pt`, 1.69M params, 6.76 MB).

Architecture schema verified directly from the released checkpoints:
  - input_proj: Linear(768, 128, bias=False)
  - core.self_layers[0..5]: Pre-LN single-head self-attention + Pre-LN 4x GELU MLP (d=128)
  - core.cross_layers[0..5]: Pre-LN single-head cross-attention (d=128)
  - output_proj: Linear(128, 768, bias=False)
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class _CompatMlp(nn.Module):
    def __init__(self, dim: int = 128, hidden_dim: int = 512) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim, bias=True)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, dim, bias=True)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(self.act(self.fc1(self.norm(x))))


class _CompatSelfLayer(nn.Module):
    def __init__(self, dim: int = 128, heads: int = 1) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.to_qkv = nn.Linear(dim, dim * 3, bias=False)
        self.norm = nn.LayerNorm(dim)
        self.mlp = _CompatMlp(dim, dim * 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        q, k, v = self.to_qkv(self.norm(x)).chunk(3, dim=-1)
        q = q.reshape(b, n, self.heads, self.head_dim).transpose(1, 2)
        k = k.reshape(b, n, self.heads, self.head_dim).transpose(1, 2)
        v = v.reshape(b, n, self.heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).reshape(b, n, c)
        return self.mlp(x + out)


class _CompatCrossLayer(nn.Module):
    def __init__(self, dim: int = 128, num_heads: int = 1) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.projq = nn.Linear(dim, dim, bias=False)
        self.proj_kv = nn.Linear(dim, dim * 2, bias=False)
        self.proj = nn.Linear(dim, dim, bias=True)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, query: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        b, nq, c = query.shape
        nk = context.shape[1]
        q = self.projq(self.norm1(query)).reshape(b, nq, self.num_heads, self.head_dim).transpose(1, 2)
        k, v = self.proj_kv(self.norm2(context)).chunk(2, dim=-1)
        k = k.reshape(b, nk, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(b, nk, self.num_heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).reshape(b, nq, c)
        return query + self.proj(out)


class _CompatCore(nn.Module):
    def __init__(self, inner_dim: int = 128, num_layers: int = 6, num_heads: int = 1) -> None:
        super().__init__()
        self.self_layers = nn.ModuleList(
            [_CompatSelfLayer(inner_dim, heads=num_heads) for _ in range(num_layers)]
        )
        self.cross_layers = nn.ModuleList(
            [_CompatCrossLayer(inner_dim, num_heads=num_heads) for _ in range(num_layers)]
        )


class ZPressorBottleneckCompat(nn.Module):
    """Exact state_dict-compatible wrapper for `lagernvs_zpressor.pt` & `lvsm_zpressor.pt`."""

    def __init__(
        self,
        in_dim: int = 768,
        inner_dim: int = 128,
        num_layers: int = 6,
        num_heads: int = 1,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.inner_dim = inner_dim
        self.num_layers = num_layers
        self.output_gate = nn.Parameter(torch.zeros(()))
        self.input_proj = nn.Linear(in_dim, inner_dim, bias=False)
        self.core = _CompatCore(inner_dim=inner_dim, num_layers=num_layers, num_heads=num_heads)
        self.output_proj = nn.Linear(inner_dim, in_dim, bias=False)

    @staticmethod
    @torch.no_grad()
    def _fps_and_voronoi(xyz: torch.Tensor, npoint: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact Euclidean FPS + 1-to-1 Voronoi clustering used in ZPressor."""
        bsz, num_views, _ = xyz.shape
        device = xyz.device
        npoint = min(int(npoint), num_views)
        centroids = torch.zeros(bsz, npoint, dtype=torch.long, device=device)
        distance = torch.full((bsz, num_views), 1e10, device=device, dtype=xyz.dtype)
        batch_idx = torch.arange(bsz, device=device)

        bary = xyz.mean(dim=1, keepdim=True)
        farthest = ((xyz - bary) ** 2).sum(dim=-1).argmax(dim=-1)
        selected = torch.zeros(bsz, num_views, dtype=torch.bool, device=device)

        for i in range(npoint):
            centroids[:, i] = farthest
            selected[batch_idx, farthest] = True
            c = xyz[batch_idx, farthest].unsqueeze(1)
            dist = ((xyz - c) ** 2).sum(dim=-1)
            dist = dist.masked_fill(selected, 0.0)
            distance = torch.minimum(distance, dist)
            farthest = distance.argmax(dim=-1)

        clusters = torch.zeros(bsz, num_views, dtype=torch.long, device=device)
        for b in range(bsz):
            pts = xyz[b]
            d = ((pts.unsqueeze(1) - pts[centroids[b]].unsqueeze(0)) ** 2).sum(dim=-1)
            clusters[b] = d.argmin(dim=-1)
        return centroids, clusters

    def forward(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        cluster_num: int = 10,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: Encoded source view tokens [B, V, P, C] (C = 768).
            positions: Camera centers [B, V, 3].
            cluster_num: Fixed anchor count N (e.g., 10 or 6).

        Returns:
            z: Compressed anchor tokens [B, N, P, C].
            centroids: Anchor view indices [B, N].
        """
        bsz, _, num_tokens, _ = x.shape
        centroids, clusters = self._fps_and_voronoi(positions.float(), cluster_num)
        h_all = self.input_proj(x)  # [B, V, P, 128]
        n_anchors = centroids.shape[1]

        outputs = []
        for b in range(bsz):
            anc_list = []
            for j in range(n_anchors):
                c_idx = int(centroids[b, j].item())
                cur = h_all[b, c_idx].unsqueeze(0)  # [1, P, 128]
                mask = clusters[b] == j
                mask[c_idx] = False
                ctx = h_all[b][mask].reshape(1, -1, self.inner_dim)
                for l_idx in range(self.num_layers):
                    if ctx.shape[1] > 0:
                        cur = self.core.cross_layers[l_idx](cur, ctx)
                    cur = self.core.self_layers[l_idx](cur)
                anc_list.append(cur)
            outputs.append(torch.cat(anc_list, dim=0))  # [N, P, 128]

        z_inner = torch.stack(outputs, dim=0)  # [B, N, P, 128]
        # Gather anchor original tokens [B, N, P, C] and apply gated residual update
        gather_idx = centroids[:, :, None, None].expand(-1, -1, num_tokens, self.in_dim)
        x_anc = x.gather(1, gather_idx)
        return x_anc + self.output_gate * self.output_proj(z_inner), centroids


def load_zpressor_bottleneck_ckpt(
    ckpt_path: str,
    in_dim: int = 768,
    inner_dim: int = 128,
    num_layers: int = 6,
    num_heads: int = 1,
    device: Optional[str] = None,
    map_location: str = "cpu",
) -> ZPressorBottleneckCompat:
    """Load `lagernvs_zpressor.pt` or `lvsm_zpressor.pt` with strict=True verification."""
    model = ZPressorBottleneckCompat(
        in_dim=in_dim,
        inner_dim=inner_dim,
        num_layers=num_layers,
        num_heads=num_heads,
    )
    loc = device if device is not None else map_location
    state = torch.load(ckpt_path, map_location=loc, weights_only=False)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    elif isinstance(state, dict) and "model" in state:
        state = state["model"]
    model.load_state_dict(state, strict=True)
    if device is not None:
        model = model.to(device)
    return model
