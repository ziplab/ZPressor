"""Utility helpers for ZPressor++:
  - center_filter: drop-in compatible with zpressor.utils.center_filter
  - progressive_fps_indices: deterministic nested ProgressiveFPS view-selection
    protocol (C_{K1} subset C_{K2}) for dense-context evaluation up to 120 views
  - get_zpressor_pp_kl_loss / get_zpressor_pp_stats: pull VIB KL loss and adaptive N* stats
    from any backbone containing a ZPressorPPDropIn or ZPressorPPCompressor module
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Union

import torch
import torch.nn as nn


def center_filter(
    x: Union[torch.Tensor, List[torch.Tensor]],
    center_views: Optional[torch.Tensor],
    is_view_list: bool = False,
) -> Union[torch.Tensor, List[torch.Tensor]]:
    """Filter multi-view tensors along view dim=1 using anchor indices [B, N*]."""
    if center_views is None:
        return x
    if not is_view_list and isinstance(x, list):
        return [center_filter(x_i, center_views) for x_i in x]
    if is_view_list:
        assert isinstance(x, list)
        x = torch.stack(x, dim=1)

    batch_size = x.size(0)
    batch_idx = torch.arange(batch_size, device=x.device).view(-1, 1)
    output_x = x[batch_idx, center_views]
    if is_view_list:
        output_x = list(output_x.unbind(1))
    return output_x


@torch.no_grad()
def progressive_fps_indices(
    positions: torch.Tensor,
    num_select: int,
    start_idx: int = 0,
) -> torch.Tensor:
    """Deterministic nested ProgressiveFPS ordering over candidate camera centers.

    Because the prefix of length K1 is strictly contained in the prefix of
    length K2 (K1 < K2), this guarantees nested dense-context subsets
    C_{K1} subset C_{K2} matching the unified 60/80/100/120-view protocol.

    Args:
        positions: Candidate camera centers [M, 3].
        num_select: Number of views to select (<= M).
        start_idx: Deterministic initial index (default: 0).

    Returns:
        indices: Selected indices [num_select] (int64).
    """
    m = positions.shape[0]
    k = min(int(num_select), m)
    device = positions.device
    selected = torch.empty(k, dtype=torch.long, device=device)
    visited = torch.zeros(m, dtype=torch.bool, device=device)

    cur = int(start_idx) % m
    selected[0] = cur
    visited[cur] = True
    min_dist = torch.norm(positions - positions[cur : cur + 1], dim=-1)

    for i in range(1, k):
        masked = min_dist.masked_fill(visited, -1.0)
        nxt = int(masked.argmax().item())
        selected[i] = nxt
        visited[nxt] = True
        d_new = torch.norm(positions - positions[nxt : nxt + 1], dim=-1)
        min_dist = torch.minimum(min_dist, d_new)

    return selected


def get_zpressor_pp_kl_loss(model: nn.Module) -> Optional[torch.Tensor]:
    """Collect and sum the latest VIB KL loss recorded by any ZPressorPPDropIn submodule."""
    total_kl: Optional[torch.Tensor] = None
    for module in model.modules():
        kl = getattr(module, "last_kl_loss", None)
        if kl is not None:
            total_kl = kl if total_kl is None else (total_kl + kl)
    return total_kl


def get_zpressor_pp_stats(model: nn.Module) -> Dict[str, Any]:
    """Return latest adaptive N* and effective rank r_eff diagnostics from ZPressorPPDropIn."""
    stats: Dict[str, Any] = {}
    for module in model.modules():
        if hasattr(module, "last_n_used") and module.last_n_used is not None:
            stats["zpressor_pp/n_used"] = float(module.last_n_used)
        if hasattr(module, "last_r_eff") and module.last_r_eff is not None:
            stats["zpressor_pp/r_eff"] = float(module.last_r_eff.float().mean().item())
    return stats
