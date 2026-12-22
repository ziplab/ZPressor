"""Pose-free, scale-invariant multi-scale spatial-pyramid visual similarity kernel,
spectral-entropy bottleneck sizing, deterministic anchor selection (global &
optional ZPressor++ (Query-Guided) query-guided), and overlapping Top-m soft support neighborhoods
(Eqs. 3-7).
"""

from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple

import torch
import torch.nn.functional as F


def _pool_level_descriptors(
    x_fp32: torch.Tensor,
    scale: int,
    grid_shape: Optional[Tuple[int, int]] = None,
) -> torch.Tensor:
    """Pool per-view tokens [B, V, P, C] onto an s x s grid and L2-normalize."""
    bsz, num_views, num_tokens, dim = x_fp32.shape

    if scale == 1:
        desc = x_fp32.mean(dim=2)  # [B, V, C]
        return F.normalize(desc, p=2, dim=-1, eps=1e-6)

    if grid_shape is not None:
        h_p, w_p = grid_shape
        feat = (
            x_fp32.reshape(bsz * num_views, h_p, w_p, dim)
            .permute(0, 3, 1, 2)
            .contiguous()
        )
        pooled = F.adaptive_avg_pool2d(feat, (scale, scale))
        desc = pooled.reshape(bsz, num_views, -1)
    else:
        feat = x_fp32.reshape(bsz * num_views, num_tokens, dim).transpose(1, 2)
        pooled = F.adaptive_avg_pool1d(feat, scale * scale)
        desc = pooled.reshape(bsz, num_views, -1)

    return F.normalize(desc, p=2, dim=-1, eps=1e-6)


@torch.no_grad()
def compute_affinity_kernel(
    x: torch.Tensor,
    pyramid_scales: Sequence[int] = (1, 2, 4),
    pyramid_weights: Optional[Sequence[float]] = None,
    grid_shape: Optional[Tuple[int, int]] = None,
    kernel_beta: float = 2.5,
    # Optional ablation-only pose prior (default strictly pose-free: alpha_rot=0.0)
    dirs: Optional[torch.Tensor] = None,
    alpha_rot: float = 0.0,
) -> torch.Tensor:
    """Compute the 100% pose-free, symmetric PSD multi-scale visual similarity kernel K.

    Implements Eq. (3) using a multi-scale Gaussian RBF kernel on unit-normalized
    spatial-pyramid descriptors:
        K_ij = sum_{s in {1, 2, 4}} w_s * exp(-beta * (1 - <u_hat_i^(s), u_hat_j^(s)>))
             = sum_{s in {1, 2, 4}} w_s * exp(-(beta / 2) * ||u_hat_i^(s) - u_hat_j^(s)||_2^2)

    (When kernel_beta <= 0, uses the linear cosine kernel 0.5 * (1 + cos) for ablations.)

    - s=1 (global): shift- and pan-invariant scene overlap.
    - s=2, 4 (spatial grid): viewpoint/parallax layout & opposite-facing separation.
    - Strictly symmetric PSD (by Bochner's theorem, convex combination of Gaussian
      RBF kernels on the unit sphere) with K_ii = 1 and K_ij in (0, 1].
    - Mitigates pretrained CNN/ViT feature-cone anisotropy so spectral entropy
      r_eff(K) separates narrow vs. wide real-scene coverage cleanly.
    - Strictly pose-free and scale-invariant by default (alpha_rot = 0.0).

    Args:
        x: Per-view spatial tokens [B, V, P, C].
        pyramid_scales: Spatial pooling grid sizes (default: (1, 2, 4)).
        pyramid_weights: Optional non-negative convex weights (default: uniform 1/|S|).
        grid_shape: Optional (H_p, W_p) layout with H_p * W_p == P.
        kernel_beta: RBF inverse-bandwidth sharpness beta > 0 (default: 2.5 for ViT/latent
            NVS; e.g. 12.0 for narrow-cone CNN features; <= 0 for linear cosine ablation).
        dirs: Optional unit camera directions [B, V, 3] (ablation only when alpha_rot > 0).
        alpha_rot: Directional kernel weight (default: 0.0 -> 100% pose-free).

    Returns:
        K: Symmetric PSD similarity matrix [B, V, V] in [0, 1] with K_ii = 1.
    """
    bsz, num_views, num_tokens, _ = x.shape
    x_fp32 = x.float()

    if grid_shape is not None:
        h_p, w_p = grid_shape
        if h_p * w_p != num_tokens:
            raise ValueError(
                f"grid_shape={grid_shape} incompatible with P={num_tokens}"
            )
    else:
        side = int(math.isqrt(num_tokens))
        grid_shape = (side, side) if side * side == num_tokens else None

    if pyramid_weights is None:
        weights = [1.0 / len(pyramid_scales)] * len(pyramid_scales)
    else:
        if len(pyramid_weights) != len(pyramid_scales):
            raise ValueError("pyramid_weights must match length of pyramid_scales")
        w_sum = float(sum(pyramid_weights))
        if w_sum <= 0.0:
            raise ValueError("pyramid_weights must sum to a positive value")
        weights = [float(w) / w_sum for w in pyramid_weights]

    k_mat = x_fp32.new_zeros((bsz, num_views, num_views))
    for scale, weight in zip(pyramid_scales, weights):
        u_hat = _pool_level_descriptors(x_fp32, scale=int(scale), grid_shape=grid_shape)
        cos_vis = torch.bmm(u_hat, u_hat.transpose(1, 2)).clamp(-1.0, 1.0)
        if kernel_beta > 0.0:
            k_level = torch.exp(-float(kernel_beta) * (1.0 - cos_vis))
        else:
            k_level = 0.5 * (1.0 + cos_vis)
        k_mat = k_mat + weight * k_level

    # Optional pose-prior ablation (disabled by default: alpha_rot=0.0)
    if dirs is not None and alpha_rot > 0.0:
        f_hat = F.normalize(dirs.float(), p=2, dim=-1, eps=1e-6)
        cos_dir = torch.bmm(f_hat, f_hat.transpose(1, 2)).clamp(-1.0, 1.0)
        k_mat = k_mat * torch.exp(-alpha_rot * (1.0 - cos_dir))

    # Enforce exact symmetry and unit diagonal for numerical stability
    k_mat = 0.5 * (k_mat + k_mat.transpose(1, 2))
    eye = torch.eye(num_views, device=k_mat.device, dtype=k_mat.dtype)
    k_mat = k_mat * (1.0 - eye) + eye
    return k_mat.clamp(0.0, 1.0)


@torch.no_grad()
def estimate_adaptive_count(
    k_mat: torch.Tensor,
    gamma: float = 1.0,
    n_min: int = 2,
    n_max: Optional[int] = None,
    eps: float = 1e-12,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Estimate scene-adaptive anchor count N* via exponential spectral entropy.

    Implements Eq. (4):
        r_eff(K) = exp(-sum_m lambda_tilde_m * log(lambda_tilde_m))
        N* = clip(round(gamma * r_eff(K)), n_min, n_max)
    """
    num_views = k_mat.shape[-1]
    upper = num_views if n_max is None else min(int(n_max), num_views)
    lower = min(int(n_min), upper)

    eigvals = torch.linalg.eigvalsh(k_mat.float()).clamp_min(eps)
    probs = eigvals / eigvals.sum(dim=-1, keepdim=True).clamp_min(eps)
    entropy = -(probs * torch.log(probs.clamp_min(eps))).sum(dim=-1)
    r_eff = torch.exp(entropy)

    n_star = torch.round(gamma * r_eff).to(torch.long).clamp(lower, upper)
    return n_star, r_eff


@torch.no_grad()
def compute_target_relevance(
    src_dirs: torch.Tensor,
    tgt_dir: torch.Tensor,
    src_geo: Optional[torch.Tensor] = None,
    tgt_geo: Optional[torch.Tensor] = None,
    lambda_d: float = 0.5,
) -> torch.Tensor:
    """Compute source-to-target geometric relevance r_j^t for optional ZPressor++ (Query-Guided) (Eq. 6)."""
    s_dir = F.normalize(src_dirs.float(), p=2, dim=-1, eps=1e-6)
    if tgt_dir.ndim == 2:
        t_dir = F.normalize(tgt_dir.float(), p=2, dim=-1, eps=1e-6).unsqueeze(1)
    else:
        t_dir = F.normalize(tgt_dir.float(), p=2, dim=-1, eps=1e-6)

    rel = (s_dir * t_dir).sum(dim=-1)

    if src_geo is not None and tgt_geo is not None and lambda_d > 0.0:
        s_geo = src_geo.float()
        t_geo = tgt_geo.float().unsqueeze(1) if tgt_geo.ndim == 2 else tgt_geo.float()
        dists = torch.norm(s_geo - t_geo, dim=-1)
        scale = dists.median(dim=-1, keepdim=True).values.clamp_min(1e-6)
        rel = rel - lambda_d * (dists / scale)

    return rel


@torch.no_grad()
def _compute_camera_overlap_kernel(
    dirs: Optional[torch.Tensor] = None,
    positions: Optional[torch.Tensor] = None,
    fallback_k_mat: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute pose-based camera-overlap similarity matrix K_cam in [0, 1]."""
    if dirs is None and positions is None:
        if fallback_k_mat is None:
            raise ValueError("Either dirs/positions or fallback_k_mat must be provided.")
        return fallback_k_mat.float()

    ref = dirs if dirs is not None else positions
    assert ref is not None
    bsz, num_views = ref.shape[:2]
    k_cam = ref.new_ones((bsz, num_views, num_views), dtype=torch.float32)

    if dirs is not None:
        f_hat = F.normalize(dirs.float(), p=2, dim=-1, eps=1e-6)
        cos_dir = torch.bmm(f_hat, f_hat.transpose(1, 2)).clamp(-1.0, 1.0)
        k_cam = k_cam * torch.exp(-2.0 * (1.0 - cos_dir))

    if positions is not None:
        pos = positions.float()
        pdist = torch.cdist(pos, pos, p=2)
        scale = (
            pdist.reshape(bsz, -1)
            .median(dim=-1)
            .values.view(bsz, 1, 1)
            .clamp_min(1e-6)
        )
        k_cam = k_cam * torch.exp(-1.0 * (pdist / scale))

    k_cam = 0.5 * (k_cam + k_cam.transpose(1, 2))
    eye = torch.eye(num_views, device=k_cam.device, dtype=k_cam.dtype)
    k_cam = k_cam * (1.0 - eye) + eye
    return k_cam.clamp(0.0, 1.0)


@torch.no_grad()
def _kmeans_pp_medoid_anchors(
    feats: torch.Tensor,
    num_anchors: int,
    seed: int = 0,
    num_iters: int = 15,
) -> torch.Tensor:
    """Deterministic k-means++ clustering followed by distinct cluster-medoid selection.

    Args:
        feats: Per-view descriptors [B, V, D].
        num_anchors: Number of anchors N <= V.
        seed: Deterministic RNG seed for k-means++ initialization.
        num_iters: Lloyd refinement iterations.

    Returns:
        anchor_idx: Strictly distinct anchor view indices [B, N].
    """
    bsz, num_views, _ = feats.shape
    device = feats.device
    k = max(1, min(int(num_anchors), num_views))
    x_all = feats.float()

    anchor_rows = []
    for bi in range(bsz):
        x = x_all[bi]  # [V, D]
        if k >= num_views:
            anchor_rows.append(torch.arange(num_views, device=device, dtype=torch.long))
            continue

        gen = torch.Generator(device="cpu").manual_seed(int(seed) + 1009 * bi)
        # k-means++ initialization
        first = int(torch.randint(0, num_views, (1,), generator=gen).item())
        chosen = [first]
        chosen_mask = torch.zeros(num_views, dtype=torch.bool, device=device)
        chosen_mask[first] = True
        min_sq_dist = (x - x[first : first + 1]).pow(2).sum(dim=-1)

        for _ in range(1, k):
            probs = min_sq_dist.clamp_min(0.0).masked_fill(chosen_mask, 0.0)
            p_sum = float(probs.sum().item())
            if p_sum > 1e-12:
                p_cpu = (probs / p_sum).detach().cpu()
                nxt = int(torch.multinomial(p_cpu, 1, generator=gen).item())
            else:
                avail = torch.nonzero(~chosen_mask, as_tuple=False).view(-1)
                nxt = int(avail[0].item())
            chosen.append(nxt)
            chosen_mask[nxt] = True
            d_new = (x - x[nxt : nxt + 1]).pow(2).sum(dim=-1)
            min_sq_dist = torch.minimum(min_sq_dist, d_new)

        centroids = x[torch.tensor(chosen, device=device, dtype=torch.long)].clone()  # [k, D]

        # Lloyd iterations
        for _ in range(num_iters):
            dists = torch.cdist(x, centroids, p=2)  # [V, k]
            labels = dists.argmin(dim=-1)  # [V]
            new_centroids = centroids.clone()
            for ci in range(k):
                members = labels == ci
                if bool(members.any()):
                    new_centroids[ci] = x[members].mean(dim=0)
                else:
                    # Re-seed empty cluster to farthest view from current centroids
                    far_idx = int(dists.min(dim=-1).values.argmax().item())
                    new_centroids[ci] = x[far_idx]
            if torch.allclose(centroids, new_centroids, atol=1e-5):
                centroids = new_centroids
                break
            centroids = new_centroids

        # Select strictly distinct medoid view closest to each centroid
        dists = torch.cdist(centroids, x, p=2)  # [k, V]
        used = torch.zeros(num_views, dtype=torch.bool, device=device)
        medoids = []
        for ci in range(k):
            d_row = dists[ci].masked_fill(used, float("inf"))
            best_v = int(d_row.argmin().item())
            medoids.append(best_v)
            used[best_v] = True
        anchor_rows.append(torch.tensor(medoids, device=device, dtype=torch.long))

    return torch.stack(anchor_rows, dim=0)


@torch.no_grad()
def assign_hard_top1_neighbors(
    k_mat: torch.Tensor,
    anchor_idx: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Assign each non-anchor view strictly to its single highest-affinity anchor (Voronoi hard top-1).

    Pads variable-size Voronoi clusters up to M_max = max_{b,k} |C_{b,k}| and returns a
    boolean validity mask `nbr_valid_mask` so attention layers cleanly mask padded slots
    with -inf (never attending to dummy views).

    Args:
        k_mat: Multi-view similarity kernel [B, V, V].
        anchor_idx: Selected anchor view indices [B, N].

    Returns:
        nbr_idx: Support view indices [B, N, M_max] (padded slots hold anchor_idx safely).
        nbr_aff: Support kernel affinities [B, N, M_max] (padded slots hold 0.0).
        nbr_valid_mask: Boolean mask [B, N, M_max] (True for real routed views, False for padding).
    """
    bsz, num_views, _ = k_mat.shape
    num_anchors = anchor_idx.shape[1]
    device = k_mat.device
    num_support = num_views - num_anchors

    if num_support <= 0:
        empty_idx = torch.empty(bsz, num_anchors, 0, dtype=torch.long, device=device)
        empty_aff = torch.empty(bsz, num_anchors, 0, dtype=torch.float32, device=device)
        empty_mask = torch.empty(bsz, num_anchors, 0, dtype=torch.bool, device=device)
        return empty_idx, empty_aff, empty_mask

    k_fp32 = k_mat.float()
    clusters: list[list[list[Tuple[int, float]]]] = []
    max_cluster = 0

    for bi in range(bsz):
        anc_b = anchor_idx[bi]  # [N]
        is_anc = torch.zeros(num_views, dtype=torch.bool, device=device)
        is_anc[anc_b] = True
        non_anc = torch.nonzero(~is_anc, as_tuple=False).view(-1)  # [S]
        # Affinity between each anchor and each non-anchor view: [N, S]
        aff_ns = k_fp32[bi][anc_b][:, non_anc]
        owners = aff_ns.argmax(dim=0)  # [S] in 0..N-1

        b_clusters: list[list[Tuple[int, float]]] = [[] for _ in range(num_anchors)]
        for si in range(non_anc.numel()):
            owner_k = int(owners[si].item())
            v_id = int(non_anc[si].item())
            a_val = float(aff_ns[owner_k, si].item())
            b_clusters[owner_k].append((v_id, a_val))

        for k_i in range(num_anchors):
            b_clusters[k_i].sort(key=lambda t: t[1], reverse=True)
            if len(b_clusters[k_i]) > max_cluster:
                max_cluster = len(b_clusters[k_i])
        clusters.append(b_clusters)

    m_max = max(1, max_cluster)
    # Pad indices with the anchor's own index (safe gather) and mask them strictly False
    nbr_idx = anchor_idx.unsqueeze(-1).expand(bsz, num_anchors, m_max).clone()
    nbr_aff = torch.zeros((bsz, num_anchors, m_max), dtype=torch.float32, device=device)
    nbr_valid_mask = torch.zeros((bsz, num_anchors, m_max), dtype=torch.bool, device=device)

    for bi in range(bsz):
        for k_i in range(num_anchors):
            items = clusters[bi][k_i]
            for slot, (v_id, a_val) in enumerate(items):
                nbr_idx[bi, k_i, slot] = v_id
                nbr_aff[bi, k_i, slot] = max(0.0, min(1.0, a_val))
                nbr_valid_mask[bi, k_i, slot] = True

    return nbr_idx, nbr_aff, nbr_valid_mask


@torch.no_grad()
def select_anchors_and_neighbors(
    k_mat: torch.Tensor,
    num_anchors: int,
    target_rel: Optional[torch.Tensor] = None,
    kappa: float = 4.0,
    top_m: Optional[int] = None,
    nbr_ratio: float = 2.0,
    top_m_cap: Optional[int] = 16,
    # Optional ablation-only position prior (default strictly pose-free: lambda_pos=0.0)
    positions: Optional[torch.Tensor] = None,
    lambda_pos: float = 0.0,
    # Optional Table VIII inference-only anchor selection modes (default: "kernel_fps")
    selection_mode: str = "kernel_fps",
    dirs: Optional[torch.Tensor] = None,
    view_feats: Optional[torch.Tensor] = None,
    selection_seed: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Deterministic pose-free anchor selection and overlapping Top-m neighborhoods.

    Implements Eqs. (5)-(7) when `selection_mode == "kernel_fps"` (default):
      - Global mode (default, target_rel=None): 100% pose-free medoid initialization
        followed by greedy maximum marginal information coverage using d_info = 1 - K.
      - Optional ZPressor++ (Query-Guided) mode (target_rel provided): initializes at the highest
        target-relevance view and weights marginal coverage by w_j^t = sigmoid(kappa * r_j^t).
      - Support assignment: each anchor gathers its Top-m most affine views from
        S = {1..V} \\ A (overlapping soft neighborhoods).

    Additional Table VIII selection modes:
      - `"random"`: deterministic seeded uniform random anchor selection.
      - `"overlap"`: greedy maximum camera-overlap coverage using pose kernel K_cam.
      - `"feat_kmeans"`: k-means++ on mean view features -> medoid anchor per cluster.
      - `"cam_kmeans"`: k-means++ on camera extrinsics embeddings -> medoid anchor per cluster.
    """
    bsz, num_views, _ = k_mat.shape
    device = k_mat.device
    num_anchors = max(1, min(int(num_anchors), num_views))

    # Step 1: Anchor selection
    selected_mask = torch.zeros(bsz, num_views, dtype=torch.bool, device=device)
    batch_idx = torch.arange(bsz, device=device)

    if selection_mode == "kernel_fps":
        d_info = (1.0 - k_mat.float()).clamp_min(0.0)
        if positions is not None and lambda_pos > 0.0:
            pos = positions.float()
            pdist = torch.cdist(pos, pos, p=2)
            scale = pdist.reshape(bsz, -1).median(dim=-1).values.view(bsz, 1, 1).clamp_min(1e-6)
            d_info = d_info + lambda_pos * (pdist / scale)

        eye = torch.eye(num_views, device=device, dtype=torch.bool).unsqueeze(0)
        d_info = d_info.masked_fill(eye, 0.0)

        anchor_list = []
        if target_rel is not None:
            rel = target_rel.float()
            rel_centered = rel - rel.mean(dim=-1, keepdim=True)
            weights = torch.sigmoid(kappa * rel_centered)
            first = rel.argmax(dim=-1)
        else:
            weights = None
            first = d_info.sum(dim=-1).argmin(dim=-1)

        anchor_list.append(first)
        selected_mask[batch_idx, first] = True
        min_dist = d_info[batch_idx, first].clone()

        for _ in range(1, num_anchors):
            score = min_dist if weights is None else (min_dist * weights)
            score = score.masked_fill(selected_mask, -1.0)
            nxt = score.argmax(dim=-1)
            anchor_list.append(nxt)
            selected_mask[batch_idx, nxt] = True
            min_dist = torch.minimum(min_dist, d_info[batch_idx, nxt])

        anchor_idx = torch.stack(anchor_list, dim=1)
    elif selection_mode == "random":
        rows = []
        for bi in range(bsz):
            gen = torch.Generator(device="cpu").manual_seed(int(selection_seed) + 1009 * bi)
            perm = torch.randperm(num_views, generator=gen)[:num_anchors].to(device=device)
            rows.append(perm)
        anchor_idx = torch.stack(rows, dim=0)
        selected_mask.scatter_(1, anchor_idx, True)
    elif selection_mode == "overlap":
        # Greedy maximum frustum/camera-overlap coverage using pose similarity matrix K_cam
        k_cam = _compute_camera_overlap_kernel(
            dirs=dirs, positions=positions, fallback_k_mat=k_mat
        )
        anchor_list = []
        cov = torch.zeros(bsz, num_views, dtype=torch.float32, device=device)
        for _ in range(num_anchors):
            # Marginal gain of adding view i: sum_j max(0, K_cam[i, j] - cov[j])
            gain = (k_cam - cov.unsqueeze(1)).clamp_min(0.0).sum(dim=-1)
            gain = gain.masked_fill(selected_mask, -1.0)
            nxt = gain.argmax(dim=-1)
            anchor_list.append(nxt)
            selected_mask[batch_idx, nxt] = True
            cov = torch.maximum(cov, k_cam[batch_idx, nxt])
        anchor_idx = torch.stack(anchor_list, dim=1)
    elif selection_mode == "feat_kmeans":
        if view_feats is not None:
            f_desc = F.normalize(view_feats.float(), p=2, dim=-1, eps=1e-6)
        else:
            # Fallback to rows of K if raw view_feats not supplied
            f_desc = F.normalize(k_mat.float(), p=2, dim=-1, eps=1e-6)
        anchor_idx = _kmeans_pp_medoid_anchors(f_desc, num_anchors, seed=selection_seed)
        selected_mask.scatter_(1, anchor_idx, True)
    elif selection_mode == "cam_kmeans":
        parts = []
        if positions is not None:
            pos = positions.float()
            pos_c = pos - pos.mean(dim=1, keepdim=True)
            pos_std = pos_c.norm(dim=-1, keepdim=True).mean(dim=1, keepdim=True).clamp_min(1e-6)
            parts.append(pos_c / pos_std)
        if dirs is not None:
            parts.append(F.normalize(dirs.float(), p=2, dim=-1, eps=1e-6))
        if parts:
            cam_desc = torch.cat(parts, dim=-1)
        else:
            cam_desc = F.normalize(k_mat.float(), p=2, dim=-1, eps=1e-6)
        anchor_idx = _kmeans_pp_medoid_anchors(cam_desc, num_anchors, seed=selection_seed)
        selected_mask.scatter_(1, anchor_idx, True)
    else:
        raise ValueError(
            f"Unknown selection_mode='{selection_mode}'. "
            "Expected one of ('kernel_fps', 'random', 'overlap', 'feat_kmeans', 'cam_kmeans')."
        )

    # Step 2: Overlapping Top-m support neighborhood assignment from S = {1..V} \ A
    num_support = num_views - num_anchors
    if num_support == 0:
        empty_idx = torch.empty(bsz, num_anchors, 0, dtype=torch.long, device=device)
        empty_aff = torch.empty(bsz, num_anchors, 0, dtype=torch.float32, device=device)
        return anchor_idx, empty_idx, empty_aff

    if top_m is None:
        m_auto = max(1, int(math.ceil(nbr_ratio * num_views / num_anchors)))
        if top_m_cap is not None:
            m_auto = min(m_auto, int(top_m_cap))
        m_eff = min(num_support, m_auto)
    else:
        m_eff = max(1, min(num_support, int(top_m)))

    anchor_rows = k_mat.float().gather(
        dim=1,
        index=anchor_idx.unsqueeze(-1).expand(-1, -1, num_views),
    )
    anchor_rows_masked = anchor_rows.masked_fill(selected_mask.unsqueeze(1), -1.0)

    nbr_aff, nbr_idx = torch.topk(anchor_rows_masked, k=m_eff, dim=-1, largest=True, sorted=True)
    nbr_aff = nbr_aff.clamp(0.0, 1.0)
    return anchor_idx, nbr_idx, nbr_aff
