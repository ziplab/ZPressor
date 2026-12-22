"""ZPressor++: Adaptive Bottleneck-Aware Compression for Scalable Feed-Forward NVS.

Single unified PyTorch implementation supporting both:
  - Explicit feed-forward 3DGS backbones (DepthSplat, MVSplat, pixelSplat)
  - Global-attention latent NVS backbones (LagerNVS, LVSM Decoder-Only, CLiFT)
"""

from .adapters import (
    CLiFTAdapter,
    Explicit3DGSAdapter,
    LagerNVSAdapter,
    LVSMAdapter,
)
from .blocks import ElasticZPressorPPBlock
from .compressor import ZPressorPPCompressor, ZPressorPPConfig, ZPressorPPDropIn, ZPressorPPOutput
from .kernel import (
    assign_hard_top1_neighbors,
    compute_affinity_kernel,
    compute_target_relevance,
    estimate_adaptive_count,
    select_anchors_and_neighbors,
)
from .losses import QualityGatedDistillationLoss, ZPressorPPUnifiedLoss
from .utils import (
    center_filter,
    get_zpressor_pp_kl_loss,
    get_zpressor_pp_stats,
    progressive_fps_indices,
)
from .zpressor_compat import (
    ZPressorBottleneckCompat,
    load_zpressor_bottleneck_ckpt,
)

__all__ = [
    "ZPressorPPConfig",
    "ZPressorPPOutput",
    "ZPressorPPCompressor",
    "ZPressorPPDropIn",
    "ElasticZPressorPPBlock",
    "compute_affinity_kernel",
    "estimate_adaptive_count",
    "compute_target_relevance",
    "select_anchors_and_neighbors",
    "assign_hard_top1_neighbors",
    "QualityGatedDistillationLoss",
    "ZPressorPPUnifiedLoss",
    "Explicit3DGSAdapter",
    "LagerNVSAdapter",
    "LVSMAdapter",
    "CLiFTAdapter",
    "center_filter",
    "progressive_fps_indices",
    "get_zpressor_pp_kl_loss",
    "get_zpressor_pp_stats",
    "ZPressorBottleneckCompat",
    "load_zpressor_bottleneck_ckpt",
]
