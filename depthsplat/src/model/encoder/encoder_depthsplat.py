from dataclasses import dataclass
from typing import Literal, Optional, List

import torch
import random
from torch.utils.checkpoint import checkpoint as grad_checkpoint
from einops import rearrange, repeat
from jaxtyping import Float
from torch import Tensor, nn

from ...dataset.shims.patch_shim import apply_patch_shim
from ...dataset.types import BatchedExample, DataShim
from ...geometry.projection import sample_image_grid
from ..types import Gaussians
from .common.gaussian_adapter import GaussianAdapter, GaussianAdapterCfg
from .encoder import Encoder
from .visualization.encoder_visualizer_depthsplat_cfg import EncoderVisualizerDepthSplatCfg

import torchvision.transforms as T
import torch.nn.functional as F

from .unimatch.mv_unimatch import MultiViewUniMatch, set_num_views
from .unimatch.ldm_unet.unet import UNetModel
from .unimatch.feature_upsampler import ResizeConvFeatureUpsampler
from .unimatch.dpt_head import DPTHead

from zpressor.utils import center_filter


@dataclass
class OpacityMappingCfg:
    initial: float
    final: float
    warm_up: int
    no_mapping: bool


@dataclass
class EncoderDepthSplatCfg:
    name: Literal["depthsplat"]
    d_feature: int
    num_depth_candidates: int
    num_surfaces: int
    visualizer: EncoderVisualizerDepthSplatCfg
    gaussian_adapter: GaussianAdapterCfg
    opacity_mapping: OpacityMappingCfg
    gaussians_per_pixel: int
    unimatch_weights_path: str | None
    downscale_factor: int
    shim_patch_size: int
    multiview_trans_attn_split: int
    costvolume_unet_feat_dim: int
    costvolume_unet_channel_mult: List[int]
    costvolume_unet_attn_res: List[int]
    depth_unet_feat_dim: int
    depth_unet_attn_res: List[int]
    depth_unet_channel_mult: List[int]

    # mv_unimatch
    upsample_factor: int
    lowest_feature_resolution: int
    depth_unet_channels: int
    grid_sample_disable_cudnn: bool
    no_cross_attn: bool
    use_cost_volume: bool
    use_cluster: bool
    cluster_num: int
    min_cluster_num: int
    max_cluster_num: int
    num_zpressor_layers: int
    cluster_group: List[int]
    apply_cluster_steps: int
    use_clstoken: bool
    use_avg_token: bool
    no_self_attn: bool

    # depthsplat color branch
    large_gaussian_head: bool
    color_large_unet: bool
    init_sh_input_img: bool
    feature_upsampler_channels: int
    gaussian_regressor_channels: int

    # loss config
    supervise_intermediate_depth: bool
    return_depth: bool

    # only depth
    train_depth_only: bool

    # monodepth config
    monodepth_vit_type: str

    # multi-view matching
    costvolume_nearest_n_views: Optional[int] = None
    multiview_trans_nearest_n_views: Optional[int] = None

    # ZPressor++ unified adaptive compressor options (default preserves ZPressor compat)
    compressor_type: str = "zpressor"  # "zpressor" | "zpressor_pp"
    zpressor_pp_gamma: float = 1.0
    zpressor_pp_n_min: int = 2
    zpressor_pp_n_max: int = 0
    zpressor_pp_adaptive: bool = True
    zpressor_pp_alpha_rot: float = 0.0
    zpressor_pp_beta_kl: float = 1e-5
    num_zpressor_pp_layers: int = 8

    # Official DepthSplat v2 multi-scale & DPT feature upsampler options
    num_scales: int = 1
    use_dpt_feature_upsampler: bool = False
    lightweight_gaussian_regressor: bool = False


class EncoderDepthSplat(Encoder[EncoderDepthSplatCfg]):
    def __init__(self, cfg: EncoderDepthSplatCfg) -> None:
        super().__init__(cfg)

        self.depth_predictor = MultiViewUniMatch(
            num_scales=cfg.num_scales,
            upsample_factor=cfg.upsample_factor,
            lowest_feature_resolution=cfg.lowest_feature_resolution,
            vit_type=cfg.monodepth_vit_type,
            unet_channels=cfg.depth_unet_channels,
            grid_sample_disable_cudnn=cfg.grid_sample_disable_cudnn,
            no_cross_attn=cfg.no_cross_attn,
            use_cost_volume=cfg.use_cost_volume,
            use_cluster=cfg.use_cluster,
            apply_cluster_steps=cfg.apply_cluster_steps,
            use_clstoken=cfg.use_clstoken,
            use_avg_token=cfg.use_avg_token,
            no_self_attn=cfg.no_self_attn,
            num_zpressor_layers=(
                cfg.num_zpressor_pp_layers
                if cfg.compressor_type == "zpressor_pp"
                else cfg.num_zpressor_layers
            ),
            compressor_type=cfg.compressor_type,
            zpressor_pp_gamma=cfg.zpressor_pp_gamma,
            zpressor_pp_n_min=cfg.zpressor_pp_n_min,
            zpressor_pp_n_max=cfg.zpressor_pp_n_max if cfg.zpressor_pp_n_max > 0 else None,
            zpressor_pp_adaptive=cfg.zpressor_pp_adaptive,
            zpressor_pp_alpha_rot=cfg.zpressor_pp_alpha_rot,
        )

        if self.cfg.train_depth_only:
            return

        # upsample to the original resolution
        if self.cfg.use_dpt_feature_upsampler:
            vit_dpt_cfgs = {
                "vits": {"in_channels": 384, "out_channels": [48, 96, 192, 384]},
                "vitb": {"in_channels": 768, "out_channels": [96, 192, 384, 768]},
                "vitl": {"in_channels": 1024, "out_channels": [128, 256, 512, 1024]},
            }
            dpt_c = vit_dpt_cfgs[self.cfg.monodepth_vit_type]
            self.feature_upsampler = DPTHead(
                in_channels=dpt_c["in_channels"],
                features=self.cfg.feature_upsampler_channels,
                out_channels=dpt_c["out_channels"],
                downsample_factor=cfg.upsample_factor,
                num_scales=cfg.num_scales,
                return_feature=True,
            )
        else:
            self.feature_upsampler = ResizeConvFeatureUpsampler(
                lowest_feature_resolution=cfg.lowest_feature_resolution,
                out_channels=self.cfg.feature_upsampler_channels,
                vit_type=self.cfg.monodepth_vit_type,
            )
        feature_upsampler_channels = self.cfg.feature_upsampler_channels
        
        # gaussians adapter
        self.gaussian_adapter = GaussianAdapter(cfg.gaussian_adapter)

        # unet / lightweight conv gaussian regressor
        # concat(img, depth, match_prob, features)
        in_channels = 3 + 1 + 1 + feature_upsampler_channels
        channels = self.cfg.gaussian_regressor_channels

        if self.cfg.lightweight_gaussian_regressor:
            self.gaussian_regressor = nn.Sequential(
                nn.Conv2d(in_channels, channels, 3, 1, 1),
                nn.GELU(),
                nn.Conv2d(channels, channels, 3, 1, 1),
            )
        else:
            modules = [
                nn.Conv2d(in_channels, channels, 3, 1, 1),
                nn.GroupNorm(8, channels),
                nn.GELU(),
            ]

            if self.cfg.color_large_unet or self.cfg.gaussian_regressor_channels == 16:
                unet_channel_mult = [1, 2, 4, 4, 4]
            else:
                unet_channel_mult = [1, 1, 1, 1, 1]
            unet_attn_resolutions = [16]

            modules.append(
                UNetModel(
                    image_size=None,
                    in_channels=channels,
                    model_channels=channels,
                    out_channels=channels,
                    num_res_blocks=1,
                    attention_resolutions=unet_attn_resolutions,
                    channel_mult=unet_channel_mult,
                    num_head_channels=32 if self.cfg.gaussian_regressor_channels >= 32 else 16,
                    dims=2,
                    postnorm=False,
                    num_frames=2,
                    use_cross_view_self_attn=True,
                )
            )

            modules.append(nn.Conv2d(channels, channels, 3, 1, 1))

            self.gaussian_regressor = nn.Sequential(*modules)

        # predict gaussian parameters: scale, q, sh
        num_gaussian_parameters = self.gaussian_adapter.d_in + 2

        # predict opacity
        num_gaussian_parameters += 1

        # concat(img, features, unet_out, match_prob)
        in_channels = 3 + feature_upsampler_channels + channels + 1

        if self.cfg.feature_upsampler_channels != 128:
            self.gaussian_head = nn.Sequential(
                nn.Conv2d(in_channels, num_gaussian_parameters,
                            3, 1, 1, padding_mode='replicate'),
                nn.GELU(),
                nn.Conv2d(num_gaussian_parameters,
                            num_gaussian_parameters, 3, 1, 1, padding_mode='replicate')
            )
        else:
            self.gaussian_head = nn.Sequential(
                nn.Conv2d(
                    in_channels, num_gaussian_parameters * 2, 3, 1, 1, padding_mode='replicate'),
                nn.GELU(),
                nn.Conv2d(num_gaussian_parameters * 2,
                            num_gaussian_parameters, 3, 1, 1, padding_mode='replicate')
            )

        if self.cfg.init_sh_input_img:
            nn.init.zeros_(self.gaussian_head[-1].weight[10:])
            nn.init.zeros_(self.gaussian_head[-1].bias[10:])

        # init scale
        # first 3: opacity, offset_xy
        nn.init.zeros_(self.gaussian_head[-1].weight[3:6])
        nn.init.zeros_(self.gaussian_head[-1].bias[3:6])

    def forward(
        self,
        context: dict,
        global_step: int,
        deterministic: bool = False,
        visualization_dump: Optional[dict] = None,
        scene_names: Optional[list] = None,
    ):

        if self.cfg.min_cluster_num != 0 and self.cfg.max_cluster_num != 0:
            self.cfg.cluster_num = random.randint(self.cfg.min_cluster_num, self.cfg.max_cluster_num)
            # print("cluster num: ", self.cfg.cluster_num)
            
        # If cluster_group is not empty, use cluster_group and randomly select a cluster_num from it
        if self.cfg.cluster_group != []:
            self.cfg.cluster_num = random.choice(self.cfg.cluster_group)

        device = context["image"].device
        b, v, _, h, w = context["image"].shape
        original_b = b  # Save original batch size for latent_z reshaping

        if not self.cfg.use_cluster:
            self.cfg.cluster_num = v

        # if (
        #     self.cfg.costvolume_nearest_n_views is not None
        #     or self.cfg.multiview_trans_nearest_n_views is not None
        # ):
        #     assert self.cfg.costvolume_nearest_n_views is not None
        #     with torch.no_grad():
        #         xyzs = context["extrinsics"][:, :, :3, -1].detach()
        #         cameras_dist_matrix = torch.cdist(xyzs, xyzs, p=2)
        #         cameras_dist_index = torch.argsort(cameras_dist_matrix)

        #         cameras_dist_index = cameras_dist_index[:,
        #                                                 :, :self.cfg.costvolume_nearest_n_views]
        # else:
        #     cameras_dist_index = None
        is_nn_matrix = self.cfg.costvolume_nearest_n_views is not None or self.cfg.multiview_trans_nearest_n_views is not None
        if is_nn_matrix:
            assert self.cfg.costvolume_nearest_n_views is not None

        # depth prediction
        results_dict = self.depth_predictor(
            context["image"],
            global_step,
            attn_splits_list=[2],
            min_depth=1. / context["far"],
            max_depth=1. / context["near"],
            intrinsics=context["intrinsics"],
            extrinsics=context["extrinsics"],
            is_nn_matrix=is_nn_matrix,
            costvolume_nearest_n_views=self.cfg.costvolume_nearest_n_views,
            cluster_num=self.cfg.cluster_num
        )

        if self.cfg.use_cluster:
            # clustered center views
            center_views = results_dict["center_views"]

            # process context to center views
            images = center_filter(context["image"], center_views)
            extrinsics = center_filter(context["extrinsics"], center_views)
            intrinsics = center_filter(context["intrinsics"], center_views)
        else:
            center_views = None
            images = context["image"]
            extrinsics = context["extrinsics"]
            intrinsics = context["intrinsics"]

        # Actual effective view count after compression (supports adaptive ZPressor++ N*)
        actual_n = images.shape[1]

        # list of [B, N, H, W], with all the intermediate depths
        depth_preds = results_dict['depth_preds']

        # [B, N, H, W]
        depth = depth_preds[-1]

        if self.cfg.train_depth_only:
            # convert format
            # [B, V, H*W, 1, 1]
            depths = rearrange(depth, "b n h w -> b n (h w) () ()")

            if self.cfg.supervise_intermediate_depth and len(depth_preds) > 1:
                # supervise all the intermediate depth predictions
                num_depths = len(depth_preds)

                # [B, N, H*W, 1, 1]
                intermediate_depths = torch.cat(
                    depth_preds[:(num_depths - 1)], dim=0)
                intermediate_depths = rearrange(
                    intermediate_depths, "b n h w -> b n (h w) () ()")

                # concat in the batch dim
                depths = torch.cat((intermediate_depths, depths), dim=0)

                b *= num_depths

            # return depth prediction for supervision
            depths = rearrange(
                depths, "b n (h w) srf s -> b n h w srf s", h=h, w=w
            ).squeeze(-1).squeeze(-1)
            # print(depths.shape)  # [B, N, H, W]

            return {
                "gaussians": None,
                "depths": depths
            }

        # update the num_views in unet attention, useful for random input views & adaptive ZPressor++ N*
        set_num_views(self.gaussian_regressor, actual_n)

        # features [BN, C, H, W] (checkpointed during training to save full-res DPT + regressor VRAM)
        use_ckpt = self.training and torch.is_grad_enabled()
        if self.cfg.use_dpt_feature_upsampler:
            if use_ckpt:
                mono_inter = results_dict["features_mono_intermediate"]
                cnn_rev = results_dict["features_cnn_all_scales"][::-1]
                mv_tuple = (
                    tuple(results_dict["features_mv"])
                    if self.cfg.num_scales > 1
                    else (results_dict["features_mv"][0],)
                )
                n_mono = len(mono_inter)
                n_cnn = len(cnn_rev)

                def _run_feat_up(*tensors):
                    mono_t = list(tensors[:n_mono])
                    cnn_t = list(tensors[n_mono : n_mono + n_cnn])
                    mv_t = list(tensors[n_mono + n_cnn :])
                    return self.feature_upsampler(
                        mono_t,
                        cnn_features=cnn_t,
                        mv_features=(mv_t if self.cfg.num_scales > 1 else mv_t[0]),
                    )

                features = grad_checkpoint(
                    _run_feat_up,
                    *mono_inter,
                    *cnn_rev,
                    *mv_tuple,
                    use_reentrant=False,
                )
            else:
                features = self.feature_upsampler(
                    results_dict["features_mono_intermediate"],
                    cnn_features=results_dict["features_cnn_all_scales"][::-1],
                    mv_features=(
                        results_dict["features_mv"]
                        if self.cfg.num_scales > 1
                        else results_dict["features_mv"][0]
                    ),
                )
        else:
            features = self.feature_upsampler(
                results_dict["features_cnn"],
                results_dict["features_mv"],
                results_dict["features_mono"],
            )

        # match prob from softmax
        # [BN, D, H, W] in feature resolution
        match_prob = results_dict['match_probs'][-1]
        match_prob = torch.max(match_prob, dim=1, keepdim=True)[
            0]  # [BN, 1, H, W]
        match_prob = F.interpolate(
            match_prob, size=depth.shape[-2:], mode='nearest')

        # unet input (cast depth/match_prob to features.dtype for BF16/FP32 consistency)
        concat = torch.cat((
            rearrange(images, "b n c h w -> (b n) c h w").to(features.dtype),
            rearrange(depth, "b n h w -> (b n) () h w").to(features.dtype),
            match_prob.to(features.dtype),
            features,
        ), dim=1)

        if use_ckpt:
            out = grad_checkpoint(self.gaussian_regressor, concat, use_reentrant=False)
        else:
            out = self.gaussian_regressor(concat)

        concat = [out,
                    rearrange(images,
                            "b n c h w -> (b n) c h w").to(out.dtype),
                    features.to(out.dtype),
                    match_prob.to(out.dtype)]

        out = torch.cat(concat, dim=1)

        if use_ckpt:
            gaussians = grad_checkpoint(self.gaussian_head, out, use_reentrant=False)
        else:
            gaussians = self.gaussian_head(out)  # [BN, C, H, W]

        gaussians = rearrange(gaussians, "(b n) c h w -> b n c h w", b=b, n=actual_n)

        depths = rearrange(depth, "b n h w -> b n (h w) () ()")

        # [B, N, H*W, 1, 1]
        densities = rearrange(
            match_prob, "(b n) c h w -> b n (c h w) () ()", b=b, n=actual_n)
        # [B, N, H*W, 84]
        raw_gaussians = rearrange(
            gaussians, "b n c h w -> b n (h w) c")

        if self.cfg.supervise_intermediate_depth and len(depth_preds) > 1:

            # supervise all the intermediate depth predictions
            num_depths = len(depth_preds)

            # [B, V, H*W, 1, 1]
            intermediate_depths = torch.cat(
                depth_preds[:(num_depths - 1)], dim=0)
            
            intermediate_depths = rearrange(
                intermediate_depths, "b n h w -> b n (h w) () ()")

            # concat in the batch dim
            depths = torch.cat((intermediate_depths, depths), dim=0)

            # shared color head
            densities = torch.cat([densities] * num_depths, dim=0)
            raw_gaussians = torch.cat(
                [raw_gaussians] * num_depths, dim=0)

            b *= num_depths

        # Decode final Gaussian parameters strictly in FP32 to prevent BF16 sigmoid/ray/scale NaNs
        with torch.amp.autocast("cuda", enabled=False):
            opacities = raw_gaussians[..., :1].float().sigmoid().unsqueeze(-1)
            raw_gaussians = raw_gaussians[..., 1:].float()
            depths = depths.float()

            # Convert the features and depths into Gaussians.
            xy_ray, _ = sample_image_grid((h, w), device)
            xy_ray = rearrange(xy_ray, "h w xy -> (h w) () xy").float()
            gaussians = rearrange(
                raw_gaussians,
                "... (srf c) -> ... srf c",
                srf=self.cfg.num_surfaces,
            )
            offset_xy = gaussians[..., :2].sigmoid()
            pixel_size = 1 / torch.tensor((w, h), dtype=torch.float32, device=device)
            xy_ray = xy_ray + (offset_xy - 0.5) * pixel_size

            sh_input_images = images.float()

            if self.cfg.supervise_intermediate_depth and len(depth_preds) > 1:
                context_extrinsics = torch.cat(
                    [extrinsics.float()] * len(depth_preds), dim=0)
                context_intrinsics = torch.cat(
                    [intrinsics.float()] * len(depth_preds), dim=0)

                gaussians = self.gaussian_adapter.forward(
                    rearrange(context_extrinsics, "b n i j -> b n () () () i j"),
                    rearrange(context_intrinsics, "b n i j -> b n () () () i j"),
                    rearrange(xy_ray, "b n r srf xy -> b n r srf () xy"),
                    depths,
                    opacities,
                    rearrange(
                        gaussians[..., 2:],
                        "b n r srf c -> b n r srf () c",
                    ),
                    (h, w),
                    input_images=sh_input_images.repeat(
                        len(depth_preds), 1, 1, 1, 1) if self.cfg.init_sh_input_img else None,
                )

            else:
                gaussians = self.gaussian_adapter.forward(
                    rearrange(extrinsics.float(),
                              "b n i j -> b n () () () i j"),
                    rearrange(intrinsics.float(),
                              "b n i j -> b n () () () i j"),
                    rearrange(xy_ray, "b n r srf xy -> b n r srf () xy"),
                    depths,
                    opacities,
                    rearrange(
                        gaussians[..., 2:],
                        "b n r srf c -> b n r srf () c",
                    ),
                    (h, w),
                    input_images=sh_input_images if self.cfg.init_sh_input_img else None,
                )

        # Dump visualizations if needed.
        if visualization_dump is not None:
            visualization_dump["depth"] = rearrange(
                depths, "b n (h w) srf s -> b n h w srf s", h=h, w=w
            )
            visualization_dump["scales"] = rearrange(
                gaussians.scales, "b n r srf spp xyz -> b (n r srf spp) xyz"
            )
            visualization_dump["rotations"] = rearrange(
                gaussians.rotations, "b n r srf spp xyzw -> b (n r srf spp) xyzw"
            )

        gaussians = Gaussians(
            rearrange(
                gaussians.means,
                "b n r srf spp xyz -> b (n r srf spp) xyz",
            ),
            rearrange(
                gaussians.covariances,
                "b n r srf spp i j -> b (n r srf spp) i j",
            ),
            rearrange(
                gaussians.harmonics,
                "b n r srf spp c d_sh -> b (n r srf spp) c d_sh",
            ),
            rearrange(
                gaussians.opacities,
                "b n r srf spp -> b (n r srf spp)",
            ),
            extra_info={
                "center_views": center_views,
            },
        )

        ret = {}

        if self.cfg.return_depth:
            # return depth prediction for supervision
            depths = rearrange(
                depths, "b n (h w) srf s -> b n h w srf s", h=h, w=w
            ).squeeze(-1).squeeze(-1)
            # print(depths.shape)  # [B, N, H, W]
            ret["depths"] = depths
        
        ret["latent_z"] = rearrange(features, "(b n) c h w -> b n c h w", b=original_b, n=actual_n)
        
        ret["gaussians"] = gaussians

        return ret

    def get_data_shim(self) -> DataShim:
        def data_shim(batch: BatchedExample) -> BatchedExample:
            batch = apply_patch_shim(
                batch,
                patch_size=self.cfg.shim_patch_size
                * self.cfg.downscale_factor,
            )

            return batch

        return data_shim

    @property
    def sampler(self):
        return None
