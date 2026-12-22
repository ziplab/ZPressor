"""LVSM Decoder-Only + Unified 100% Pose-Free ZPressor++ / ZPressor++ (Query-Guided) Wrapper.

Subclasses Haian-Jin/LVSM's Images2LatentScene directly so it trains and evaluates
natively with LVSM's official `train.py` and `inference.py` via:
    model.class_name: model.LVSM_scene_decoder_only_zpressor_pp.Images2LatentSceneZPressorPP

Inserts the unified ZPressorPPCompressor immediately after `self.image_tokenizer` and
before the frozen 24-layer joint transformer (Sec. III-E).
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn.functional as F
from easydict import EasyDict as edict
from einops import rearrange, repeat

from model.LVSM_scene_decoder_only import Images2LatentScene
from zpressor_pp import (
    QualityGatedDistillationLoss,
    ZPressorPPCompressor,
    ZPressorPPConfig,
    compute_target_relevance,
)


def _center_ray_from_maps(ray_o: torch.Tensor, ray_d: torch.Tensor):
    """Extract center pixel ray origin & unit viewing direction [B, V, 3]."""
    h, w = ray_d.shape[-2], ray_d.shape[-1]
    c_dir = F.normalize(ray_d[:, :, :, h // 2, w // 2].float(), p=2, dim=-1, eps=1e-6)
    c_org = ray_o[:, :, :, h // 2, w // 2].float()
    return c_org, c_dir


class Images2LatentSceneZPressorPP(Images2LatentScene):
    """Frozen pretrained LVSM Decoder-Only + unified trainable ZPressorPPCompressor."""

    def __init__(self, config):
        super().__init__(config)
        zcfg = config.model.get("zpressor_pp", {})
        d_model = int(config.model.transformer.d)

        # Load frozen pretrained LVSM weights if provided
        pretrained_backbone = zcfg.get("pretrained_backbone", "")
        if pretrained_backbone:
            ckpt = torch.load(pretrained_backbone, map_location="cpu")
            sd = ckpt.get("model", ckpt.get("state_dict", ckpt))
            # Strip optional DDP 'module.' prefix
            sd = {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}
            missing, unexpected = self.load_state_dict(sd, strict=False)
            print(
                f"[LVSM-ZPressor++] Loaded pretrained LVSM {pretrained_backbone} "
                f"(missing={len(missing)}, unexpected={len(unexpected)})"
            )

        self.freeze_backbone = bool(zcfg.get("freeze_backbone", True))
        if self.freeze_backbone:
            for p in self.parameters():
                p.requires_grad_(False)

        self.zpressor_pp_mode = str(zcfg.get("mode", "global"))  # "global" | "query_guided"
        self.zpressor_pp_budget_cap = zcfg.get("budget_cap", 10)
        self.zpressor_pp_fixed_n = zcfg.get("fixed_n", None)
        self.zpressor_pp_beta_kl = float(zcfg.get("beta_kl", 1e-5))
        self.zpressor_pp_lambda_distill = float(zcfg.get("lambda_distill", 0.2))
        self.zpressor_pp_lambda_d = float(zcfg.get("lambda_d", 0.5))

        train_budgets = tuple(zcfg.get("train_budgets", [4, 6, 8, 10, 12]))
        comp_cfg = ZPressorPPConfig(
            dim=d_model,
            inner_dim=zcfg.get("inner_dim", None),
            num_blocks=int(zcfg.get("num_blocks", 8)),
            num_heads=int(zcfg.get("num_heads", 12)),
            gamma=float(zcfg.get("gamma", 1.0)),
            n_min=int(zcfg.get("n_min", 2)),
            train_budget_choices=train_budgets,
            use_adaln=True,
            use_zero_init_gate=True,
            use_vib=True,
        )
        self.zpressor_pp = ZPressorPPCompressor(comp_cfg)
        self.distill_fn = QualityGatedDistillationLoss()

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_backbone:
            self.image_tokenizer.eval()
            self.target_pose_tokenizer.eval()
            self.transformer_blocks.eval()
            self.transformer_input_layernorm.eval()
            self.image_token_decoder.eval()
            self.zpressor_pp.train(mode)
        return self

    def _decode_from_source_tokens(
        self,
        comp_tokens: torch.Tensor,
        target_pose_tokens: torch.Tensor,
        v_target: int,
        height: int,
        width: int,
    ) -> torch.Tensor:
        """Run frozen LVSM joint transformer + pixel decoder on compressed source tokens.

        comp_tokens: [B * v_target, N_eff * P, D]
        target_pose_tokens: [B * v_target, P, D]
        """
        n_src_tok = comp_tokens.shape[1]
        n_tgt_tok = target_pose_tokens.shape[1]
        transformer_input = torch.cat((comp_tokens, target_pose_tokens), dim=1)
        concat_img_tokens = self.transformer_input_layernorm(transformer_input)
        checkpoint_every = getattr(self.config.training, "grad_checkpoint_every", 1)
        out_tokens = self.pass_layers(
            concat_img_tokens,
            gradient_checkpoint=self.training,
            checkpoint_every=checkpoint_every,
        )
        _, target_image_tokens = out_tokens.split([n_src_tok, n_tgt_tok], dim=1)
        rendered = self.image_token_decoder(target_image_tokens)

        patch_size = self.config.model.target_pose_tokenizer.patch_size
        return rearrange(
            rendered,
            "(b v) (h w) (p1 p2 c) -> b v c (h p1) (w p2)",
            v=v_target,
            h=height // patch_size,
            w=width // patch_size,
            p1=patch_size,
            p2=patch_size,
            c=3,
        )

    def forward(
        self,
        data_batch,
        has_target_image: bool = True,
        mode: Optional[str] = None,
        budget_cap: Optional[int] = None,
        fixed_n: Optional[int] = None,
    ):
        run_mode = mode or self.zpressor_pp_mode
        cap = self.zpressor_pp_budget_cap if budget_cap is None else budget_cap
        fn = self.zpressor_pp_fixed_n if fixed_n is None else fixed_n

        inp, target = self.process_data(
            data_batch,
            has_target_image=has_target_image,
            target_has_input=self.config.training.target_has_input,
            compute_rays=True,
        )

        # Tokenize posed source views: [B, V, P, D]
        posed_input_images = self.get_posed_input(
            images=inp.image, ray_o=inp.ray_o, ray_d=inp.ray_d
        )
        b, v_input, _, _, _ = posed_input_images.size()
        if self.freeze_backbone:
            with torch.no_grad():
                raw_tokens = self.image_tokenizer(posed_input_images).detach()
        else:
            raw_tokens = self.image_tokenizer(posed_input_images)
        _, n_patches, d_model = raw_tokens.size()
        src_tokens = raw_tokens.reshape(b, v_input, n_patches, d_model)

        # Tokenize target poses: [B * v_target, P, D]
        target_pose_cond = self.get_posed_input(ray_o=target.ray_o, ray_d=target.ray_d)
        _, v_target, _, _, _ = target_pose_cond.size()
        if self.freeze_backbone:
            with torch.no_grad():
                target_pose_tokens = self.target_pose_tokenizer(target_pose_cond).detach()
        else:
            target_pose_tokens = self.target_pose_tokenizer(target_pose_cond)

        height, width = target.image_h_w
        side = int(math.isqrt(n_patches))
        grid_shape = (side, side) if side * side == n_patches else None

        if run_mode == "global":
            # 100% Pose-Free one-shot compression shared across all target views
            z_out = self.zpressor_pp(
                x=src_tokens,
                grid_shape=grid_shape,
                fixed_n=fn,
                budget_cap=cap,
            )
            kl_loss = z_out.kl_loss
            n_used = z_out.n_used
            comp_flat = z_out.z.reshape(b, n_used * n_patches, d_model)
            comp_rep = repeat(comp_flat, "b np d -> (b vt) np d", vt=v_target)
            rendered_images = self._decode_from_source_tokens(
                comp_rep, target_pose_tokens, v_target, height, width
            )
        elif run_mode == "query_guided":
            # ZPressor++ (Query-Guided): identical weights, zero-overhead target-relevance weighting
            src_org, src_dir = _center_ray_from_maps(inp.ray_o, inp.ray_d)
            tgt_org, tgt_dir = _center_ray_from_maps(target.ray_o, target.ray_d)
            tgt_tok_bv = target_pose_tokens.reshape(b, v_target, n_patches, d_model)

            rendered_list = []
            kl_acc = src_tokens.new_zeros((), dtype=torch.float32)
            n_used = 0
            for t_idx in range(v_target):
                rel = compute_target_relevance(
                    src_dirs=src_dir,
                    tgt_dir=tgt_dir[:, t_idx],
                    src_geo=src_org,
                    tgt_geo=tgt_org[:, t_idx],
                    lambda_d=self.zpressor_pp_lambda_d,
                )
                z_out = self.zpressor_pp(
                    x=src_tokens,
                    target_rel=rel,
                    grid_shape=grid_shape,
                    fixed_n=fn,
                    budget_cap=cap,
                )
                kl_acc = kl_acc + z_out.kl_loss
                n_used = z_out.n_used
                comp_t = z_out.z.reshape(b, n_used * n_patches, d_model)
                out_t = self._decode_from_source_tokens(
                    comp_t, tgt_tok_bv[:, t_idx], 1, height, width
                )
                rendered_list.append(out_t)
            kl_loss = kl_acc / max(1, v_target)
            rendered_images = torch.cat(rendered_list, dim=1)
        else:
            raise ValueError(f"Unknown zpressor_pp mode: {run_mode}")

        if has_target_image:
            loss_metrics = self.loss_computer(rendered_images, target.image)
            total = loss_metrics.loss + self.zpressor_pp_beta_kl * kl_loss
            loss_metrics.zpressor_pp_kl = kl_loss.detach()
            loss_metrics.zpressor_pp_n_used = torch.tensor(float(n_used), device=rendered_images.device)

            if self.training and self.zpressor_pp_lambda_distill > 0.0:
                with torch.no_grad():
                    full_flat = src_tokens.reshape(b, v_input * n_patches, d_model)
                    full_rep = repeat(full_flat, "b np d -> (b vt) np d", vt=v_target)
                    teacher_rgb = self._decode_from_source_tokens(
                        full_rep, target_pose_tokens, v_target, height, width
                    )
                distill_loss = self.distill_fn(rendered_images, teacher_rgb, target.image)
                total = total + self.zpressor_pp_lambda_distill * distill_loss
                loss_metrics.zpressor_pp_distill = distill_loss.detach()

            loss_metrics.loss = total
        else:
            loss_metrics = None

        return edict(
            input=inp,
            target=target,
            loss_metrics=loss_metrics,
            render=rendered_images,
        )
