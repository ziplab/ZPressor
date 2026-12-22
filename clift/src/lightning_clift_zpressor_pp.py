"""PyTorch Lightning wrapper for frozen CLiFT + unified 100% pose-free ZPressor++."""

from __future__ import annotations

import torch

from src.lightning_clift import LightningCLiFTWrapper
from src.model.squeezer_decoder_dl3dv_zpressor_pp import SqueezerDecoderZPressorPP


class LightningCLiFTZPressorPPWrapper(LightningCLiFTWrapper):
    """Drop-in Lightning module replacing CLiFT's K-means + condenser with ZPressor++."""

    def __init__(self, cfg, step_tracker):
        super().__init__(cfg, step_tracker)
        zcfg = cfg.get("zpressor_pp", {})
        self.beta_kl = float(zcfg.get("beta_kl", 1e-5))
        self.transformer = SqueezerDecoderZPressorPP(
            cfg.model,
            inner_dim=zcfg.get("inner_dim", None),
            num_zpressor_pp_blocks=int(zcfg.get("num_blocks", 8)),
            num_zpressor_pp_heads=int(zcfg.get("num_heads", 12)),
            train_budgets=tuple(zcfg.get("train_budgets", [2, 4, 6, 8])),
            freeze_backbone=bool(zcfg.get("freeze_backbone", True)),
            zpressor_pp_mode=str(zcfg.get("mode", "global")),
            zpressor_pp_budget_cap=int(zcfg.get("budget_cap", 6)),
            zpressor_pp_gamma=float(zcfg.get("gamma", 1.0)),
        )

    def forward(self, data_dict):
        return self.transformer.forward_zpressor_pp(
            input_image=data_dict["condition_views"],
            input_view_plucker_coords=data_dict["condition_views_plucker_coords"],
            target_view_plucker_coords=data_dict["sampled_views_plucker_coords"],
            num_context_views=self._num_context_views(data_dict),
        )

    def training_step(self, data_dict, idx):
        self._get_plucker_coords(data_dict)
        output_dict = self(data_dict)
        loss_dict = self._calc_loss(data_dict, output_dict)

        total_loss = sum(loss_dict.values())
        kl_loss = output_dict.get("kl_loss", None)
        if kl_loss is not None:
            self.log("train_loss/zpressor_pp_kl", kl_loss, on_step=True, on_epoch=False)
            total_loss = total_loss + self.beta_kl * kl_loss

        for loss_name, loss in loss_dict.items():
            self.log(f"train_loss/{loss_name}", loss, on_step=True, on_epoch=False)
        self.log("train_loss/total_loss", total_loss, on_step=True, on_epoch=False)
        if output_dict.get("n_used") is not None:
            self.log("train/zpressor_pp_n_used", float(output_dict["n_used"]), on_step=True, on_epoch=False)
        return total_loss

    def validation_step(self, data_dict, idx):
        self._get_plucker_coords(data_dict)
        output_dict = self(data_dict)
        loss_dict = self._calc_loss(data_dict, output_dict)
        metric_dict, _ = self._calc_metric(data_dict, output_dict)
        for metric_name, metric in metric_dict.items():
            self.log(f"val_metric/{metric_name}", metric, on_step=False, on_epoch=True, sync_dist=True)
        total_loss = sum(loss_dict.values())
        self.log("val_loss/total_loss", total_loss, on_step=False, on_epoch=True, sync_dist=True)
        return total_loss

    def test_step(self, data_dict, idx):
        self._get_plucker_coords(data_dict)
        output_dict = self(data_dict)
        metric_dict, psnr_raw = self._calc_metric(data_dict, output_dict)
        for metric_name, metric in metric_dict.items():
            self.log(f"test_metric/{metric_name}", metric, on_step=False, on_epoch=True, sync_dist=True)
        if self.cfg.save_images or self.cfg.save_videos:
            self._save_test_samples(data_dict, output_dict, psnr_raw)

    def setup(self, stage=None):
        # Keep frozen CLiFT backbone frozen and only ZPressorPPCompressor trainable before DDP wrap
        if self.transformer.freeze_backbone:
            for p in self.transformer.parameters():
                p.requires_grad = False
            for p in self.transformer.zpressor_pp.parameters():
                p.requires_grad = True

    def configure_optimizers(self):
        trainable = [p for p in self.transformer.zpressor_pp.parameters() if p.requires_grad]
        lr = float(self.cfg.get("zpressor_pp", {}).get("lr", 2e-4))
        wd = float(self.cfg.get("zpressor_pp", {}).get("weight_decay", 0.05))
        return torch.optim.AdamW(trainable, lr=lr, weight_decay=wd, betas=(0.9, 0.95))
