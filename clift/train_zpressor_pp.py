"""Train unified ZPressor++ on frozen pretrained CLiFT (DL3DV) via Hydra + Lightning.

Usage:
    python train_zpressor_pp.py data=dl3dv model=encoder_decoder \
        +model.ckpt_path=pretrained/clift_dl3dv.ckpt \
        +zpressor_pp.budget_cap=6 +zpressor_pp.mode=global
"""

from __future__ import annotations

import os

import hydra
import lightning.pytorch as pl
import torch
from lightning.pytorch.callbacks import LearningRateMonitor

from src.dataset.dl3dv import build_dl3dv_dataloader
from src.dataset.re10k import build_re10k_val_dataloader
from src.dataset.re10k_load_kmeans import build_re10k_dataloader
from src.lightning_clift_zpressor_pp import LightningCLiFTZPressorPPWrapper
from src.utils.step_tracker import StepTracker


@hydra.main(version_base=None, config_path="config", config_name="global_config")
def main(cfg):
    pl.seed_everything(cfg.train_seed, workers=True)
    os.makedirs(os.path.join(cfg.experiment_output_path, "training"), exist_ok=True)
    step_tracker = StepTracker()

    if cfg.data.name == "dl3dv":
        train_loader, val_loader = build_dl3dv_dataloader(cfg, step_tracker=step_tracker)
    elif cfg.data.name == "re10k":
        train_loader, _ = build_re10k_dataloader(cfg, step_tracker=step_tracker)
        val_loader = build_re10k_val_dataloader(cfg, step_tracker=step_tracker)
    else:
        raise ValueError(f"Unsupported dataset: {cfg.data.name}")

    model = LightningCLiFTZPressorPPWrapper(cfg, step_tracker=step_tracker)

    # Load frozen pretrained CLiFT encoder + renderer weights
    if cfg.model.get("ckpt_path", None) is not None:
        weights = torch.load(cfg.model.ckpt_path, map_location="cpu", weights_only=False)["state_dict"]
        missing, unexpected = model.transformer.load_state_dict(
            {k.replace("transformer.", ""): v for k, v in weights.items() if k.startswith("transformer.")},
            strict=False,
        )
        print(
            f"[CLiFT-ZPressor++] Loaded pretrained CLiFT {cfg.model.ckpt_path} "
            f"(missing={len(missing)}, unexpected={len(unexpected)})"
        )

    callbacks = [
        hydra.utils.instantiate(cfg.checkpoint_monitor),
        hydra.utils.instantiate(cfg.last_checkpoint),
        LearningRateMonitor(logging_interval="step"),
    ]
    logger = hydra.utils.instantiate(cfg.logger)
    trainer = pl.Trainer(callbacks=callbacks, logger=logger, **cfg.trainer)
    trainer.fit(
        model=model,
        train_dataloaders=train_loader,
        val_dataloaders=val_loader,
        ckpt_path=cfg.ckpt_path,
    )


if __name__ == "__main__":
    main()
