"""Train unified ZPressor++ on frozen pretrained LagerNVS (DL3DV).

Only ZPressorPPCompressor parameters are optimized with elastic variable-budget
sampling A in {4, 6, 8, 10, 12}, VIB KL regularization, and optional
quality-gated RGB distillation (Eq. 10).
"""

from __future__ import annotations

import os
import random
import sys

import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.tensorboard import SummaryWriter

from data.dynamic_dataloader import DynamicTorchDataset
from models.encoder_decoder_zpressor_pp import build_lagernvs_zpressor_pp
from train_utils import get_loss_fn, get_lr_lambda, get_next_batch, process_gradients
from utils import misc
from zpressor_pp import ZPressorPPUnifiedLoss


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed_all(seed)


def main(cfg) -> None:
    cfg.log_dir = os.path.join(cfg.log_dir, cfg.exp_name)
    misc.init_distributed_mode(cfg)
    device = torch.device(cfg.gpu)
    torch.cuda.set_device(device)
    set_seed(cfg.seed + misc.get_rank())

    if misc.is_main_process():
        os.makedirs(cfg.log_dir, exist_ok=True)
        writer = SummaryWriter(log_dir=cfg.log_dir)
    else:
        writer = None

    render_loss_fn = get_loss_fn(cfg, device)
    unified_loss_fn = ZPressorPPUnifiedLoss(
        beta_kl=float(cfg.zpressor_pp.get("beta_kl", 1e-5)),
        lambda_distill=float(cfg.zpressor_pp.get("lambda_distill", 0.2)),
    )

    model = build_lagernvs_zpressor_pp(
        pretrained_ckpt=cfg.zpressor_pp.get("pretrained_backbone", None),
        attention_to_features_type=cfg.model.attention_to_features_type,
        inner_dim=cfg.zpressor_pp.get("inner_dim", None),
        num_zpressor_pp_blocks=int(cfg.zpressor_pp.get("num_blocks", 8)),
        num_zpressor_pp_heads=int(cfg.zpressor_pp.get("num_heads", 12)),
        train_budget_choices=tuple(cfg.zpressor_pp.get("train_budgets", [4, 6, 8, 10, 12])),
        freeze_backbone=True,
        zpressor_pp_mode=cfg.zpressor_pp.get("train_mode", "global"),
        zpressor_pp_budget_cap=cfg.zpressor_pp.get("budget_cap", 12),
    ).to(device)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    print(f"[LagerNVSZPressorPP] Trainable ZPressor++ params: {sum(p.numel() for p in trainable_params) / 1e6:.2f}M")

    if cfg.distributed:
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[cfg.gpu], find_unused_parameters=False
        )

    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=float(cfg.opt.lr),
        weight_decay=float(cfg.opt.weight_decay),
        betas=tuple(cfg.opt.betas),
    )
    lr_lambda = get_lr_lambda(cfg)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    epoch_idx = 0
    batch_size_per_device = max(1, int(cfg.opt.batch_size) // misc.get_world_size())
    dataset_train = DynamicTorchDataset(
        cfg,
        max_bs_for_2_cond=batch_size_per_device,
        num_workers=int(cfg.data.get("num_workers", 4)),
        shuffle=True,
        pin_memory=True,
        split="train",
        seed=int(cfg.seed),
    )
    dataloader_train = dataset_train.get_loader(epoch_idx)
    data_iter = iter(dataloader_train)

    raw_model = model.module if cfg.distributed else model
    use_distill = float(cfg.zpressor_pp.get("lambda_distill", 0.0)) > 0.0
    optimized_param_dict = {n: p for n, p in model.named_parameters() if p.requires_grad}

    for step in range(int(cfg.opt.num_iter_total)):
        train_batch, data_iter, epoch_idx = get_next_batch(
            data_iter, dataset_train, epoch_idx, device
        )
        images, rays, _, cam_token, is_valid, num_cond_views = train_batch
        n_cond = int(num_cond_views[0])

        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            if use_distill:
                output_rgb, teacher_rgb = model(
                    images, rays, cam_token, num_cond_views=n_cond, return_teacher=True
                )
            else:
                output_rgb = model(images, rays, cam_token, num_cond_views=n_cond)
                teacher_rgb = None

            pred_tgt = output_rgb[:, n_cond:]
            gt_tgt = images[:, n_cond:]
            render_dict = render_loss_fn(pred_tgt, gt_tgt, is_valid)
            kl_loss = raw_model.last_kl_loss if raw_model.last_kl_loss is not None else pred_tgt.new_zeros(())
            total_loss, logs = unified_loss_fn(
                render_loss=render_dict.loss,
                kl_loss=kl_loss,
                pred_rgb=pred_tgt,
                teacher_rgb=teacher_rgb,
                gt_rgb=gt_tgt,
            )

        total_loss.backward()
        skip = process_gradients(
            total_loss,
            optimized_param_dict,
            trainable_params,
            float(cfg.opt.grad_clip_norm),
        )
        if not skip:
            optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)

        if misc.is_main_process() and step % int(cfg.eval.log_iter) == 0:
            n_used = raw_model.last_n_used or 0
            print(
                f"[step {step}] loss={logs['loss_total']:.4f} "
                f"render={logs['loss_render']:.4f} kl={logs['loss_kl']:.5f} n_used={n_used}"
            )
            if writer is not None:
                for k, v in logs.items():
                    writer.add_scalar(f"train/{k}", float(v), step)
                writer.add_scalar("train/n_used", float(n_used), step)

        if misc.is_main_process() and (step + 1) % int(cfg.eval.ckpt_iter) == 0:
            ckpt_path = os.path.join(cfg.log_dir, f"zpressor_pp_step_{step + 1:06d}.pt")
            torch.save(
                {"zpressor_pp": raw_model.zpressor_pp.state_dict(), "step": step + 1, "cfg": OmegaConf.to_container(cfg)},
                ckpt_path,
            )
            print(f"[LagerNVSZPressorPP] Saved ZPressor++ checkpoint to {ckpt_path}")


if __name__ == "__main__":
    base_cfg = OmegaConf.load(sys.argv[1])
    cli_cfg = OmegaConf.from_cli(sys.argv[2:])
    merged = OmegaConf.merge(base_cfg, cli_cfg)
    main(merged)
