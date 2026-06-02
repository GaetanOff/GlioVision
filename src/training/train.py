"""
GlioVision training loop.

Usage:
    python src/training/train.py --config configs/config.yaml [--model unet3d] [--epochs 300]

Artifacts written to outputs/:
    best_model.pth  — checkpoint with highest mean validation Dice (ET+TC+WT)/3
    last_model.pth  — checkpoint saved at end of every epoch
    tensorboard/    — TensorBoard event files
"""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

import torch
import torch.nn as nn
import yaml
from monai.inferers import sliding_window_inference
from monai.losses import DiceCELoss
from monai.metrics import DiceMetric
from monai.utils import set_determinism
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.tensorboard import SummaryWriter

from src.data.dataset import build_dataloader
from src.models.model import build_model, stack_image_channels

logger = logging.getLogger(__name__)


def _save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    best_dice: float,
) -> None:
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_dice": best_dice,
        },
        path,
    )


def _compute_val_dice(
    model: nn.Module,
    val_loader,
    device: torch.device,
    cfg: dict,
) -> dict[str, float]:
    model.eval()
    roi_size = cfg["training"]["roi_size"]
    sw_batch = cfg["inference"]["sw_batch_size"]
    overlap = cfg["inference"]["overlap"]

    metric = DiceMetric(include_background=True, reduction="mean", get_not_nans=False)

    with torch.no_grad():
        for batch in val_loader:
            images = stack_image_channels(batch).to(device)
            labels = batch["seg"].to(device)

            logits = sliding_window_inference(
                inputs=images,
                roi_size=roi_size,
                sw_batch_size=sw_batch,
                predictor=model,
                overlap=overlap,
                mode=cfg["inference"]["mode"],
            )
            preds = torch.sigmoid(logits) > 0.5
            metric(y_pred=preds, y=labels)

    result = metric.aggregate()
    metric.reset()

    # result shape: (3,) for ET, TC, WT channels (channel 0 = background, skip)
    # MONAI ConvertToMultiChannel produces [TC, WT, ET] order
    et = result[2].item() if result.numel() > 2 else result[-1].item()
    tc = result[0].item()
    wt = result[1].item()
    mean = (et + tc + wt) / 3.0
    return {"dice_et": et, "dice_tc": tc, "dice_wt": wt, "dice_mean": mean}


def train(cfg: dict, model_override: str | None = None, epochs_override: int | None = None) -> None:
    seed = cfg["project"]["seed"]
    set_determinism(seed=seed)

    if model_override:
        cfg["model"]["name"] = model_override
    if epochs_override:
        cfg["training"]["epochs"] = epochs_override

    output_dir = Path(cfg["logging"]["output_dir"])
    ckpt_dir = Path(cfg["logging"]["checkpoint_dir"])
    tb_dir = Path(cfg["logging"]["tensorboard_dir"])
    for d in (output_dir, ckpt_dir, tb_dir):
        d.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Using device: %s", device)

    model = build_model(cfg).to(device)
    loss_fn = DiceCELoss(to_onehot_y=False, sigmoid=True)
    optimizer = Adam(
        model.parameters(),
        lr=cfg["training"]["learning_rate"],
        weight_decay=cfg["training"]["weight_decay"],
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg["training"]["epochs"])
    scaler = torch.cuda.amp.GradScaler(enabled=cfg["training"].get("amp", True))

    train_loader = build_dataloader("train", cfg)
    val_loader = build_dataloader("val", cfg)

    writer = SummaryWriter(log_dir=str(tb_dir))

    best_dice = -1.0
    patience_counter = 0
    epochs = cfg["training"]["epochs"]
    patience = cfg["training"]["early_stopping_patience"]
    clip_norm = cfg["training"]["gradient_clip_norm"]
    log_every = cfg["logging"]["log_every_n_steps"]
    amp_enabled = cfg["training"].get("amp", True) and device.type == "cuda"

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        step = 0

        for batch in train_loader:
            images = stack_image_channels(batch).to(device)
            labels = batch["seg"].to(device)

            optimizer.zero_grad()
            with torch.cuda.amp.autocast(enabled=amp_enabled):
                logits = model(images)
                loss = loss_fn(logits, labels)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
            scaler.step(optimizer)
            scaler.update()

            epoch_loss += loss.item()
            step += 1

            if step % log_every == 0:
                logger.info(
                    "Epoch %d/%d  step %d  loss=%.4f",
                    epoch, epochs, step, loss.item(),
                )
                global_step = (epoch - 1) * len(train_loader) + step
                writer.add_scalar("train/loss", loss.item(), global_step)
                writer.add_scalar("train/lr", scheduler.get_last_lr()[0], global_step)

        scheduler.step()
        avg_loss = epoch_loss / max(step, 1)

        val_dice = _compute_val_dice(model, val_loader, device, cfg)
        logger.info(
            "Epoch %d/%d | avg_loss=%.4f | Dice ET=%.4f TC=%.4f WT=%.4f mean=%.4f",
            epoch, epochs, avg_loss,
            val_dice["dice_et"], val_dice["dice_tc"],
            val_dice["dice_wt"], val_dice["dice_mean"],
        )

        writer.add_scalar("val/dice_et", val_dice["dice_et"], epoch)
        writer.add_scalar("val/dice_tc", val_dice["dice_tc"], epoch)
        writer.add_scalar("val/dice_wt", val_dice["dice_wt"], epoch)
        writer.add_scalar("val/dice_mean", val_dice["dice_mean"], epoch)

        _save_checkpoint(ckpt_dir / "last_model.pth", model, optimizer, epoch, best_dice)

        if val_dice["dice_mean"] > best_dice:
            best_dice = val_dice["dice_mean"]
            patience_counter = 0
            _save_checkpoint(ckpt_dir / "best_model.pth", model, optimizer, epoch, best_dice)
            logger.info("New best model saved (Dice=%.4f).", best_dice)
        else:
            patience_counter += 1
            if patience_counter >= patience:
                logger.info("Early stopping triggered after %d epochs without improvement.", patience)
                break

    writer.close()
    logger.info("Training complete. Best validation Dice: %.4f", best_dice)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train GlioVision segmentation model.")
    parser.add_argument("--config", type=Path, default=Path("configs/config.yaml"))
    parser.add_argument("--model", choices=["unet3d", "segresnet"], default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    return parser


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = _build_arg_parser().parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    if args.batch_size is not None:
        cfg["training"]["batch_size"] = args.batch_size
    if args.lr is not None:
        cfg["training"]["learning_rate"] = args.lr

    train(cfg, model_override=args.model, epochs_override=args.epochs)


if __name__ == "__main__":
    main()
