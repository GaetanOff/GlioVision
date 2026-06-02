"""
3D segmentation model definitions for GlioVision.

Available backbones:
- unet3d: MONAI UNet with 3D convolutions (~19 M params)
- segresnet: MONAI SegResNet (~4.7 M params, more VRAM-efficient)

Both output logits of shape (B, out_channels, D, H, W).
The caller is responsible for applying softmax and deriving ET/TC/WT masks.
"""

from __future__ import annotations

import logging

import torch
import torch.nn as nn
from monai.networks.nets import SegResNet, UNet

logger = logging.getLogger(__name__)

SUPPORTED_MODELS = ("unet3d", "segresnet")


class ShapeContractError(ValueError):
    pass


def _build_unet3d(in_channels: int, out_channels: int) -> nn.Module:
    return UNet(
        spatial_dims=3,
        in_channels=in_channels,
        out_channels=out_channels,
        channels=(32, 64, 128, 256, 320),
        strides=(2, 2, 2, 2),
        num_res_units=2,
        norm="BATCH",
        dropout=0.1,
    )


def _build_segresnet(in_channels: int, out_channels: int) -> nn.Module:
    return SegResNet(
        blocks_down=(1, 2, 2, 4),
        blocks_up=(1, 1, 1),
        init_filters=16,
        in_channels=in_channels,
        out_channels=out_channels,
        dropout_prob=0.2,
    )


def build_model(cfg: dict) -> nn.Module:
    name = cfg["model"]["name"]
    in_channels = cfg["model"]["in_channels"]
    out_channels = cfg["model"]["out_channels"]

    if name not in SUPPORTED_MODELS:
        raise ValueError(
            f"Unknown model '{name}'. Supported: {SUPPORTED_MODELS}"
        )

    if name == "unet3d":
        model = _build_unet3d(in_channels, out_channels)
    else:
        model = _build_segresnet(in_channels, out_channels)

    param_count = sum(p.numel() for p in model.parameters())
    logger.info("Built %s — %.1f M parameters.", name, param_count / 1e6)
    return model


def load_checkpoint(model: nn.Module, checkpoint_path: str) -> dict:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    logger.info(
        "Loaded checkpoint from %s (epoch %d, best Dice %.4f).",
        checkpoint_path,
        checkpoint.get("epoch", -1),
        checkpoint.get("best_dice", float("nan")),
    )
    return checkpoint


def stack_image_channels(batch: dict) -> torch.Tensor:
    """Concatenate four MRI modality tensors into a single (B, 4, D, H, W) input tensor."""
    return torch.cat(
        [batch["flair"], batch["t1"], batch["t1ce"], batch["t2"]],
        dim=1,
    )
