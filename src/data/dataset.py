"""
BraTS 2021 PyTorch Dataset and DataLoader factory.

Ground-truth immutability contract:
- The segmentation key ("seg") is excluded from all intensity transforms.
- Spatial transforms are applied jointly to all keys (image + seg) via MONAI.
- The seg key receives only ConvertToMultiChannel and spatial transforms — never
  intensity normalization or intensity augmentation.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Literal

import torch
from monai import transforms as T
from monai.data import CacheDataset, DataLoader

logger = logging.getLogger(__name__)

Split = Literal["train", "val", "test"]
IMAGE_KEYS = ["flair", "t1", "t1ce", "t2"]
ALL_KEYS = IMAGE_KEYS + ["seg"]


def _load_splits(splits_file: Path) -> dict[str, list[dict]]:
    with open(splits_file) as f:
        return json.load(f)


def _base_transforms() -> list[T.Transform]:
    """Transforms applied to every split (load, convert labels, crop, normalize)."""
    return [
        T.LoadImaged(keys=ALL_KEYS, image_only=False),
        T.EnsureChannelFirstd(keys=ALL_KEYS),
        T.ConvertToMultiChannelBasedOnBratsClassesd(keys="seg"),
        T.CropForegroundd(keys=ALL_KEYS, source_key="t1ce"),
        T.NormalizeIntensityd(keys=IMAGE_KEYS, nonzero=True, channel_wise=True),
        T.EnsureTyped(keys=ALL_KEYS, dtype=torch.float32),
    ]


def _train_augmentations(cfg: dict) -> list[T.Transform]:
    aug = cfg["augmentation"]
    roi = cfg["training"]["roi_size"]
    return [
        T.RandSpatialCropd(keys=ALL_KEYS, roi_size=roi, random_size=False),
        T.RandFlipd(keys=ALL_KEYS, prob=aug["flip_prob"], spatial_axis=0),
        T.RandFlipd(keys=ALL_KEYS, prob=aug["flip_prob"], spatial_axis=1),
        T.RandFlipd(keys=ALL_KEYS, prob=aug["flip_prob"], spatial_axis=2),
        T.RandRotate90d(keys=ALL_KEYS, prob=aug["rotate90_prob"], max_k=3),
        T.RandScaleIntensityd(
            keys=IMAGE_KEYS,
            factors=aug["scale_intensity_factor"],
            prob=aug["scale_intensity_prob"],
        ),
        T.RandShiftIntensityd(
            keys=IMAGE_KEYS,
            offsets=aug["shift_intensity_offset"],
            prob=aug["shift_intensity_prob"],
        ),
    ]


def _val_spatial_crop(cfg: dict) -> list[T.Transform]:
    roi = cfg["training"]["roi_size"]
    return [T.CenterSpatialCropd(keys=ALL_KEYS, roi_size=roi)]


def build_transform(split: Split, cfg: dict) -> T.Compose:
    transforms = _base_transforms()
    if split == "train":
        transforms.extend(_train_augmentations(cfg))
    else:
        transforms.extend(_val_spatial_crop(cfg))
    return T.Compose(transforms)


def _remap_keys(records: list[dict]) -> list[dict]:
    """Map subject_id-keyed records to modality-keyed dicts expected by MONAI."""
    return [
        {
            "flair": r["flair"],
            "t1": r["t1"],
            "t1ce": r["t1ce"],
            "t2": r["t2"],
            "seg": r["seg"],
            "subject_id": r["subject_id"],
        }
        for r in records
    ]


def build_dataloader(split: Split, cfg: dict) -> DataLoader:
    splits_file = Path(cfg["data"]["splits_file"])
    if not splits_file.exists():
        raise FileNotFoundError(
            f"Splits file not found: {splits_file}. Run preprocess.py first."
        )

    all_splits = _load_splits(splits_file)
    records = _remap_keys(all_splits[split])
    logger.info("Split '%s': %d subjects.", split, len(records))

    transform = build_transform(split, cfg)
    dataset = CacheDataset(
        data=records,
        transform=transform,
        cache_rate=1.0 if split != "train" else 0.0,
        num_workers=cfg["training"]["num_workers"],
    )

    return DataLoader(
        dataset,
        batch_size=cfg["training"]["batch_size"] if split == "train" else 1,
        shuffle=(split == "train"),
        num_workers=cfg["training"]["num_workers"],
        pin_memory=cfg["training"].get("pin_memory", True),
    )
