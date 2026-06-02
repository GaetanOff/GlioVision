"""
Visualization utilities for GlioVision.

Generates false-positive / false-negative overlay images for a given slice,
comparing the AI segmentation prediction against the neuroradiologist ground truth.

Overlay color convention (see SDD §8.1):
    True Positive (TP)  — green  [0, 255, 0]
    False Positive (FP) — red    [255, 0, 0]   AI predicted tumor, radiologist did not
    False Negative (FN) — blue   [0, 0, 255]   radiologist annotated, AI missed
"""

from __future__ import annotations

import numpy as np


def _normalize_slice(arr: np.ndarray) -> np.ndarray:
    """Map a 2D float array to [0, 255] uint8."""
    mn, mx = arr.min(), arr.max()
    if mx == mn:
        return np.zeros_like(arr, dtype=np.uint8)
    return ((arr - mn) / (mx - mn) * 255).astype(np.uint8)


def extract_slice(
    volume: np.ndarray,
    axis: int,
    index: int,
) -> np.ndarray:
    """Return a 2D slice from a 3D volume along the given axis."""
    if axis == 0:
        return volume[index, :, :]
    if axis == 1:
        return volume[:, index, :]
    return volume[:, :, index]


def build_overlay(
    mri_slice: np.ndarray,
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    alpha: float = 0.4,
    fp_color: tuple[int, int, int] = (255, 0, 0),
    fn_color: tuple[int, int, int] = (0, 0, 255),
    tp_color: tuple[int, int, int] = (0, 255, 0),
) -> np.ndarray:
    """
    Produce an RGBA overlay for a single 2D slice.

    Args:
        mri_slice: (H, W) float array — raw MRI intensity values.
        pred_mask: (H, W) bool/int array — AI prediction mask (1 = tumor).
        gt_mask:   (H, W) bool/int array — ground-truth mask (1 = tumor, READ-ONLY).
        alpha:     Overlay transparency.

    Returns:
        (H, W, 3) uint8 RGB image with FP/FN/TP overlays composited over grayscale MRI.
    """
    gray = _normalize_slice(mri_slice)
    rgb = np.stack([gray, gray, gray], axis=-1).astype(np.float32)

    pred_b = pred_mask.astype(bool)
    gt_b = gt_mask.astype(bool)

    tp_mask = pred_b & gt_b
    fp_mask = pred_b & ~gt_b
    fn_mask = ~pred_b & gt_b

    def _blend(mask: np.ndarray, color: tuple[int, int, int]) -> None:
        for ch, c in enumerate(color):
            rgb[mask, ch] = rgb[mask, ch] * (1 - alpha) + c * alpha

    _blend(tp_mask, tp_color)
    _blend(fp_mask, fp_color)
    _blend(fn_mask, fn_color)

    return rgb.clip(0, 255).astype(np.uint8)


def dice_2d(pred: np.ndarray, gt: np.ndarray) -> float:
    """Compute Dice coefficient for a single 2D slice."""
    pred_b = pred.astype(bool)
    gt_b = gt.astype(bool)
    intersection = (pred_b & gt_b).sum()
    union = pred_b.sum() + gt_b.sum()
    if union == 0:
        return 1.0  # both empty — perfect agreement
    return float(2 * intersection / union)


def generate_all_views(
    mri_volume: np.ndarray,
    pred_volume: np.ndarray,
    gt_volume: np.ndarray,
    slice_indices: dict[str, int] | None = None,
    alpha: float = 0.4,
) -> dict[str, np.ndarray]:
    """
    Generate overlay images for axial, coronal, and sagittal views.

    Args:
        mri_volume:   (D, H, W) float array.
        pred_volume:  (D, H, W) binary prediction.
        gt_volume:    (D, H, W) binary ground truth (READ-ONLY).
        slice_indices: Dict mapping orientation name to slice index.
                       Defaults to the middle slice of each axis.

    Returns:
        Dict with keys "axial", "coronal", "sagittal", each mapping to (H, W, 3) uint8.
    """
    D, H, W = mri_volume.shape
    defaults = {
        "axial": D // 2,
        "coronal": H // 2,
        "sagittal": W // 2,
    }
    axes = {"axial": 0, "coronal": 1, "sagittal": 2}
    idx = {**defaults, **(slice_indices or {})}

    results: dict[str, np.ndarray] = {}
    for orientation, axis in axes.items():
        i = idx[orientation]
        results[orientation] = build_overlay(
            mri_slice=extract_slice(mri_volume, axis, i),
            pred_mask=extract_slice(pred_volume, axis, i),
            gt_mask=extract_slice(gt_volume, axis, i),
            alpha=alpha,
        )
    return results
