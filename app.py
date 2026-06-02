"""
GlioVision Streamlit web interface.

Upload a NIfTI volume, select a slice, and inspect AI segmentation vs ground truth.
Requires a trained checkpoint at outputs/checkpoints/best_model.pth.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import io
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np
import streamlit as st
import torch
import yaml
from monai.inferers import sliding_window_inference
from monai import transforms as T

from src.models.model import build_model, load_checkpoint
from src.visualization.postprocess import (
    build_overlay,
    dice_2d,
    extract_slice,
    _normalize_slice,
)

CONFIG_PATH = Path("configs/config.yaml")
DEFAULT_CHECKPOINT = Path("outputs/checkpoints/best_model.pth")
MODALITY_LABELS = ["T1", "T1ce", "T2", "FLAIR"]
ORIENTATION_AXES = {"Axial": 0, "Coronal": 1, "Sagittal": 2}

# ─── Page config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="GlioVision",
    page_icon="🧠",
    layout="wide",
)
st.title("🧠 GlioVision — Brain Tumor Segmentation")
st.caption(
    "Research tool only — not approved for clinical use. "
    "Always review AI predictions with a qualified neuroradiologist."
)


# ─── Config & model loading (cached) ─────────────────────────────────────────

@st.cache_resource(show_spinner="Loading model...")
def _load_model_cached(checkpoint_path: str, cfg_path: str):
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg).to(device)
    load_checkpoint(model, checkpoint_path)
    model.eval()
    return model, cfg, device


@st.cache_data(show_spinner="Running inference...")
def _run_inference(volume_bytes: bytes, checkpoint_path: str, cfg_path: str) -> np.ndarray:
    model, cfg, device = _load_model_cached(checkpoint_path, cfg_path)

    # Write bytes to a temp file so nibabel can read it
    with tempfile.NamedTemporaryFile(suffix=".nii.gz", delete=False) as tmp:
        tmp.write(volume_bytes)
        tmp_path = tmp.name

    nii = nib.load(tmp_path)
    volume = nii.get_fdata().astype(np.float32)  # (D, H, W) or (D, H, W, C)

    # Handle single-modality upload: broadcast to 4 channels
    if volume.ndim == 3:
        volume = np.stack([volume] * 4, axis=-1)
    # Shape: (D, H, W, 4) → (1, 4, D, H, W)
    tensor = torch.from_numpy(volume).permute(3, 0, 1, 2).unsqueeze(0).to(device)

    roi_size = cfg["training"]["roi_size"]
    sw_batch = cfg["inference"]["sw_batch_size"]
    overlap = cfg["inference"]["overlap"]

    with torch.no_grad():
        logits = sliding_window_inference(
            inputs=tensor,
            roi_size=roi_size,
            sw_batch_size=sw_batch,
            predictor=model,
            overlap=overlap,
            mode=cfg["inference"]["mode"],
        )
    pred = (torch.sigmoid(logits) > 0.5).cpu().numpy()[0]  # (3, D, H, W)
    return pred


# ─── Sidebar controls ─────────────────────────────────────────────────────────

with st.sidebar:
    st.header("Model")
    checkpoint_path = st.text_input(
        "Checkpoint path", value=str(DEFAULT_CHECKPOINT)
    )

    st.header("Upload volumes")
    mri_file = st.file_uploader(
        "MRI volume (.nii.gz)", type=["gz"], key="mri"
    )
    gt_file = st.file_uploader(
        "Ground-truth segmentation (.nii.gz) — optional",
        type=["gz"],
        key="gt",
    )

    st.header("View controls")
    orientation = st.radio("Orientation", list(ORIENTATION_AXES.keys()))
    axis = ORIENTATION_AXES[orientation]

    st.header("Overlay")
    alpha = st.slider("Overlay opacity", 0.1, 0.8, 0.4, 0.05)


# ─── Main panel ───────────────────────────────────────────────────────────────

if mri_file is None:
    st.info("Upload a NIfTI MRI volume in the sidebar to get started.")
    st.stop()

mri_bytes = mri_file.read()

# Load MRI for display
with tempfile.NamedTemporaryFile(suffix=".nii.gz", delete=False) as tmp:
    tmp.write(mri_bytes)
    tmp_path = tmp.name

nii = nib.load(tmp_path)
mri_volume = nii.get_fdata().astype(np.float32)
if mri_volume.ndim == 4:
    # Use T1ce channel (index 1) as display background
    display_volume = mri_volume[..., 1]
else:
    display_volume = mri_volume

D, H, W = display_volume.shape
axis_sizes = [D, H, W]
max_slice = axis_sizes[axis] - 1

slice_index = st.slider(
    f"{orientation} slice",
    min_value=0,
    max_value=max_slice,
    value=max_slice // 2,
)

# Inference
with st.spinner("Running model inference..."):
    try:
        pred_volume = _run_inference(mri_bytes, checkpoint_path, str(CONFIG_PATH))
        inference_ok = True
    except Exception as exc:
        st.warning(f"Inference failed: {exc}. Check that the checkpoint exists.")
        inference_ok = False

# Ground truth
gt_volume = None
if gt_file is not None:
    with tempfile.NamedTemporaryFile(suffix=".nii.gz", delete=False) as tmp:
        tmp.write(gt_file.read())
        gt_nii = nib.load(tmp.name)
        raw_gt = gt_nii.get_fdata().astype(np.int32)
    # Convert BraTS labels {0,1,2,4} to binary WT mask
    gt_volume = (raw_gt > 0).astype(np.uint8)

# ─── Display columns ──────────────────────────────────────────────────────────

col_raw, col_pred, col_overlay = st.columns(3)

mri_slice = extract_slice(display_volume, axis, slice_index)
gray_img = _normalize_slice(mri_slice)

with col_raw:
    st.subheader("MRI (T1ce)")
    st.image(gray_img, use_column_width=True, clamp=True)

with col_pred:
    st.subheader("AI Prediction (WT)")
    if inference_ok:
        # WT channel = index 1 in [TC, WT, ET]
        pred_wt = extract_slice(pred_volume[1], axis, slice_index)
        overlay_pred = build_overlay(
            mri_slice=mri_slice,
            pred_mask=pred_wt,
            gt_mask=pred_wt,  # no GT — show prediction as TP
            alpha=alpha,
            tp_color=(0, 200, 0),
        )
        st.image(overlay_pred, use_column_width=True)
    else:
        st.image(gray_img, use_column_width=True, clamp=True)

with col_overlay:
    st.subheader("FP / FN Overlay")
    if inference_ok and gt_volume is not None:
        pred_wt_slice = extract_slice(pred_volume[1], axis, slice_index)
        gt_wt_slice = extract_slice(gt_volume, axis, slice_index)
        overlay = build_overlay(
            mri_slice=mri_slice,
            pred_mask=pred_wt_slice,
            gt_mask=gt_wt_slice,
            alpha=alpha,
        )
        st.image(overlay, use_column_width=True)
        slice_dice = dice_2d(pred_wt_slice, gt_wt_slice)
        st.metric("Slice Dice (WT)", f"{slice_dice:.4f}")
    elif gt_volume is None:
        st.info("Upload a ground-truth segmentation to see FP/FN overlay.")
    else:
        st.image(gray_img, use_column_width=True, clamp=True)

# ─── Legend ──────────────────────────────────────────────────────────────────

if inference_ok and gt_volume is not None:
    st.divider()
    legend_cols = st.columns(3)
    with legend_cols[0]:
        st.markdown("🟢 **True Positive** — AI and radiologist agree: tumor")
    with legend_cols[1]:
        st.markdown("🔴 **False Positive** — AI predicts tumor; radiologist does not")
    with legend_cols[2]:
        st.markdown("🔵 **False Negative** — Radiologist annotated tumor; AI missed it")

# ─── Export ──────────────────────────────────────────────────────────────────

if inference_ok:
    st.divider()
    st.subheader("Export prediction")
    if st.button("Download prediction as NIfTI"):
        pred_np = pred_volume.astype(np.uint8)  # (3, D, H, W)
        # Collapse to WT binary for export
        export = pred_np[1]  # WT channel
        out_nii = nib.Nifti1Image(export, affine=nii.affine)
        buf = io.BytesIO()
        out_nii.to_file(buf)
        st.download_button(
            label="Download prediction_wt.nii.gz",
            data=buf.getvalue(),
            file_name="prediction_wt.nii.gz",
            mime="application/gzip",
        )
