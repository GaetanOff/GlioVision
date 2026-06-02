# ADR-001: Core Architecture Decisions for GlioVision

**Date**: 2026-06-02
**Status**: Accepted

## Context

We need to build a 3D brain tumor segmentation pipeline for MRI data. The system must handle volumetric NIfTI files, train a segmentation model, and expose predictions via a web interface for clinical audit.

## Options Evaluated

### Model Architecture

| Option | Dice (reported) | Params | VRAM (BS=2, 128³) | Notes |
|---|---|---|---|---|
| 3D U-Net | ~0.88 WT | 19 M | ~10 GB | Well-established, interpretable |
| SegResNet | ~0.90 WT | 4.7 M | ~8 GB | Efficient, BraTS 2018 winner |
| Transformer (SwinUNETR) | ~0.92 WT | 62 M | >16 GB | SOTA but requires A100-class GPU |

### Framework

| Option | Justification |
|---|---|
| PyTorch + MONAI | Purpose-built for medical imaging; sliding-window, NIfTI IO, medical transforms |
| TensorFlow + custom | Inferior medical imaging ecosystem |
| JAX | Immature medical tooling |

### Web Interface

| Option | Justification |
|---|---|
| Streamlit | Zero-JS deployment, natively handles file uploads and sliders, Python-native |
| Gradio | Similar but less control over layout |
| FastAPI + React | Overkill for a research visualization tool |

## Decision

- **Primary backbone**: 3D U-Net (MONAI implementation) — best balance of interpretability and VRAM budget.
- **Alternative backbone**: SegResNet — recommended when VRAM < 10 GB.
- **Framework**: PyTorch 2.2 + MONAI 1.3.
- **Web interface**: Streamlit.
- **Loss**: DiceCE Loss — directly optimizes Dice, the primary evaluation metric.

## Consequences

- Consumer GPUs (8–12 GB) can train with `roi_size=[128,128,128]` and `batch_size=2`.
- Sliding-window inference handles full 240×240×155 volumes without cropping.
- SegResNet path is maintained in `model.py` for easy switching via `configs/config.yaml`.

## Spec References

- [SDD §5 Model Design](../sdd.md#5-model-design)
- [SDD §4.4 Training Augmentations](../sdd.md#44-training-augmentations-applied-to-image--label-jointly)
