# Software Design Document — GlioVision

**Version**: 1.0.0
**Date**: 2026-06-02
**Author**: GlioVision Engineering Team
**Status**: Approved

---

## Table of Contents

1. [Introduction](#1-introduction)
2. [System Overview](#2-system-overview)
3. [Architecture](#3-architecture)
4. [Data Management](#4-data-management)
5. [Model Design](#5-model-design)
6. [Training Pipeline](#6-training-pipeline)
7. [Evaluation & Medical Metrics](#7-evaluation--medical-metrics)
8. [Visualization & Interface](#8-visualization--interface)
9. [Observability](#9-observability)
10. [Security & Compliance](#10-security--compliance)
11. [Performance Requirements](#11-performance-requirements)
12. [Error Handling](#12-error-handling)
13. [Testing Strategy](#13-testing-strategy)
14. [Deployment](#14-deployment)
15. [Open Questions & Risks](#15-open-questions--risks)

---

## 1. Introduction

### 1.1 Purpose

This document formally specifies the design of **GlioVision**, an open-source system for automatic 3D volumetric segmentation of brain tumors (gliomas) from multi-modal MRI scans. It serves as the single source of truth for all architectural decisions and is referenced by all conformance tests and implementation tasks.

### 1.2 Scope

GlioVision covers:
- Automated acquisition and preprocessing of the BraTS 2021 dataset.
- Training and evaluation of 3D deep learning segmentation models (3D U-Net, SegResNet).
- Post-processing and visualization tools to compare AI predictions against clinician-validated ground-truth masks.
- A web interface for interactive slice-level inspection.

Out of scope:
- Integration with clinical PACS/DICOM systems.
- Regulatory submission or CE/FDA marking.
- Inference on DICOM data (NIfTI only in v1.0).

### 1.3 Definitions

| Term | Definition |
|---|---|
| **ET** | Enhancing Tumor — gadolinium-enhancing region (label 4 in BraTS) |
| **TC** | Tumor Core — ET + NCR/NET (labels 1 + 4) |
| **WT** | Whole Tumor — all tumor sub-regions (labels 1 + 2 + 4) |
| **NIfTI** | Neuroimaging Informatics Technology Initiative — standard 3D medical image format |
| **Dice Score** | Spatial overlap metric: `2|A∩B| / (|A| + |B|)` |
| **HD95** | 95th-percentile Hausdorff distance in millimetres |
| **ROI** | Region of Interest — cropped sub-volume used during training |
| **SW inference** | Sliding-window inference over full 3D volume |
| **Ground truth** | Neuroradiologist-validated segmentation masks — never modified by the pipeline |

### 1.4 References

- BraTS 2021 Challenge: https://www.synapse.org/#!Synapse:syn27046444
- MONAI Framework: https://monai.io/
- 3D U-Net: Çiçek et al., 2016
- SegResNet: Myronenko, 2018 (NVIDIA)
- BraTS Evaluation Protocol: Menze et al., 2015

---

## 2. System Overview

### 2.1 Context Diagram

```
┌─────────────────────────────────────────────────────────────────┐
│                         GlioVision System                        │
│                                                                  │
│  ┌──────────┐    ┌──────────────┐    ┌────────────────────────┐ │
│  │  BraTS   │───▶│  Data Layer  │───▶│     Model Layer        │ │
│  │  Dataset │    │  (preprocess)│    │  (train / infer)       │ │
│  └──────────┘    └──────────────┘    └────────────┬───────────┘ │
│                                                   │             │
│  ┌──────────────────────────────────────────────┐ │             │
│  │  Evaluation Layer                            │◀┘             │
│  │  Dice Score · HD95 · Sensitivity · Specificity│              │
│  └──────────────────────────────────────────────┘              │
│                         │                                        │
│  ┌──────────────────────▼───────────────────────┐              │
│  │  Visualization / Web Interface (Streamlit)   │              │
│  │  FP/FN overlay · Slice navigator · Metrics   │              │
│  └──────────────────────────────────────────────┘              │
└─────────────────────────────────────────────────────────────────┘
```

### 2.2 User Personas

| Persona | Interaction |
|---|---|
| **ML Researcher** | Trains and evaluates models via CLI; monitors TensorBoard |
| **Neuroradiologist** | Uploads NIfTI files to the web UI; audits FP/FN overlays |
| **Clinical Engineer** | Integrates GlioVision into a research PACS for batch inference |

### 2.3 Key Constraints

1. **Ground-truth immutability**: Clinical segmentation masks are treated as read-only constants. The pipeline must never overwrite, augment, or modify them outside of in-memory transforms during training.
2. **3D volumetric integrity**: All spatial augmentations must be applied consistently across all four MRI modalities and their corresponding segmentation mask simultaneously.
3. **Reproducibility**: A fixed random seed must propagate through data splitting, augmentation, and weight initialization so experiments are exactly reproducible.
4. **GPU memory**: Full 240×240×155 volumes at float32 exceed 16 GB. The pipeline must support patch-based training (ROI 128³) and sliding-window inference.

---

## 3. Architecture

### 3.1 Module Breakdown

| Module | Path | Responsibility |
|---|---|---|
| Dataset Acquisition | `src/data/download_brats.py` | Download and verify BraTS archive |
| Preprocessing | `src/data/preprocess.py` | Load NIfTI, normalize, split |
| Dataset/DataLoader | `src/data/dataset.py` | PyTorch Dataset, MONAI transforms |
| Model | `src/models/model.py` | 3D U-Net and SegResNet definitions |
| Training | `src/training/train.py` | Training loop, checkpointing, logging |
| Evaluation | `src/evaluation/evaluate.py` | Inference + metric computation |
| Visualization | `src/visualization/postprocess.py` | Overlay generation |
| Web Interface | `app.py` | Streamlit application |

### 3.2 Data Flow

```
BraTS .nii.gz files
        │
        ▼
download_brats.py  ──▶  data/raw/<subject_id>/
        │
        ▼
preprocess.py      ──▶  data/processed/<subject_id>/  (cropped, normalized)
        │
        ▼
dataset.py         ──▶  BraTSDataset (torch.utils.data.Dataset)
        │                 · LoadImaged (NIfTI → numpy)
        │                 · ConvertToMultiChannelBasedOnBratsClassesd
        │                 · CropForegroundd
        │                 · RandSpatialCropd (128³ patches)
        │                 · NormalizeIntensityd (z-score, per-channel)
        │                 · RandFlipd, RandRotate90d (train only)
        ▼
train.py           ──▶  DiceCELoss + Adam → outputs/best_model.pth
        │
        ▼
evaluate.py        ──▶  Sliding-window inference → metrics.csv
        │
        ▼
postprocess.py     ──▶  Overlay images (FP in red, FN in blue)
        │
        ▼
app.py             ──▶  Streamlit UI (http://localhost:8501)
```

### 3.3 Dependency Graph

```
app.py
  └── evaluate.py
        └── model.py
        └── dataset.py
              └── preprocess.py
                    └── download_brats.py
```

---

## 4. Data Management

### 4.1 BraTS 2021 Dataset

**Structure** (per subject):
```
BraTS2021_<id>/
├── BraTS2021_<id>_flair.nii.gz
├── BraTS2021_<id>_t1.nii.gz
├── BraTS2021_<id>_t1ce.nii.gz
├── BraTS2021_<id>_t2.nii.gz
└── BraTS2021_<id>_seg.nii.gz   ← ground truth (READ-ONLY)
```

**Label encoding**:
- 0 = Background
- 1 = NCR/NET (Necrotic core)
- 2 = Edema
- 4 = Enhancing Tumor (label 3 is not used in BraTS)

**Derived regions** (computed at load time, not stored):
- TC = labels {1, 4}
- WT = labels {1, 2, 4}
- ET = label {4}

### 4.2 Train / Validation / Test Split

Stratified random split with fixed seed 42:

| Split | Ratio | Count (approx.) |
|---|---|---|
| Train | 80% | 1,001 |
| Validation | 10% | 125 |
| Test | 10% | 125 |

Split indices are stored in `data/splits.json` after first run to ensure reproducibility across restarts.

### 4.3 Preprocessing Steps

All steps applied in-memory via MONAI transforms (except normalization statistics which are computed and cached):

1. **Load**: `LoadImaged` — read NIfTI volumes as numpy arrays, preserve affine/header.
2. **Label conversion**: `ConvertToMultiChannelBasedOnBratsClassesd` — binarize to ET/TC/WT.
3. **Foreground crop**: `CropForegroundd` on source key `image` — removes empty border slices.
4. **Intensity normalization**: `NormalizeIntensityd` — z-score normalization per modality channel (mean/std computed on non-zero voxels only, to exclude background skull-stripped zeros).
5. **Spatial padding**: `SpatialPadd` to `[240, 240, 155]` minimum size.

### 4.4 Training Augmentations (applied to image + label jointly)

| Transform | Parameters | Purpose |
|---|---|---|
| `RandSpatialCropd` | ROI `[128, 128, 128]` | Patch extraction |
| `RandFlipd` | p=0.5, all three axes | Spatial invariance |
| `RandRotate90d` | p=0.5 | Orientation invariance |
| `RandScaleIntensityd` | factors ±0.1, p=0.1 | Intensity variability |
| `RandShiftIntensityd` | offsets ±0.1, p=0.1 | Scanner variability |

**Critical invariant**: Every spatial transform uses the same random state for `image` and `label` keys, enforced by MONAI's `Randomizable` interface.

### 4.5 Ground-Truth Integrity Contract

- The `_seg.nii.gz` files are opened with `read_only=True` flag.
- No transform that modifies intensity is applied to the label key.
- The label key is excluded from all intensity-based augmentations (`NormalizeIntensityd`, `RandScaleIntensityd`, `RandShiftIntensityd`).
- The pipeline raises a `GroundTruthViolationError` if any operation attempts to write back to the original NIfTI file path.

---

## 5. Model Design

### 5.1 3D U-Net

Standard encoder–decoder with skip connections extended to 3D convolutions.

```
Input: (B, 4, 128, 128, 128)   [4 modalities]
  └─ Encoder
       ├─ Block 1: Conv3d(4→32) + BN + ReLU ×2  →  (B, 32, 128, 128, 128)
       ├─ MaxPool3d(2)                            →  (B, 32, 64, 64, 64)
       ├─ Block 2: Conv3d(32→64) ×2              →  (B, 64, 64, 64, 64)
       ├─ MaxPool3d(2)                            →  (B, 64, 32, 32, 32)
       ├─ Block 3: Conv3d(64→128) ×2             →  (B, 128, 32, 32, 32)
       ├─ MaxPool3d(2)                            →  (B, 128, 16, 16, 16)
       └─ Bottleneck: Conv3d(128→256) ×2         →  (B, 256, 16, 16, 16)
  └─ Decoder (with skip connections)
       ├─ UpConv(256→128) + Concat + Conv ×2    →  (B, 128, 32, 32, 32)
       ├─ UpConv(128→64)  + Concat + Conv ×2    →  (B, 64, 64, 64, 64)
       ├─ UpConv(64→32)   + Concat + Conv ×2    →  (B, 32, 128, 128, 128)
       └─ Conv3d(32→4, 1×1)                      →  (B, 4, 128, 128, 128)
Output: (B, 4, 128, 128, 128)  [background + ET + TC + WT logits]
```

Parameter count: ~19 M.

### 5.2 SegResNet (alternative backbone)

NVIDIA's SegResNet with residual blocks and variational autoencoder regularization branch (regularization branch disabled during inference).

- Input: `(B, 4, 128, 128, 128)`
- Output: `(B, 4, 128, 128, 128)`
- Parameter count: ~4.7 M (more efficient per parameter than U-Net)

### 5.3 Loss Function

**DiceCE Loss** — weighted combination of:
- Dice Loss: `1 - Dice Score` (handles class imbalance, directly optimizes the primary metric)
- Cross-Entropy Loss: ensures per-voxel gradient signal even in early epochs

```
L = λ_dice × DiceLoss + λ_ce × CrossEntropyLoss
λ_dice = 1.0, λ_ce = 1.0 (default)
```

Applied independently to ET, TC, WT channels; averaged across channels.

### 5.4 Sliding-Window Inference

Full volumes (240×240×155) are too large for GPU inference. GlioVision uses MONAI's `sliding_window_inference` with:
- `roi_size`: `[128, 128, 128]`
- `sw_batch_size`: 4 (number of windows processed simultaneously)
- `overlap`: 0.5 (50% overlap between adjacent windows)
- `mode`: `"gaussian"` (weighted blending at window boundaries)

---

## 6. Training Pipeline

### 6.1 Optimizer & Schedule

| Hyper-parameter | Value |
|---|---|
| Optimizer | Adam |
| Learning rate | 1e-4 |
| Weight decay | 1e-5 |
| LR scheduler | CosineAnnealingLR (T_max = epochs) |
| Epochs | 300 |
| Batch size | 2 (per GPU) |
| Gradient clipping | max_norm = 1.0 |

### 6.2 Checkpointing

- `best_model.pth`: saved when mean validation Dice (ET+TC+WT)/3 improves.
- `last_model.pth`: saved at end of every epoch.
- Checkpoint format: `{"epoch": int, "model_state_dict": ..., "optimizer_state_dict": ..., "best_dice": float}`

### 6.3 Logging

- TensorBoard: scalar loss (train/val), Dice per region (val), LR, GPU memory usage.
- Optional W&B integration via `--use-wandb` flag.
- Structured log format (JSON via Python `logging` + `structlog`).

### 6.4 Early Stopping

Patience: 50 epochs without improvement on mean validation Dice.

---

## 7. Evaluation & Medical Metrics

### 7.1 Dice Score

```
Dice(A, B) = 2 × |A ∩ B| / (|A| + |B|)
```

Computed for each tumor sub-region (ET, TC, WT) independently. Cases where both prediction and ground truth are empty (no tumor) score 1.0 (perfect agreement on absence).

### 7.2 Hausdorff Distance (95th percentile)

```
HD95(A, B) = max(
  percentile_95(d(a, B) for a in surface(A)),
  percentile_95(d(b, A) for b in surface(B))
)
```

Measured in millimetres using the voxel spacing stored in the NIfTI affine. Cases with empty prediction or empty ground truth are assigned a penalty of 374.0 mm (diagonal of the 240³ bounding box) to avoid undefined behavior.

### 7.3 Sensitivity & Specificity

- **Sensitivity** (recall): `TP / (TP + FN)` — fraction of tumor voxels correctly identified.
- **Specificity**: `TN / (TN + FP)` — fraction of non-tumor voxels correctly rejected.

### 7.4 Evaluation Protocol

Matches the BraTS challenge protocol exactly:
1. Apply softmax + argmax to model logits.
2. Map output labels back to BraTS convention (0, 1, 2, 4).
3. Derive ET, TC, WT binary masks from the predicted and ground-truth labels.
4. Compute per-case metrics.
5. Report mean ± std over all test cases.

### 7.5 Clinical Ground-Truth Dependency

Every metric computation is gated on the presence of a corresponding `_seg.nii.gz` file. The pipeline refuses to report metrics if the ground-truth file is missing, preventing silent evaluation against incorrect baselines.

---

## 8. Visualization & Interface

### 8.1 FP/FN Overlay

For each axial/coronal/sagittal slice:
- **True Positive (TP)**: green overlay
- **False Positive (FP)**: red overlay — AI predicted tumor, radiologist did not
- **False Negative (FN)**: blue overlay — radiologist annotated tumor, AI missed

Overlay opacity: 0.4 (configurable). Base image: T1ce modality (highest contrast for enhancing tumor).

### 8.2 Streamlit Interface Specification

| Component | Behaviour |
|---|---|
| File uploader | Accepts `.nii.gz`; validates shape and affine |
| Orientation selector | Radio: Axial / Coronal / Sagittal |
| Slice slider | Range: 0 → max slice index for selected orientation |
| View tabs | Tab 1: Raw MRI · Tab 2: Ground Truth · Tab 3: Prediction · Tab 4: Overlay |
| Metrics panel | Dice ET/TC/WT for the uploaded case (requires `_seg.nii.gz` sidecar) |
| Download button | Export prediction as `.nii.gz` |

### 8.3 Performance Requirement

Inference on a single case (240×240×155, 4 channels) must complete in **< 60 seconds** on a GPU with ≥ 8 GB VRAM.

---

## 9. Observability

### 9.1 Structured Logging Schema

All log records follow this JSON shape:

```json
{
  "timestamp": "2026-06-02T10:00:00Z",
  "level": "INFO",
  "module": "train",
  "epoch": 42,
  "step": 1234,
  "loss": 0.312,
  "dice_et": 0.74,
  "dice_tc": 0.81,
  "dice_wt": 0.88,
  "correlation_id": "abc123"
}
```

### 9.2 Metrics (RED method for training)

| Metric | Type | Description |
|---|---|---|
| `training.loss` | Gauge | Per-step training loss |
| `validation.dice_et` | Gauge | Validation Dice on ET |
| `validation.dice_tc` | Gauge | Validation Dice on TC |
| `validation.dice_wt` | Gauge | Validation Dice on WT |
| `training.epoch_duration_s` | Histogram | Seconds per epoch |
| `inference.case_duration_s` | Histogram | Seconds per case |

---

## 10. Security & Compliance

### 10.1 Data Privacy

- BraTS 2021 data is **de-identified** by the challenge organizers. No PII is present.
- The pipeline never sends patient data to external services.
- The Streamlit interface binds to `localhost` by default; it must not be exposed to untrusted networks without authentication.

### 10.2 Model Artifact Security

- Checkpoints must not include the training data or patient identifiers.
- Downloaded dataset archives are verified against their SHA-256 checksum before extraction.

### 10.3 Disclaimer

GlioVision is a **research tool** and is **not** approved for clinical use. All output must be reviewed by qualified medical professionals before informing any clinical decision.

---

## 11. Performance Requirements

| Requirement | Target | Measurement |
|---|---|---|
| Training throughput | ≥ 4 patches/second (GPU) | TensorBoard `training/patches_per_sec` |
| Validation inference per case | ≤ 60 s on RTX 3080 | `evaluate.py` wall-clock |
| Web interface response | ≤ 5 s for slice render | Streamlit profiler |
| Memory (training, BS=2) | ≤ 12 GB VRAM | `nvidia-smi` |

---

## 12. Error Handling

| Error Condition | Handling |
|---|---|
| Missing modality file | Raise `DataIntegrityError` with missing file path; abort case |
| Mismatched NIfTI shape | Raise `ShapeMismatchError`; skip case; log warning |
| CUDA out-of-memory | Catch `RuntimeError`; log; suggest reducing `roi_size` or `sw_batch_size` |
| Missing ground-truth file | Raise `GroundTruthMissingError` in evaluation mode; in inference-only mode, skip metric computation |
| Kaggle API failure | Raise `DataDownloadError` with instructions for manual download |
| Corrupted archive | SHA-256 mismatch → raise `ChecksumError` |

All exceptions are logged at ERROR level with full stack trace and a `correlation_id`.

---

## 13. Testing Strategy

Following the SDD testing pyramid:

| Layer | Tool | Coverage Target |
|---|---|---|
| Conformance (40%) | `pytest` + custom spec fixtures | All data contracts |
| Unit (30%) | `pytest` | Business logic, metrics |
| Integration (20%) | `pytest` with synthetic NIfTI | Full pipeline on small volumes |
| E2E (10%) | Manual + Streamlit test client | Critical UI flows |

### 13.1 Key Test Cases

- `test_dice_perfect_overlap`: Dice = 1.0 when prediction equals ground truth.
- `test_dice_no_overlap`: Dice = 0.0 when prediction and ground truth are disjoint.
- `test_dice_empty_both`: Dice = 1.0 when both are empty (no tumor).
- `test_hausdorff_surface`: HD95 equals voxel spacing for single-voxel offset.
- `test_label_transform`: ConvertToMultiChannel produces correct ET/TC/WT masks.
- `test_ground_truth_immutability`: Modifying the label tensor in-memory does not write back to disk.
- `test_augmentation_consistency`: Flipping applies identically to image and label.
- `test_shape_contract`: Model output shape matches `(B, 4, 128, 128, 128)` for all model variants.

---

## 14. Deployment

### 14.1 Local (Research)

```bash
python src/training/train.py --config configs/config.yaml
```

### 14.2 Docker

Single container; GPU pass-through via `--gpus all`. See [Dockerfile](../Dockerfile).

### 14.3 CI Pipeline

```
install deps
  → spec lint (not applicable — Python project)
  → type check (mypy --strict)
  → unit tests (pytest tests/unit)
  → integration tests (pytest tests/integration)
  → build Docker image
```

---

## 15. Open Questions & Risks

| ID | Question / Risk | Mitigation |
|---|---|---|
| R1 | BraTS 2021 Kaggle access may require manual agreement | Document manual download fallback |
| R2 | Consumer GPU (8 GB) may OOM on SegResNet with BS=2 | Default to BS=1, document VRAM table |
| R3 | Hausdorff distance is expensive to compute on full 3D surfaces | Use `scipy.ndimage` distance transform (O(N log N)) |
| R4 | Streamlit performance on large NIfTI uploads | Downsample preview slice to 512×512 max |
| R5 | Model may produce artifacts on cases outside BraTS distribution | Add input validation (shape, modality count, intensity range check) |
