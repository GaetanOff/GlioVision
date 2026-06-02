# GlioVision — Medical AI 🧠

🧠 **An open-source pipeline for automatic 3D segmentation of brain gliomas from multi-modal MRI. Trains a 3D U-Net / SegResNet on BraTS 2021 and provides a Streamlit interface to compare AI predictions against neuroradiologist-validated ground-truth masks.**

## 📌 Features

✅ **Multi-modal MRI input** — T1, T1ce, T2, and FLAIR volumes in NIfTI format  
✅ **3D volumetric segmentation** — 3D U-Net or SegResNet with sliding-window inference on consumer GPUs  
✅ **BraTS 2021 protocol** — Dice and Hausdorff 95% metrics for ET, TC, and WT sub-regions  
✅ **Clinical ground-truth audit** — predictions displayed alongside expert masks, never overwriting annotations  
✅ **Interactive visualization** — Streamlit UI with slice navigation and false-positive / false-negative overlays  
✅ **Reproducible training** — centralized `config.yaml`, TensorBoard logging, Docker support  

> **Disclaimer**: GlioVision is a research tool. It is **not** approved for clinical diagnosis or treatment decisions.

## 🔬 Clinical & Scientific Approach

### Clinical context

Gliomas are the most common primary malignant brain tumors. Accurate delineation of tumor sub-regions — the **enhancing tumor (ET)**, **tumor core (TC)**, and **whole tumor (WT)** — is critical for surgical planning, radiotherapy targeting, and longitudinal monitoring. Manual segmentation by neuroradiologists is time-consuming and subject to inter-rater variability.

GlioVision automates this segmentation using deep learning while exposing every prediction alongside its clinical ground truth, so clinicians can audit false positives and false negatives slice by slice.

### Segmentation pipeline

```
MRI Volumes (NIfTI)
T1 · T1ce · T2 · FLAIR
        │
        ▼
┌──────────────┐    ┌─────────────────┐    ┌──────────────────┐
│ Preprocessing│───▶│  3D Segmentation│───▶│  Post-processing   │
│  (MONAI)     │    │  Network        │    │  & Visualization   │
│  · NIfTI load│    │  · 3D U-Net or  │    │  · Overlay masks   │
│  · Z-score   │    │    SegResNet     │    │  · FP/FN maps      │
│  · Crop/Pad  │    │  · Sliding-win  │    │  · Streamlit UI    │
│  · Aug 3D    │    │    inference    │    │                    │
└──────────────┘    └─────────────────┘    └──────────────────┘
                               │
                    ┌──────────▼──────────┐
                    │  Evaluation          │
                    │  · Dice (ET, TC, WT) │
                    │  · Hausdorff 95%     │
                    │  · Sens. / Spec.     │
                    └─────────────────────┘
```

**Key design decisions:**
- Ground-truth masks are **read-only clinical annotations** from BraTS — never modified by the pipeline.
- Inference uses a **sliding-window** strategy with overlap to handle full 3D volumes on limited VRAM.
- Metrics are computed **per-case** then aggregated, matching the BraTS challenge evaluation protocol.

### BraTS 2021 dataset

| Property | Value |
|----------|-------|
| Subjects | 1,251 training cases |
| Modalities | T1, T1ce, T2, FLAIR |
| Format | NIfTI (`.nii.gz`) |
| Labels | 0 background, 1 NCR/NET, 2 edema, 4 enhancing tumor |
| Resolution | 240×240×155 voxels, 1 mm isotropic |

The BraTS dataset is subject to its own [usage agreement](https://www.synapse.org/#!Synapse:syn27046444/wiki/616571). Academic and non-commercial use only.

### Evaluation metrics

| Metric | Description | Target (BraTS 2021 winner) |
|--------|-------------|----------------------------|
| **Dice Score (ET)** | Overlap on Enhancing Tumor | ≥ 0.82 |
| **Dice Score (TC)** | Overlap on Tumor Core | ≥ 0.87 |
| **Dice Score (WT)** | Overlap on Whole Tumor | ≥ 0.92 |
| **HD95 (ET)** | 95th-percentile Hausdorff distance (mm) | ≤ 4.0 |
| **HD95 (TC)** | 95th-percentile Hausdorff distance (mm) | ≤ 6.0 |
| **HD95 (WT)** | 95th-percentile Hausdorff distance (mm) | ≤ 5.0 |

## 📦 Installation

### 1️⃣ Clone the project

```bash
git clone https://github.com/GaetanOff/GlioVision.git
cd GlioVision
```

### 2️⃣ Set up Python environment

```bash
python -m venv .venv
source .venv/bin/activate  # Linux/macOS
# .venv\Scripts\activate   # Windows PowerShell

pip install -r requirements.txt
```

### 3️⃣ Verify GPU availability

**Prerequisites:** Python 3.10+, CUDA-capable GPU (≥ 8 GB VRAM recommended; 16 GB for full 3D training), [CUDA Toolkit](https://developer.nvidia.com/cuda-toolkit) 11.8 or 12.x.

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

### 4️⃣ Download the dataset

```bash
# Option A — Kaggle (recommended)
python src/data/download_brats.py --source kaggle

# Option B — Local path (if already downloaded)
python src/data/download_brats.py --source local --data-dir /path/to/BraTS2021
```

For Kaggle, set your credentials first:

```bash
export KAGGLE_USERNAME=<your_username>
export KAGGLE_KEY=<your_api_key>
```

### 5️⃣ Preprocess and train

```bash
python src/data/preprocess.py --config configs/config.yaml

python src/training/train.py --config configs/config.yaml
```

### 6️⃣ Evaluate and launch the UI

```bash
python src/evaluation/evaluate.py --config configs/config.yaml --checkpoint outputs/best_model.pth

streamlit run app.py
```

Open `http://localhost:8501` in your browser.

## 🏋️ Training

```bash
python src/training/train.py \
  --config configs/config.yaml \
  --model unet3d \
  --epochs 300 \
  --batch-size 2 \
  --lr 1e-4
```

Use `--model segresnet` for SegResNet instead of 3D U-Net.

Training artifacts are written to `outputs/`:

```
outputs/
├── best_model.pth           # Checkpoint with best validation Dice
├── last_model.pth
└── tensorboard/             # TensorBoard event files
```

Monitor training:

```bash
tensorboard --logdir outputs/tensorboard
```

### Example evaluation output

```bash
python src/evaluation/evaluate.py \
  --config configs/config.yaml \
  --checkpoint outputs/best_model.pth \
  --output-dir outputs/eval_results
```

| Subject | Dice ET | Dice TC | Dice WT | HD95 ET | HD95 TC | HD95 WT |
|---------|---------|---------|---------|---------|---------|---------|
| BraTS2021_00001 | 0.84 | 0.88 | 0.91 | 3.2 | 4.1 | 5.7 |
| … | … | … | … | … | … | … |
| **Mean** | **0.79** | **0.85** | **0.90** | … | … | … |

## 🖥️ Web Interface

```bash
streamlit run app.py
```

**Features:**
- Upload a NIfTI `.nii.gz` volume (T1ce recommended for best contrast)
- Select axial / coronal / sagittal view and scroll through slices
- Side-by-side display: raw MRI | ground-truth mask | AI prediction
- False-positive (red) and false-negative (blue) overlay map
- Per-slice Dice score indicator

## 🐳 Docker Deployment

### Build and train

```bash
docker build -t gliovision:latest .

docker run --gpus all \
  -v $(pwd)/data:/app/data \
  -v $(pwd)/outputs:/app/outputs \
  gliovision:latest \
  python src/training/train.py --config configs/config.yaml
```

### Web interface

```bash
docker-compose up app
```

## ⚙️ Configuration

All hyper-parameters live in [`configs/config.yaml`](configs/config.yaml):

| Section | Key | Default | Description |
|---------|-----|---------|-------------|
| `data` | `raw_dir` | `data/raw` | Raw BraTS NIfTI files |
| `data` | `processed_dir` | `data/processed` | Preprocessed volumes |
| `data` | `train_ratio` | `0.80` | Training split ratio |
| `model` | `name` | `unet3d` | `unet3d` or `segresnet` |
| `model` | `in_channels` | `4` | T1, T1ce, T2, FLAIR |
| `model` | `out_channels` | `4` | Background + 3 tumor sub-regions |
| `training` | `epochs` | `300` | Training iterations |
| `training` | `batch_size` | `2` | Mini-batch size |
| `training` | `learning_rate` | `1.0e-4` | Optimizer learning rate |
| `training` | `roi_size` | `[128, 128, 128]` | Training patch size |
| `inference` | `sw_batch_size` | `4` | Sliding-window batch size |
| `inference` | `overlap` | `0.5` | Sliding-window overlap |

## 📂 Project structure

```
GlioVision/
├── specs/                        # 📜 Single source of truth (SDD)
│   ├── sdd.md                    #   Software Design Document
│   └── decisions/
│       └── ADR-001-architecture.md
├── configs/
│   └── config.yaml               # ⚙️ Hyper-parameters and paths
├── src/
│   ├── data/
│   │   ├── download_brats.py     # 📥 Dataset acquisition
│   │   ├── preprocess.py         # 🔧 NIfTI loading, normalization
│   │   └── dataset.py            # 📊 PyTorch Dataset / DataLoader
│   ├── models/
│   │   └── model.py              # 🧠 3D U-Net & SegResNet
│   ├── training/
│   │   └── train.py              # 🏋️ Training loop + TensorBoard
│   ├── evaluation/
│   │   └── evaluate.py           # 📈 Dice, Hausdorff, sens./spec.
│   └── visualization/
│       └── postprocess.py        # 🎨 Overlay generation (FP/FN maps)
├── app.py                        # 🌐 Streamlit web interface
├── requirements.txt              # 📦 Dependencies
├── pyproject.toml                # 📦 Project config
├── Dockerfile                    # 🐳 Container image
├── docker-compose.yml            # 🐳 Full stack
├── .gitignore
└── README.md
```

## 🧪 Testing

```bash
# All tests
pytest -v

# With coverage (recommended before PR)
pytest -v --cov=src
```

Ensure Dice metrics do not regress on the validation split before submitting changes.

## 📝 License

All the code is licensed under GPL v3. Feel free to modify and improve it!

## 🙌 Contributing

1. Fork the repository.
2. Create a feature branch: `feat/<ticket>-description`.
3. Write or update the relevant spec in `specs/` before touching code.
4. Ensure `pytest` passes and validation metrics do not regress.
5. Submit a PR with a description referencing the spec change.

See [CLAUDE.md](CLAUDE.md) for the full Spec Driven Development workflow.

💡 Ideas, suggestions, or bugs?
Open an issue or submit a pull request!

## 📬 Contact

📧 contact@gaetandev.fr  
🌍 [Website](https://gaetandev.fr)  
💬 Discord: GaetanDev  

## 🎉 Thank you for using GlioVision!

If you have any questions or suggestions, let me know! 🚀😃
