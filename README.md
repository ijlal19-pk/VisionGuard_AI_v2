# VisionGuard AI v2

![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?style=flat-square&logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-19-61DAFB?style=flat-square&logo=react&logoColor=black)
![Ensemble AUC](https://img.shields.io/badge/Ensemble_AUC--ROC-0.9775-0d9488?style=flat-square)
![OD Dice](https://img.shields.io/badge/Optic_Disc_Dice-0.9487-10b981?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-blue?style=flat-square)

**Multi-dataset cross-domain glaucoma screening platform combining multi-task optic disc/cup segmentation, knowledge distillation, data-efficient Vision Transformers, dual explainable AI, and a calibrated stacking ensemble.**

---

## Overview

VisionGuard AI v2 is an end-to-end ophthalmic imaging system designed to screen color retinal fundus photographs for glaucoma across heterogeneous clinical cameras and demographics. Rather than relying on a single oversized backbone or a single institutional dataset, the platform coordinates **four compact neural paradigms (~36.3M total parameters, ~12.1M deployed)** inside a reproducible PyTorch training pipeline, a FastAPI inference service, and a clinical React + Vite workstation.

### Key Engineering Highlights
- **Automated 5-Dataset Verification:** Pre-flight auditing (`data/audit_datasets.py`) checks every image, label, standardized segmentation mask (`0 = cup`, `128 = disc`, `255 = background`), and ground-truth vertical Cup-to-Disc Ratio (vCDR) distribution prior to training.
- **Joint Classification & Optic Disc/Cup Segmentation:** Synchronized geometric image+mask augmentations train multi-task U-Net decoders with selective masked Dice + BCE loss across partially annotated corpora.
- **Accuracy vs. Resource Trade-Off:** Knowledge distillation compresses a `24.19M` ResNet-34 Teacher (`92.43 MB`) into a `6.08M` EfficientNet-B0 Student (`23.49 MB`) that matches or surpasses Teacher AUC-ROC (`0.9660` vs. `0.9640`) and Optic Cup Dice (`0.8689` vs. `0.8678`) at nearly `4×` smaller footprint.
- **Multi-Paradigm Stacking Ensemble:** A 4-weight calibrated logistic meta-learner fuses probabilities from `EfficientNet-B0`, `DeiT-Tiny`, and a `0.51M` MLP baseline, pushing unseen test AUC-ROC to **`0.9775`** (`+1.15%` over the best single model).
- **Dual Explainability & Safety Guardrails:** Side-by-side **Grad-CAM** (CBAM attention) and **Integrated Gradients** (Captum) overlays paired with automated vCDR risk staging, 3× Test-Time Augmentation (TTA), and Shannon Entropy Out-of-Distribution (OOD) rejection.
- **Zero-Mock Authenticity:** All API endpoints, UI benchmarks, and segmentation overlays derive strictly from real trained checkpoints and verified evaluation JSON artifacts.

---

## Verified 5-Dataset Corpus (`results/dataset_audit.json`)

Pre-flight status: **`PASS`** (`0` corrupt images, `0` invalid masks, `0` empty regions)

| Dataset | Country | Train (N / G / Masks) | Val (N / G / Masks) | Test (N / G / Masks) | Total Images |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **ACRIMA** | Spain | 216 / 277 / 0 | 46 / 60 / 0 | 47 / 59 / 0 | **705** |
| **DRISHTI-GS** | India | 21 / 49 / 70 | 5 / 10 / 15 | 5 / 11 / 16 | **101** |
| **ORIGA-650** | Singapore | 337 / 118 / 455 | 72 / 25 / 97 | 73 / 25 / 98 | **650** |
| **REFUGE2** | China | 252 / 28 / 280 | 54 / 6 / 60 | 54 / 6 / 60 | **400** |
| **RIM-ONE DL** | Spain | 186 / 102 / 0 | 33 / 18 / 0 | 94 / 52 / 0 | **485** |
| **TOTAL** | **4 Countries** | **1,012 / 574 / 805** | **210 / 119 / 172** | **273 / 153 / 174** | **2,341** |

- **Total Valid Disc + Cup Masks:** **1,151** (`50.8%` train, `52.3%` val, `40.8%` test)
- **Ground-Truth Vertical CDR Validation:**
  - Normal (`n = 873`): **0.5109 ± 0.0980**
  - Glaucoma (`n = 278`): **0.7056 ± 0.1118**

---

## Model Architecture & Parameter Budget

| Model | Paradigm | Exact Parameters | Disk Size (FP32) | Role |
| :--- | :--- | :---: | :---: | :--- |
| `GlaucomaMLP` | Feedforward ANN | **511,234** (0.51M) | ~1.97 MB | ANN baseline on frozen 512-dim teacher embeddings |
| `ResNet34CBAMMultiTask` | CNN + CBAM + U-Net | **24,188,806** (24.19M) | ~92.43 MB | Multi-task teacher (classification + Disc/Cup segmentation) |
| `EfficientNetB0CBAMMultiTask` | Distilled CNN + CBAM | **6,078,034** (6.08M) | ~23.48 MB | Lightweight distilled student (KL + soft-mask Dice) |
| `DeiTTinyClassifier` | Data-Efficient ViT | **5,524,802** (5.52M) | ~21.13 MB | Global self-attention benchmark (`deit_tiny_patch16_224`) |
| `StackingEnsemble` | Meta-Classifier | **12,114,070** deployed | 4 meta-weights | Calibrated Logistic Regression over Student + DeiT-Tiny + MLP |

**Total Suite:** `36,302,876` parameters (`~36.30M`) — **Deployed Ensemble Trio:** `12,114,070` parameters (`~46.59 MB`).

---

## Verified RTX 4060 Results (`results/benchmark_summary.json`)

Trained and evaluated on an **NVIDIA RTX 4060 (8 GB VRAM)** across **`1,586` training**, **`329` validation**, and **`426` unseen test images** (`174` unseen Optic Disc/Cup test masks).

### Overall Unseen Testing Performance (`n = 426`)

| Model | Loss | Accuracy | Precision | Recall | F1 | Specificity | AUC-ROC | OD Dice | OC Dice | CDR MAE | Params | Size |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **4-Layer MLP** (ANN) | 0.2810 | 90.61% | 91.24% | 81.70% | 86.21% | 95.60% | 0.9626 | — | — | — | 511,234 | 1.97 MB |
| **Teacher ResNet-34** + CBAM | 0.3702 | 89.91% | 85.26% | **86.93%** | 86.08% | 91.58% | 0.9640 | **0.9487** | 0.8678 | **0.0609** | 24,188,806 | 92.43 MB |
| **Student EffNet-B0** + CBAM | 0.4874 | 89.91% | **94.35%** | 76.47% | 84.48% | **97.44%** | 0.9660 | 0.9474 | **0.8689** | 0.0624 | 6,078,034 | 23.49 MB |
| **DeiT-Tiny** (Transformer) | 0.3057 | **91.78%** | 92.14% | 84.31% | **88.05%** | 95.97% | 0.9637 | — | — | — | 5,524,802 | 21.13 MB |
| **Stacking Ensemble** (Deployed) | **0.2170** | 91.55% | 92.09% | 83.66% | 87.67% | 95.97% | **0.9775** | 0.9474 | **0.8689** | 0.0624 | 12,114,070 | 46.59 MB |

### Per-Dataset Unseen Test Accuracy (AUC-ROC)

| Dataset | Test Count | MLP | Teacher | Student | DeiT-Tiny | Stacking Ensemble |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **ACRIMA** (Spain) | 106 | 99.06% (0.9996) | 99.06% (0.9996) | 98.11% (1.0000) | 98.11% (0.9989) | **100.00% (1.0000)** |
| **DRISHTI-GS** (India) | 16 | 100.00% (1.0000) | 100.00% (1.0000) | 100.00% (1.0000) | 87.50% (1.0000) | **100.00% (1.0000)** |
| **REFUGE2** (China) | 60 | 96.67% (0.9969) | 95.00% (0.9907) | 98.33% (1.0000) | 96.67% (0.9660) | **100.00% (1.0000)** |
| **RIM-ONE DL** (Spain) | 146 | 89.04% (0.9513) | 86.99% (0.9529) | 87.67% (0.9480) | **92.47%** (0.9501) | 89.73% (**0.9695**) |
| **ORIGA-650** (Singapore) | 98 | 78.57% (0.8608) | 79.59% (0.8647) | 77.55% (0.8559) | **81.63%** (0.8521) | 78.57% (**0.8701**) |

### Evaluation Plots

| Ensemble ROC Curve | Ensemble Confusion Matrix |
| :---: | :---: |
| ![Ensemble ROC](results/plots/ensemble_roc.png) | ![Ensemble Confusion Matrix](results/plots/ensemble_cm.png) |

**Distilled Student Optic Disc & Cup Segmentation (`OD Dice: 0.9474`, `OC Dice: 0.8689`, `CDR MAE: 0.0624`):**

![Student Segmentation Grid](results/plots/student_seg.png)

**Teacher Optic Disc & Cup Segmentation (`OD Dice: 0.9487`, `OC Dice: 0.8678`, `CDR MAE: 0.0609`):**

![Teacher Segmentation Grid](results/plots/teacher_seg.png)

---

## Repository Structure

```text
VisionGuard_AI_v2/
├── configs/config.yaml
├── data/
│   ├── aggregate_datasets.py
│   └── audit_datasets.py
├── src/
│   ├── dataset.py
│   ├── losses.py
│   ├── metrics.py
│   └── models/
│       ├── cbam.py
│       ├── teacher.py
│       ├── student.py
│       ├── transformer.py
│       ├── mlp.py
│       └── ensemble.py
├── training/
│   ├── common.py
│   ├── train_teacher.py
│   ├── train_student_kd.py
│   ├── train_deit.py
│   ├── train_mlp.py
│   ├── train_ensemble.py
│   └── run_all.py
├── backend/
│   ├── main.py
│   ├── service.py
│   └── test_api.py
├── frontend/
│   ├── index.html
│   ├── package.json
│   ├── vite.config.js
│   └── src/
│       ├── App.jsx
│       ├── api.js
│       ├── index.css
│       └── components/
├── results/
│   ├── dataset_audit.json
│   ├── benchmark_summary.json
│   ├── *_metrics.json / *_history.json
│   ├── plots/*.png
│   └── probs/*.npz
├── scripts/setup_rtx4060.ps1
└── requirements.txt
```

---

## GPU Training Guide (NVIDIA RTX 4060 — 8 GB VRAM)

Estimated total wall time for all 5 stages: **~20–25 minutes** with FP16 AMP enabled.

### 1. Clone & Set Up CUDA Environment (PowerShell)
```powershell
git clone https://github.com/ijlal19-pk/VisionGuard_AI_v2.git
cd VisionGuard_AI_v2
.\scripts\setup_rtx4060.ps1
```

### 2. Place Raw Datasets under `data\raw\`
```text
data\raw\
├── ACRIMA\
├── REFUGE2\
├── RIM-ONE_DL_images\
├── DRISHTI-GS\
└── ORIGA-650\
```

### 3. Build & Audit Unified Dataset
```powershell
python data\aggregate_datasets.py
python data\audit_datasets.py
```

### 4. Train & Evaluate All 5 Models
```powershell
python training\run_all.py --full
```
Use `--skip-existing` to resume if interrupted. Outputs are written to `model/` (gitignored) and `results/` (`*_metrics.json`, `*_history.json`, `benchmark_summary.json`, and `results/plots/*.png`).

### 5. Push Verified Metrics Back to GitHub
```powershell
git add results\
git commit -m "results: add verified RTX 4060 training metrics and plots"
git push
```
Share the `.pth` checkpoint files separately via Google Drive or GitHub Releases and place them in `model/` to enable trained live inference.

---

## Running the Full-Stack Application

### Backend API (FastAPI)
```powershell
python backend\main.py
```
Serves on `http://127.0.0.1:8000` (interactive docs at `/docs`).

### Frontend Dashboard (React + Vite)
```powershell
cd frontend
npm install
npm run dev
```
Serves on `http://127.0.0.1:5173`.

### Key API Endpoints

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Service status, device, loaded weights & parameter counts |
| `GET` | `/api/metrics` | Real dataset audit, model benchmarks (when trained), and plot list |
| `GET` | `/api/plots/{filename}` | Serves generated evaluation PNG plots from `results/plots/` |
| `GET` | `/api/samples` | Lists held-out test sample scans for quick live demo |
| `GET` | `/api/samples/{sample_id}` | Serves a held-out test scan with path-traversal guard |
| `POST` | `/api/screen` | Single-model screening with TTA, Disc/Cup segmentation, CDR, Grad-CAM & IG |
| `POST` | `/api/compare` | Runs all 5 models side-by-side and returns majority consensus vote |

---

## Verification Commands

```powershell
python training\run_all.py --smoke-test
pytest backend\test_api.py -v
cd frontend ; npm run build
```

---

## Medical Disclaimer

VisionGuard AI v2 is developed strictly for academic research and educational decision-support purposes. It is **not** a certified medical device and must not replace clinical diagnosis by a qualified ophthalmologist.

## License

MIT License
