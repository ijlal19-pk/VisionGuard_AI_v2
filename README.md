# VisionGuard AI v2

**Multi-Dataset Cross-Domain Glaucoma Screening via Multi-Task Knowledge Distillation, Data-Efficient Vision Transformers, Explainable AI, and Calibrated Stacking Ensembles**

**Institution:** National University of Technology (NUTECH), Islamabad, Pakistan  
**Department:** Department of Artificial Intelligence  
**Course:** Artificial Neural Networks & Deep Learning (ANN & DL)  
**Submitted To:** Sir Syed Qasim Safeer Gardezi  

---

## Group #09

| Sr. | Student Name | Roll Number |
| :---: | :--- | :--- |
| 1 | Muhammad Ijlal Asif | F24607072 |
| 2 | Syed Maaz Shah | F24607091 |
| 3 | Muhammad Huzaifa Zaman | F24607096 |
| 4 | Muhammad Ali Shah | F24607060 |
| 5 | Muhammad Usman | F24607094 |

---

## Scope Alignment with Instructor Feedback

Proposal feedback emphasized focusing on **glaucoma classification and optic disc/cup segmentation first**, verifying that **all datasets carry the required labels and masks**, and avoiding over-scoping too many advanced architectures in one semester.

VisionGuard AI v2 directly implements that guidance:
- **Verified Data First:** Automated pre-flight auditing (`data/audit_datasets.py`) validates every image, binary label, standardized Disc/Cup mask (`0 = cup`, `128 = disc`, `255 = background`), and ground-truth vertical CDR distribution before any model trains.
- **Core Classification + Segmentation Upgraded:** Synchronized geometric image+mask augmentations replace the v1 image-only bug, and quantitative segmentation metrics (**Disc Dice, Cup Dice, Mean IoU, Vertical CDR MAE**) are computed across held-out validation and test masks.
- **Right-Sized 36.3M Suite for 2,341 Images:** Avoids overfitting massive 95M+ backbones on ~1,586 training images while surpassing from-scratch tiny networks via ImageNet-pretrained compact architectures. Generative models (DCGAN, VAE) are intentionally deferred out of scope per instructor feedback.
- **Zero Fake Data Policy:** Zero hardcoded metrics and zero dummy segmentation circle fallbacks in backend or frontend.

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

**Total Suite:** `36,302,876` parameters (`~36.30M`) — **Deployed Ensemble Trio:** `12,114,070` parameters (`~46.58 MB`).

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
├── results/dataset_audit.json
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
