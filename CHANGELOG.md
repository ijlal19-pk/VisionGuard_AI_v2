# Changelog

All notable changes to **VisionGuard AI v2** are documented in this file.

## [2.0.0] - 2026-12-26

### Added
- **5-Dataset Harmonized Corpus (`data/aggregate_datasets.py`):** Merged `ACRIMA`, `REFUGE2`, `RIM-ONE DL`, `DRISHTI-GS`, and `ORIGA-650` (`2,341` images, `1,151` standardized Optic Disc/Cup masks across train, validation, and test splits).
- **Automated Pre-Flight Dataset Audit (`data/audit_datasets.py`):** Verifies image integrity, mask encodings (`0 = cup`, `128 = disc`, `255 = background`), class balance, and ground-truth vertical CDR separation (`results/dataset_audit.json`).
- **Modular Multi-Paradigm Model Suite (`src/models/`):**
  - `GlaucomaMLP` (`511,234` params) feedforward ANN baseline on frozen 512-dim teacher embeddings.
  - `ResNet34CBAMMultiTask` (`24,188,806` params) multi-task CNN teacher with CBAM and U-Net skip decoder.
  - `EfficientNetB0CBAMMultiTask` (`6,078,034` params) distilled student network.
  - `DeiTTinyClassifier` (`5,524,802` params) data-efficient Vision Transformer (`deit_tiny_patch16_224`).
  - `StackingEnsemble` (`12,114,070` deployed params, `4` meta-weights) calibrated logistic regression fusion.
- **Reproducible GPU Training Pipeline (`training/`):** Added FP16 AMP, two-phase freeze-to-unfreeze fine-tuning, differential learning rates, cosine annealing, `--smoke-test`, `--skip-existing`, full train/val/test evaluation reports, and automated plot generation (`results/plots/*.png`).
- **FastAPI v2 Backend (`backend/`):** Added `/api/compare`, `/api/samples`, `/api/plots/{filename}`, lifespan model loading, path-traversal protection, calibrated entropy OOD rejection, and automated pytest coverage (`backend/test_api.py`).
- **Clinical React + Vite v2 Dashboard (`frontend/`):** Rebuilt UI with dark/light clinical themes, 3-panel multimodal imaging viewer (Disc/Cup Segmentation, Grad-CAM, Integrated Gradients), zoom lightbox with opacity blend, segmented vCDR risk gauge, 5-model consensus panel, live benchmarks & dataset audit tab, held-out sample quick-demo selector, and printable PDF report styling.

### Fixed
- **REFUGE2 Val/Test Mask Bug:** v1 skipped all `V*` and `T*` images and masks leaving zero validation/test masks; v2 splits labeled pairs stratified `70/15/15` so every split carries real ground-truth masks.
- **Synchronized Image/Mask Augmentation (`src/dataset.py`):** Replaced image-only geometric augmentations with paired transforms applied identically to images and target Disc/Cup masks.
- **Segmentation Quantitative Evaluation (`src/metrics.py`):** Added Optic Disc Dice, Optic Cup Dice, Mean Dice, IoU, and Vertical CDR MAE evaluation.
- **Grad-CAM uint8 Overflow Guard:** Prevented double-scaling when `show_cam_on_image` already returns `uint8`.
- **Zero-Mock Authenticity:** Removed hardcoded `/api/metrics` benchmark values and dummy circular segmentation fallbacks.

### Security & Hygiene
- Separated v2 into a clean standalone repository with strict `.gitignore` rules excluding raw datasets, trained checkpoints, virtual environments, build artifacts, and any local credential files.

## [1.0.0] - 2026-06-11
- Initial single-pipeline prototype featuring `ResNet-50` / `EfficientNet-B0` knowledge distillation, Grad-CAM overlays, and basic FastAPI + React interface.
