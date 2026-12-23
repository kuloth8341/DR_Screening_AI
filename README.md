# Explainable AI for Diabetic Retinopathy Screening in Rural India

> **Research Prototype Disclaimer:** This software is a locally runnable research prototype designed to study retinal image screening workflows using deep learning and explainable AI. It **does not** provide a medical diagnosis, **does not** prescribe treatment, and **does not** replace an ophthalmologist or qualified healthcare professional.

---

## 1. Project Introduction

**Explainable AI for Diabetic Retinopathy Screening in Rural India** (`DR_Screening_AI`) is a modular, privacy-first, locally runnable web and ML research platform. It combines an **EfficientNet-B0** five-class classification pipeline, basic retinal image quality heuristics, **Grad-CAM / Grad-CAM++** visual attention overlays, a **FastAPI** backend, **SQLite** pseudonymous record persistence, and a dark-navy healthcare research dashboard.

## 2. Problem Statement

Diabetic retinopathy (DR) is a leading cause of preventable vision loss among adults with diabetes. In rural and semi-urban regions of India, screening coverage is constrained by a shortage of trained retina specialists, variable fundus camera lighting/focus quality at outreach camps, and limited trust in opaque "black-box" AI predictions.

## 3. Objectives

1. Provide a reproducible local-first research pipeline for five-grade DR screening (`0 - No DR` through `4 - Proliferative DR`).
2. Enforce basic pre-screening image quality heuristics (dimensions, brightness, contrast, blur) with recapture recommendations.
3. Keep image preprocessing strictly identical between training, evaluation, and live inference.
4. Pair model probability outputs with **Grad-CAM** and **Grad-CAM++** heatmaps to inspect regions influencing model attention.
5. Prevent silent use of untrained/random weights—requiring an explicitly trained checkpoint for inference and explainability.
6. Protect participant privacy through pseudonymous identifiers, safe UUID filenames, local-only storage, and deletion/retention controls.

## 4. System Architecture

```text
+-------------------------------------------------------------------------+
|                 Frontend Dashboard (HTML / CSS / JS)                    |
|  Upload & Preview | Quality Status | Screening Results | Grad-CAM View  |
+------------------------------------+------------------------------------+
                                     | REST JSON / Multipart (Localhost)
+------------------------------------v------------------------------------+
|                         FastAPI Backend (backend/main.py)               |
|  - File & Image Validation (/api/upload)                                |
|  - Quality Heuristics      (/api/quality-check)                         |
|  - EfficientNet-B0 Infer   (/api/predict)                               |
|  - Grad-CAM / Grad-CAM++   (/api/explain)                               |
|  - History & Deletion      (/api/history, DELETE /api/history/{id})     |
+------------------+----------------------------------+-------------------+
                   |                                  |
+------------------v------------------+  +------------v-------------------+
|  PyTorch Model & Explainability     |  |  SQLite Database (SQLAlchemy)  |
|  - EfficientNet-B0 (CUDA / CPU)     |  |  - patients (pseudonymous IDs) |
|  - Shared Preprocessing (224x224)   |  |  - screenings                  |
|  - Grad-CAM / Grad-CAM++ Hooks      |  |  - quality_assessments         |
|  - APTOS 2019 & EyePACS Loaders     |  |  - results & referral_records  |
+-------------------------------------+  +--------------------------------+
```

## 5. Folder Structure

```text
DR_Screening_AI/
├── backend/
│   ├── __init__.py
│   ├── database.py           # SQLAlchemy SQLite schema, CRUD, retention & deletion
│   ├── gradcam.py            # Grad-CAM & Grad-CAM++ heatmaps and side-by-side figures
│   ├── main.py               # FastAPI application and API endpoints
│   ├── prediction.py         # Checkpoint-verified inference & cautious guidance
│   ├── preprocessing.py      # Shared RGB loading, resizing, ImageNet normalization
│   ├── quality_check.py      # Dimension, brightness, contrast, blur heuristics
│   └── schemas.py            # Pydantic request/response contracts & disclaimers
├── frontend/
│   ├── index.html            # Dark-navy medical research dashboard
│   ├── script.js             # API integration & interactive workflow state
│   └── style.css             # Responsive navy/white/cyan styling
├── model/
│   ├── __init__.py
│   ├── dataset_loader.py     # APTOS 2019 & EyePACS CSV loader + patient-level split
│   ├── evaluate.py           # Multiclass metrics (ROC-AUC, PR-AUC, CM, Sensitivity/Spec)
│   ├── model_architecture.py # EfficientNet-B0 backbone, seeding, CUDA/CPU, checkpoints
│   └── train.py              # Class-weighted training loop & validation checkpointing
├── dataset/
│   ├── train/
│   ├── validation/
│   └── test/
├── uploads/                  # Local UUID-named uploaded retinal images
├── outputs/                  # SQLite DB, checkpoints, Grad-CAM & evaluation outputs
├── tests/                    # Automated pytest unit & integration suite
├── app.py                    # Local Uvicorn launcher
├── requirements.txt
├── .gitignore
└── README.md
```

## 6. Installation

**Prerequisites:** Python 3.11 (recommended). NVIDIA CUDA GPU is used automatically when compatible PyTorch CUDA is installed; otherwise CPU fallback is used automatically.

```bash
cd DR_Screening_AI
python -m venv .venv

# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
```

## 7. Dataset Preparation

This repository **does not** redistribute copyrighted or restricted medical datasets. Obtain authorized public research datasets directly from their official hosts:

- **APTOS 2019 Blindness Detection:** Available via Kaggle (`aptos2019-blindness-detection`). Typically provides `train.csv` with columns `id_code,diagnosis` and image files under `train_images/`.
- **EyePACS / Diabetic Retinopathy Detection:** Available via Kaggle / EyePACS data portal. Typically provides `trainLabels.csv` with columns `image,level` (where filenames follow `<patient_id>_left` / `<patient_id>_right`).

Place authorized data under `dataset/`, for example:

```text
dataset/
├── train/
│   ├── labels.csv
│   └── images/
├── validation/
│   ├── labels.csv
│   └── images/
└── test/
    ├── labels.csv
    └── images/
```

**Patient-Level Separation:** `model/dataset_loader.py` automatically detects explicit `patient_id` columns or EyePACS `<patient>_left` / `<patient>_right` prefixes and uses `StratifiedGroupKFold` so left and right eyes from the same participant never leak across training and validation splits.

## 8. Model Training

Before running inference in the dashboard, train the EfficientNet-B0 model on an authorized dataset:

```bash
python -m model.train \
  --train-csv dataset/train/labels.csv \
  --train-images-dir dataset/train/images \
  --epochs 15 \
  --batch-size 16 \
  --lr 3e-4 \
  --seed 42 \
  --checkpoint-path outputs/checkpoints/efficientnet_b0_dr.pth
```

Optional separate validation split:
```bash
python -m model.train \
  --train-csv dataset/train/labels.csv \
  --train-images-dir dataset/train/images \
  --val-csv dataset/validation/labels.csv \
  --val-images-dir dataset/validation/images
```

Note: If no trained checkpoint exists at `outputs/checkpoints/efficientnet_b0_dr.pth` (or `DR_MODEL_CHECKPOINT_PATH`), the UI and `/api/predict` & `/api/explain` endpoints display `"Model not trained yet. Please train or load a valid checkpoint."` and refuse to run inference on random weights.

## 9. Model Evaluation

Evaluate a trained checkpoint on a held-out test CSV:

```bash
python -m model.evaluate \
  --csv dataset/test/labels.csv \
  --images-dir dataset/test/images \
  --checkpoint outputs/checkpoints/efficientnet_b0_dr.pth \
  --output-dir outputs/evaluation
```

Computed metrics (`outputs/evaluation/evaluation_metrics.json` and `confusion_matrix.png`):
- Accuracy
- Macro & per-class Sensitivity (Recall)
- Macro & per-class Specificity
- Precision & F1-score
- Multiclass OvR ROC-AUC & PR-AUC
- Full 5x5 Confusion Matrix

## 10. Running the Application

From inside `DR_Screening_AI/`:

```bash
python app.py
```

Or via Uvicorn directly:

```bash
uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Then open `http://127.0.0.1:8000` in your browser.

### Environment Variables (Optional)
- `DR_MODEL_CHECKPOINT_PATH`: Custom path to a trained `.pth` checkpoint.
- `DR_DATABASE_URL`: Custom SQLAlchemy database URL (default: `sqlite:///outputs/dr_screening.db`).
- `DR_RETENTION_DAYS`: Days before local records expire for automatic purge (default: `90`).
- `DR_MAX_UPLOAD_MB`: Maximum upload size in MB (default: `10`).

### Running Tests

```bash
pytest -v
```

## 11. API Documentation

Interactive OpenAPI documentation is available at `http://127.0.0.1:8000/docs` when running.

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/` | Serves the research dashboard UI |
| `GET` | `/health` | System health, CUDA/CPU device, DB status, model load status |
| `GET` | `/api/model-info` | Architecture metadata, class labels, checkpoint details |
| `POST` | `/api/upload` | Validates and stores JPG/JPEG/PNG image with pseudonymous ID |
| `POST` | `/api/quality-check` | Runs dimension, brightness, contrast, and blur checks |
| `POST` | `/api/predict` | Runs 5-class inference (requires valid trained checkpoint; returns `503` otherwise) |
| `POST` | `/api/explain` | Generates Grad-CAM or Grad-CAM++ overlay and side-by-side PNG |
| `GET` | `/api/history` | Lists stored screening records |
| `GET` | `/api/history/{screening_id}` | Retrieves full screening, quality, result, and referral details |
| `DELETE` | `/api/history/{screening_id}` | Deletes database records and stored upload/Grad-CAM files |

## 12. Limitations

- **Not a Clinical Device:** Uncalibrated research prototype; cannot diagnose diabetic retinopathy or authorize clinical treatment.
- **Heuristic Quality Checks:** Pixel statistics (brightness, contrast, Laplacian variance) cannot detect subtle optical artifacts, macular centering errors, or media opacities like cataracts.
- **Grad-CAM Scope:** Heatmaps show relative spatial model attention on the final convolutional block and are not anatomical lesion segmentation or causal clinical proof.
- **Dataset Shift:** Performance depends heavily on training data diversity across different rural fundus cameras and patient populations.

## 13. Future Enhancements

- External multi-center clinical validation across portable low-cost fundus cameras used in rural outreach camps.
- Probability calibration (e.g., temperature scaling) and uncertainty estimation (MC Dropout / ensembles).
- Explicit optic disc / macula field-of-view verification in the quality pipeline.
- Role-based clinician sign-off audit workflows for telemedicine triage studies.
