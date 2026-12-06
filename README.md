# Vision Care — AI Ophthalmic Screening & Bilingual Report Generation

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.3%2B-EE4C2C?logo=pytorch&logoColor=white)
![timm](https://img.shields.io/badge/timm-EfficientNet-0F172A)
![Gradio](https://img.shields.io/badge/UI-Gradio-F97316)
![Status](https://img.shields.io/badge/Purpose-Educational%20PoC-2563EB)

> [!IMPORTANT]
> **Medical Disclaimer:** This repository is an **educational and portfolio proof-of-concept**, not a certified medical device or clinical diagnostic tool. All predictions, visual heatmaps, and generated reports serve strictly as automated screening aids and must never replace examination by a qualified ophthalmologist.

---

## Overview

**Vision Care** is an end-to-end ophthalmic computer-vision system that analyzes eye imagery, highlights regions influencing model decisions via **Grad-CAM**, and produces structured screening reports in **Arabic (RTL)** and **English (LTR)**.

The application unifies two distinct screening workflows behind a single modular Gradio interface:

| Workflow | Input Modality | Model Architecture | Target Conditions | Output Mode |
| :--- | :--- | :--- | :--- | :--- |
| **Retinal Fundus Screening** | Color retinal fundus photograph | PyTorch `EfficientNet` (`B0 @ 224` / `B2 @ 384`), 5-fold ensemble | **Normal**, **Diabetic Retinopathy (DR)**, **Suspected Glaucoma** | Multi-label (`sigmoid` + `BCEWithLogitsLoss`) |
| **External Eye Screening** | Anterior / external eye photograph | `EfficientNetB0` (`best_eye_model.h5` via Keras 3 on PyTorch backend) | **Cataract**, **Enophthalmos**, **Eye Strain**, **Proptosis** | Multi-class (`4-way softmax`) |

For every analyzed image, the pipeline outputs:
1. **Predicted condition(s)** calibrated against screening thresholds.
2. **Per-class confidence scores**.
3. **Grad-CAM visual explanation** overlaid on the input image.
4. **Structured clinical-style screening report** in Arabic (`dir="rtl"`) or English, generated either instantly offline (deterministic template) or via a strictly constrained LLM API (**Gemini** / **OpenAI**).

---

## System Architecture

```mermaid
flowchart LR
    A["Input Eye Image"] --> B{"Modality Selection"}
    B -->|"Color Fundus Photo"| C["Border Crop + Square Pad\n(224x224 or 384x384)"]
    B -->|"External Eye Photo"| D["Resize + Verified Stem Scaling\n(224x224 RGB)"]

    C --> E["PyTorch EfficientNet\n(Multi-Label Fold Ensemble)"]
    D --> F["External Eye EfficientNetB0\n(Keras 3 on Torch Backend)"]

    E --> G["Calibrated Probabilities\n+ Grad-CAM (conv_head)"]
    F --> H["Softmax Probabilities\n+ Grad-CAM (top_activation)"]

    G --> I["Coarse Spatial Summary\n(Zone & Spread Extraction)"]
    H --> I

    I --> J["Grounded Report Engine\n(Offline Template / Gemini / OpenAI)"]
    J --> K["Bilingual Screening Report\n(Arabic RTL / English LTR)"]
```

---

## Dataset Engineering & Patient-Level Splitting (ODIR-5K)

The primary retinal fundus model is built on **ODIR-5K** (*Ocular Disease Intelligent Recognition*). An initial audit of the widely used Kaggle metadata (`full_df.csv`) uncovered several data-quality pitfalls that are explicitly corrected in `src/data/prepare_odir.py`:

- **Recovering Truncated Multi-Disease Labels:** Every row in `full_df.csv` truncates its `labels` column to a single tag (`len(labels) == 1`), silently discarding secondary diagnoses in **33 co-occurring `DR + Glaucoma` eyes**. Our pipeline parses eye-specific `Left-Diagnostic Keywords` and `Right-Diagnostic Keywords` directly.
- **Delimiter & Modifier Normalization:** Handles mixed ASCII (`,`) and full-width Chinese (`，`) commas, retains clean normal eyes with benign camera artifacts (`lens dust`), and excludes eyes whose sole finding is outside the target scope (e.g., isolated AMD, myopia, or cataract).
- **Shortcut-Resistant Preprocessing:** Crops dark camera borders, pads symmetrically to a square aspect ratio without distorting optic-disc geometry, and applies medically safe augmentations (horizontal flips, `±15°` rotations, mild brightness/contrast jitter).
- **Zero Patient Leakage:** Splits are grouped strictly by **Patient ID** using `StratifiedGroupKFold` so left and right eyes of the same patient never cross train/validation/test boundaries.

### ODIR-5K Curated Split Summary

| Composite Label | Targets `[DR, Glaucoma]` | Dev Set (5-Fold CV) | Locked Hold-Out Test Set | Total Eyes |
| :--- | :---: | :---: | :---: | :---: |
| **Normal** | `[0, 0]` | 2,462 | 411 | **2,873** |
| **Diabetic Retinopathy (DR)** | `[1, 0]` | 1,448 | 241 | **1,689** |
| **Glaucoma (Suspected)** | `[0, 1]` | 240 | 40 | **280** |
| **Co-occurring DR + Glaucoma** | `[1, 1]` | 28 | 5 | **33** |
| **Total** | — | **4,178 eyes** *(2,430 patients)* | **697 eyes** *(405 patients)* | **4,875 eyes** *(2,835 patients)* |

*(See [`docs/label_mapping.md`](docs/label_mapping.md) for the complete keyword audit and mapping specification.)*

---

## Training Strategy & Validation Benchmarks

Models are trained in two phases with mixed precision (`torch.amp`) and positive-class weighting (`pos_weight` ≈ `[1.83, 14.62]`) to counter severe glaucoma imbalance:
- **Phase 1 (Frozen Backbone):** Classifier head trained at `lr = 1e-3` for 5 epochs with backbone weights *and* BatchNorm running statistics frozen.
- **Phase 2 (End-to-End Fine-Tuning):** Full network unfrozen and trained with cosine-annealed learning rate starting at `1e-4`.
- **Fault-Tolerant Checkpointing:** Atomic `.tmp`-then-rename checkpointing writes resumable state and JSON metrics after every epoch for seamless execution on free Google Colab T4 GPUs.

### 1. 5-Fold Out-of-Fold Baseline (`EfficientNet-B0 @ 224×224`, 4,178 Eyes)

| Condition | ROC-AUC | Default (`thr = 0.50`) Sens / Spec | Screening-Tuned (`Sens ≥ 0.80`) Threshold | Screening-Tuned Sens / Spec |
| :--- | :---: | :---: | :---: | :---: |
| **Diabetic Retinopathy (DR)** | `0.759` | `60.8%` / `76.6%` | `0.15` | **`80.6%`** / `53.0%` |
| **Glaucoma (Suspected)** | `0.896` | `57.8%` / `93.6%` | `0.06` | **`80.6%`** / **`83.0%`** |
| **Macro Disease AUC** | **`0.828`** | — | — | — |

### 2. Resolution & Backbone Scaling (`EfficientNet-B2 @ 384×384`, Fold 0 Validation)

Scaling input resolution from `224px` to `384px` preserves small retinal pathology (microaneurysms, pinpoint hemorrhages, subtle optic-disc features), substantially lifting validation performance:

| Metric (Fold 0 Validation) | `EfficientNet-B0 @ 224px` | `EfficientNet-B2 @ 384px` | Improvement |
| :--- | :---: | :---: | :---: |
| **DR ROC-AUC** | `0.763` | **`0.838`** *(peaked `0.850`)* | **`+0.075`** |
| **Glaucoma ROC-AUC** | `0.876` | **`0.914`** | **`+0.038`** |
| **Derived Normal ROC-AUC** | `0.710` | **`0.806`** | **`+0.096`** |
| **Macro Disease ROC-AUC** | `0.820` | **`0.876`** | **`+0.056`** |
| **Macro Disease F1 (`thr = 0.50`)** | `0.509` | **`0.603`** | **`+0.095`** |

---

## Explainability & Hallucination-Safe Reporting

Medical LLMs frequently invent unverified clinical details when asked to write radiology or ophthalmology reports. Vision Care enforces strict grounding across two layers:

1. **Non-Speculative Spatial Extraction (`src/explain.py`):** Grad-CAM activations are summarized strictly by pixel-space geometry — reporting coarse image location (e.g., *central*, *upper-right*) and activation concentration (*tightly focused* vs. *broadly distributed*) without claiming anatomical structures (such as cup-to-disc ratios or microaneurysms) that a classifier did not segment.
2. **Constrained Report Generation (`src/report.py`):**
   - **Template Engine (Default):** Deterministic, zero-latency bilingual report requiring no external API keys.
   - **LLM Engine (Optional — Gemini / OpenAI):** Receives structured JSON containing only predicted probabilities, calibrated thresholds, and coarse Grad-CAM spatial metadata under a strict system prompt prohibiting fabricated findings, with automatic fallback to the deterministic template on network errors.

---

## Repository Structure

```text
vision-care/
├── app.py                        # Dual-tab Gradio web interface (External Eye + Retinal Fundus)
├── configs/
│   ├── config.yaml               # Baseline EfficientNet-B0 @ 224x224 configuration
│   └── config_b2_384.yaml        # Higher-resolution EfficientNet-B2 @ 384x384 configuration
├── data/processed/               # Reproducible patient-grouped splits (dev folds + locked test CSV)
├── docs/
│   └── label_mapping.md          # Complete ODIR-5K keyword audit, mapping rules, and data notes
├── notebooks/
│   └── colab_runner.ipynb        # Resumable Google Colab T4 training & threshold-tuning runner
├── src/
│   ├── data/
│   │   ├── prepare_odir.py       # Multi-label parsing & StratifiedGroupKFold split generator
│   │   ├── preprocess.py         # Black-border cropping, symmetric square padding, resizing
│   │   ├── dataset.py            # PyTorch Dataset, safe augmentations, pos_weight computation
│   │   └── package_colab.py      # Packages kept images + split CSVs into a compact Colab zip
│   ├── models/
│   │   ├── efficientnet.py       # PyTorch timm EfficientNet wrapper with BN-safe backbone freezing
│   │   └── external_eye.py       # Strict HDF5 loader + Grad-CAM for best_eye_model.h5 (Keras 3/Torch)
│   ├── train.py                  # Resumable 2-phase AMP training with atomic checkpointing
│   ├── evaluate.py               # Sensitivity, specificity, ROC-AUC, F1, and confusion matrices
│   ├── tune_thresholds.py        # Out-of-fold screening & max-F1 per-class threshold calibration
│   ├── explain.py                # Grad-CAM hooks, colormap overlays, and coarse spatial summaries
│   ├── report.py                 # Provider-agnostic RTL Arabic & LTR English HTML report generator
│   └── pipeline.py               # Unified end-to-end inference orchestrator for both models
└── requirements.txt              # Core training and inference dependencies
```

---

## Quickstart

### 1. Run the Web Application Locally

Install core dependencies plus the lightweight Keras-on-PyTorch and Gradio UI packages (no TensorFlow installation required):

```powershell
pip install -r requirements.txt
pip install "gradio>=4.0.0" "keras>=3.0.0" "h5py>=3.10.0"
python app.py
```

The Gradio app opens automatically at `http://127.0.0.1:7860`:
- **Tab 1 (External Eye):** Ready immediately if `best_eye_model.h5` is present in the project root.
- **Tab 2 (Retinal Fundus):** Activates automatically as soon as one or more trained `best_fold*.pt` checkpoints (and optional `thresholds.json`) are placed in `checkpoints_b2_384/` or `checkpoints/`.

### 2. Train & Calibrate the Fundus Model on Google Colab (Free T4 GPU)

1. Package the curated ODIR-5K subset locally (creates a ~289 MB archive of the 4,875 kept eyes + split CSVs):
   ```powershell
   python src/data/prepare_odir.py --config configs/config.yaml
   python src/data/package_colab.py --config configs/config.yaml --output vision_care_colab_data.zip
   ```
2. Upload `vision_care_colab_data.zip`, `src/`, `configs/`, `requirements.txt`, and `notebooks/colab_runner.ipynb` to `MyDrive/vision_care/` on Google Drive.
3. Open `colab_runner.ipynb` in Google Colab with a **T4 GPU** runtime and run the cells in sequence:
   ```bash
   # Train all 5 folds at 384x384 (automatically resumes from Drive if disconnected)
   python -m src.train --config configs/config_b2_384.yaml --folds 0 1 2 3 4 --checkpoint-dir "/content/drive/MyDrive/vision_care/checkpoints_b2_384"

   # Calibrate screening thresholds (target sensitivity >= 80%) on out-of-fold predictions
   python -m src.tune_thresholds --checkpoint-dir "/content/drive/MyDrive/vision_care/checkpoints_b2_384" --target-sens 0.80 --mode screening
   ```

---

## Known Limitations & Engineering Notes

- **Modality Separation:** Retinal fundus photographs and external anterior-eye photographs are fundamentally different imaging modalities and must be uploaded to their respective tabs; neither model performs out-of-distribution modality rejection.
- **External Eye Model Constraints (`best_eye_model.h5`):**
  - Uses a 4-class `softmax` output without a `Normal / Healthy` class, meaning probability mass is always distributed across the four conditions even on healthy eyes (low-confidence predictions `< 55%` are explicitly flagged).
  - Class label ordering defaults to alphabetical (`Cataract, Enophthalmos, Eye Strain, Proptosis`) because Keras `.h5` archives do not persist label names; ordering can be overridden directly in the UI and should be validated against reference images.
  - Formal sensitivity/specificity benchmarks are not reported for `best_eye_model.h5` due to the absence of an independent labeled external-eye test set.
- **Validation vs. Hold-Out Test Discipline:** Cross-validation metrics and tuned thresholds reflect out-of-fold development performance (`odir_dev_folds.csv`). The locked patient-level test set (`odir_test.csv`, 405 patients) remains untouched for final single-shot evaluation once model selection is complete.
- **Grad-CAM Scope:** Heatmaps reflect regions of highest gradient sensitivity in the convolutional feature maps rather than pixel-accurate clinical lesion segmentation.
