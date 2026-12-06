# Vision Care — AI Eye Screening (Educational PoC)

> **Not a medical device.** Educational / portfolio project. Outputs are a screening aid only,
> never a diagnosis. Always consult an ophthalmologist.

Two models behind one Gradio app:

| Tab | Input | Model | Outputs |
|---|---|---|---|
| 1. External eye | Photo of the eye from outside | `best_eye_model.h5` (Keras EfficientNetB0, 4-class softmax) | Cataract / Enophthalmos / Eye Strain / Proptosis |
| 2. Retinal fundus | Color fundus photo | PyTorch EfficientNet (multi-label, 5-fold ensemble) | DR / Glaucoma (suspected) / Normal |

Each tab returns (1) classification, (2) confidence, (3) Grad-CAM heatmap,
(4) a structured report in Arabic (RTL) or English.

## Project layout

```text
configs/            config.yaml (B0 @ 224 baseline), config_b2_384.yaml (B2 @ 384)
data/processed/     patient-level splits (dev folds + locked test set)
docs/               label_mapping.md (exact ODIR keyword -> label rules, data issues)
notebooks/          colab_runner.ipynb (training on free Colab T4)
src/data/           prepare_odir.py, preprocess.py, dataset.py, package_colab.py
src/models/         efficientnet.py (fundus), external_eye.py (loads best_eye_model.h5)
src/train.py        resumable 2-phase training (frozen head -> fine-tune), AMP
src/evaluate.py     sensitivity, specificity, AUC, F1, confusion matrix
src/tune_thresholds.py   per-class thresholds from out-of-fold predictions
src/explain.py      Grad-CAM + coarse, non-speculative spatial summary
src/report.py       template report (offline) or LLM (Gemini / OpenAI), grounded only in model output
src/pipeline.py     end-to-end inference for both models
app.py              Gradio UI
```

## Run the demo locally

```powershell
pip install -r requirements.txt
pip install "gradio>=4.0.0" "keras>=3.0.0" "h5py>=3.10.0"
python app.py          # opens http://127.0.0.1:7860
```

Run from the project root. The fundus tab activates automatically once trained
checkpoints are copied from Google Drive into `checkpoints_b2_384/`
(`best_fold*.pt` + `thresholds.json`).

## Train the fundus model (Colab)

See `notebooks/colab_runner.ipynb`. Upload `vision_care_colab_data.zip`, `src/`,
`configs/`, `requirements.txt` to `MyDrive/vision_care/`, select a T4 GPU, run cells
1-3, then the training cell. Training resumes automatically after a disconnect.

## Known limitations

- **External-eye model:** no "Normal" class (softmax always picks one of 4 diseases);
  class order is assumed alphabetical (not stored in the `.h5`) and should be
  checked with known example images; its accuracy has not been evaluated in this
  project (no labelled external-eye test set available).
- **Fundus model:** thresholds and best epoch are chosen on validation folds, so
  cross-validation numbers are slightly optimistic; the locked test set
  (`odir_test.csv`) gives the honest estimate and must only be used once at the end.
- Grad-CAM shows where the network looked, not confirmed lesions.
