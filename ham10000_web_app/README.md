# HAM10000 Skin Lesion Classification – Web Demo

Streamlit app that runs the project's trained **ConvNeXt-Tiny** checkpoint (`best_convnext_tiny.pth`) on an
uploaded dermoscopic image and shows the probability for each of the seven HAM10000 categories.

> **Academic research prototype. Not a medical device.** It must not be used to diagnose skin cancer or make
> medical decisions. Predictions may be incorrect. Consult a qualified dermatologist.

## Install and run

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

* Checkpoint expected at `checkpoints/best_convnext_tiny.pth` (override with env var `HAM10000_CHECKPOINT`).
* CPU or CUDA is chosen automatically (`torch.cuda.is_available()`).
* Uploads are processed in memory only; the app never writes them to disk.
* Tested with Python 3.12, torch 2.16.0, torchvision 0.29.2, streamlit 1.68.0, plotly 7.2.0 (CPU only; CUDA path untested).

## What was taken from the training notebook (nothing guessed)

| Item | Value | Source |
|---|---|---|
| Architecture | `torchvision.models.convnext_tiny`, `classifier[2] = Linear(768, 7)` | notebook cells 80/84, checkpoint tensor shapes |
| Checkpoint format | dict: `epoch`, `model_state_dict`, `classes`, `val_macro_f1` (state dict, not a full model) | inspected file; loads with `weights_only=True`, `strict=True` |
| Class order | `akiec, bcc, bkl, df, mel, nv, vasc` | notebook, checkpoint `classes`, `class_names.json` (all agree) |
| Eval preprocessing | `ConvNeXt_Tiny_Weights.DEFAULT.transforms()` = RGB → resize 236 (bilinear) → centre-crop 224 → ImageNet mean/std | notebook cells 80 and 84 |
| Output | raw logits → softmax | head is a bare `nn.Linear` |

No EXIF rotation, extra resizing or test-time augmentation is applied, because training/evaluation did none.
Inference is fp32 by default (the notebook used fp16 autocast on a GPU), so differences around 1e-3 versus the saved
probabilities are plausible.

## Project layout

```
app.py                  Streamlit entry point (navigation)
views/                  home.py, analyze.py, model_info.py, common.py
model/                  constants.py, architecture.py, preprocessing.py, inference.py
assets/                 logo, class_names.json, metrics/ (CSVs + confusion matrix from the notebook)
checkpoints/            best_convnext_tiny.pth
tests/test_pipeline.py  automated checks (pytest -q)
scripts/verify_against_saved.py   compare against convnext_test_predictions.npz
```

## Verification

```bash
pytest -q        # checkpoint layout, class order, transform spec, 7 probabilities summing to 1,
                 # determinism, odd image sizes, invalid uploads, bad checkpoints
```

**Comparison against your saved test predictions** (needs files not in the hand-off zip):

```bash
python scripts/verify_against_saved.py \
    --npz convnext_test_predictions.npz \
    --test-csv ham10000_prepared/splits/test.csv \
    --images-dir /path/to/HAM10000 --n 100        # --n 0 = all 1,441 test images
```

It sends each raw image file through the app's own loader + model and reports the maximum probability difference
and argmax agreement versus the saved probabilities.

## Limitations (see also the *Model Information* page)

Melanoma recall on the test set is only ~54%; small classes (df: 9, vasc: 21 test images) give noisy metrics;
probabilities are not calibrated; the model saw only HAM10000-style dermoscopic images; it scores one image at a
time and does **no** lesion-level aggregation.
