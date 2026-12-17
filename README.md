# HAM10000 Skin Lesion Classification

## 1. Project Title & Objective

**HAM10000 Skin Lesion Classification, Ensembling, Error Analysis, and Content-Based Image Retrieval (CBIR)**

This project investigates multi-class dermoscopic skin lesion classification and image retrieval on the **HAM10000** dataset across seven diagnostic categories, comparing classical machine learning over deep embeddings, fine-tuned convolutional neural networks (CNNs), a Vision Transformer (Swin-Tiny), probability/stacking ensembles, and cosine-similarity CBIR, with strict lesion-level split isolation to prevent data leakage.

---

## 2. Dataset Description

- **Dataset:** HAM10000 ("Human Against Machine with 10,000 training images")
- **Total images:** 10,015 dermoscopic RGB images (original dimensions `600 × 450`)
- **Unique lesions:** 7,470 (`lesion_id`)
- **Splits (lesion-grouped, zero overlap):**
  - **Train:** 7,116 images (5,335 unique lesions)
  - **Validation:** 1,458 images (1,068 unique lesions)
  - **Test (frozen):** 1,441 images (1,067 unique lesions)

Raw images are excluded from this repository. Prepared metadata, quality audits, and split manifests are stored in [data/prepared/](file:///c:/Users/QUBIX%20TECH/Desktop/skin-cancer-project/data/prepared/).

---

## 3. Seven Classification Categories

Class index order fixed across all models and checkpoints ([configs/class_names.json](file:///c:/Users/QUBIX%20TECH/Desktop/skin-cancer-project/configs/class_names.json)):

| Index | Code | Diagnostic Category | Train | Val | Test |
|---:|---|---|---:|---:|---:|
| 0 | `akiec` | Actinic keratoses / intraepithelial carcinoma | 230 | 63 | 34 |
| 1 | `bcc` | Basal cell carcinoma | 358 | 67 | 89 |
| 2 | `bkl` | Benign keratosis-like lesions | 772 | 159 | 168 |
| 3 | `df` | Dermatofibroma | 89 | 17 | 9 |
| 4 | `mel` | Melanoma | 782 | 185 | 146 |
| 5 | `nv` | Melanocytic nevi | 4,796 | 935 | 974 |
| 6 | `vasc` | Vascular lesions | 89 | 32 | 21 |

---

## 4. Dataset Preparation & Splitting Methodology

Recorded in [configs/preprocessing_config.json](file:///c:/Users/QUBIX%20TECH/Desktop/skin-cancer-project/configs/preprocessing_config.json) and [data/prepared/README.md](file:///c:/Users/QUBIX%20TECH/Desktop/skin-cancer-project/data/prepared/README.md):

- **Splitting:** 7-fold `StratifiedGroupKFold(random_state=42)` grouped by `lesion_id` (`fold 0` = test, `fold 1` = validation, remaining folds = train). Zero lesion overlap across splits.
- **Metadata & Quality Audits:** Age `0` flagged as missing (`age_zero` / `age_missing`, without master imputation); image quality attributes (`dark_frac`, `corner_dark`, `has_vignette`, `hair_frac`, `high_hair_candidate`, `hair_level`) audited at `300 × 225` while leaving original `600 × 450` images unmodified.
- **Duplicate Check:** 2 exact duplicate image pairs identified in [duplicate_report.csv](file:///c:/Users/QUBIX%20TECH/Desktop/skin-cancer-project/data/prepared/metadata/duplicate_report.csv) and verified to remain within the same split (`same_split=True`).

---

## 5. Implemented Methodological Families

Based on [METHODOLOGY_AUDIT.md](file:///c:/Users/QUBIX%20TECH/Desktop/skin-cancer-project/docs/METHODOLOGY_AUDIT.md):

1. **Deep Feature Extraction + Classical ML:** 1,280-D embeddings extracted from frozen ImageNet-pretrained `EfficientNet-B0` (`classifier = nn.Identity()`) paired with RBF `SVC`, `RandomForestClassifier` (and OOB), `XGBClassifier`, `AdaBoostClassifier`, and a 5-fold `StackingClassifier`. *(Note: handcrafted CV descriptors such as HOG, LBP, and HSV histograms were **not** implemented.)*
2. **Fine-Tuned CNNs:** Two-stage fine-tuned `EfficientNet-B0` and end-to-end fine-tuned `ConvNeXt-Tiny` with inverse-frequency balanced class weights.
3. **Vision Transformer:** Fine-tuned `Swin-Tiny` (`swin_t`) on validation split.
4. **Probability Ensembling & Post-Processing:** Validation probability blending sweep (`ConvNeXt-Tiny` + `Swin-Tiny`) and `differential_evolution` per-class probability multipliers.
5. **Content-Based Image Retrieval (CBIR):** L2-normalized cosine similarity retrieval using frozen ImageNet `EfficientNet-B0` embeddings (train gallery vs validation queries).
6. **Error Analysis & Lesion-Level Aggregation:** Subgroup error analysis (confidence, demographics, localization, hair occlusion, vignetting) and mean-probability aggregation per `lesion_id`.

---

## 6. Models and Experiments

| Experiment / Model | Features / Input | Evaluation Split(s) | Checkpoint / Output |
|---|---|---|---|
| `EfficientNet-B0 + SVM` | Frozen 1,280-D embeddings | Validation | `results/metrics/experiment_A_results.csv` |
| `EfficientNet-B0 + Random Forest (OOB)` | Frozen 1,280-D embeddings | Train (OOB), Validation | `results/metrics/classical_experiments/random_forest_oob_*` |
| `EfficientNet-B0 + XGBoost` | Frozen 1,280-D embeddings | Validation | `results/metrics/experiment_A_results.csv` |
| `EfficientNet-B0 + AdaBoost` | Frozen 1,280-D embeddings | Validation | `results/metrics/classical_experiments/adaboost_*` |
| `Classical Stacking` (RF + ET + LR -> LR) | Frozen 1,280-D embeddings | Validation | `results/metrics/classical_experiments/stacking_*` |
| `EfficientNet-B0` (2-Stage Fine-Tune) | `224 × 224` RGB images | Validation | `best_head_model.pth`, `best_finetuned_model.pth` |
| `ConvNeXt-Tiny` | `224 × 224` RGB images | Validation & Frozen Test | `best_convnext_tiny.pth`, `convnext_test_*` |
| `Swin-Tiny` | `224 × 224` RGB images | Validation only | `best_swin_tiny.pth`, `swin_training_history.csv` |
| `ConvNeXt + Swin` (50/50 Blend) | Validation probabilities | Validation only | `ensemble_comparison.csv` |
| `ConvNeXt` Class-Adjusted | Test probabilities × multipliers | Validation & Frozen Test | `final_candidate_test_comparison.csv` |

---

## 7. Evaluation Methodology

- **Primary Metrics:** Accuracy, Balanced Accuracy (macro recall), Macro-F1, and Weighted-F1 to reflect severe class imbalance (`nv` = 67.4% of train, `df` & `vasc` = 1.25% each).
- **Model Selection Protocol:** All hyperparameter tuning, ensemble weight searches, and class-multiplier optimization were performed strictly on the validation set (1,458 images).
- **Lesion-Level Aggregation:** For each `lesion_id` in the frozen test set (1,067 lesions across 1,441 images), predicted class probabilities across all images of that lesion are averaged (`mean`) prior to `argmax`.
- **CBIR Metrics:** `mAP`, `Precision@1`, `Precision@5`, `Precision@10`, `Recall@5`, and `Recall@10` computed both query-averaged and class-macro-averaged.

---

## 8. Main Results (Verified)

### Validation Set Comparison (1,458 images)

Sources: [final_model_comparison.csv](file:///c:/Users/QUBIX%20TECH/Desktop/skin-cancer-project/results/metrics/final_model_comparison.csv), [all_models_validation_comparison.csv](file:///c:/Users/QUBIX%20TECH/Desktop/skin-cancer-project/results/metrics/all_models_validation_comparison.csv), [ensemble_comparison.csv](file:///c:/Users/QUBIX%20TECH/Desktop/skin-cancer-project/results/metrics/ensemble_comparison.csv).

| Model | Accuracy (%) | Balanced Accuracy (%) | Macro-F1 (%) |
|---|---:|---:|---:|
| Random Forest (OOB) | 68.04 | 23.33 | 26.25 |
| AdaBoost | 67.90 | 31.89 | 35.15 |
| Stacking (RF + ExtraTrees + LR) | 69.48 | 59.23 | 50.71 |
| SVM (RBF) | 74.07 | 55.14 | 53.61 |
| EfficientNet-B0 (Fine-tuned Stage 2) | 69.00 | 63.12 | 55.06 |
| XGBoost | 77.57 | 54.29 | 57.25 |
| Swin-Tiny | 81.00 | 77.17 | 71.32 |
| ConvNeXt + Swin (50/50 Blend) | **85.46** | **80.52** | 78.04 |
| **ConvNeXt-Tiny** | 85.25 | 79.22 | **78.95** |

### Frozen Test Set Evaluation — ConvNeXt-Tiny

Sources: [convnext_test_metrics.csv](file:///c:/Users/QUBIX%20TECH/Desktop/skin-cancer-project/results/metrics/convnext_test_metrics.csv), [final_candidate_test_comparison.csv](file:///c:/Users/QUBIX%20TECH/Desktop/skin-cancer-project/results/metrics/final_candidate_test_comparison.csv), [convnext_lesion_level_metrics.csv](file:///c:/Users/QUBIX%20TECH/Desktop/skin-cancer-project/results/metrics/convnext_lesion_level_metrics.csv).

| Evaluation Level | Scope | Accuracy (%) | Balanced Accuracy (%) | Macro-F1 (%) | Weighted-F1 (%) |
|---|---|---:|---:|---:|---:|
| **Image-level (Baseline)** | 1,441 images | **83.14** | 68.81 | 68.78 | **83.54** |
| **Image-level (Class-Adjusted)** | 1,441 images | 82.93 | **69.42** | **69.29** | 83.40 |
| **Lesion-level (Mean Prob.)** | 1,067 lesions | **86.88** | **72.43** | **73.76** | **87.12** |

### CBIR Retrieval (Frozen EfficientNet-B0 Embeddings, 1,458 Val Queries vs 7,116 Train Gallery)

Sources: [cbir_summary.csv](file:///c:/Users/QUBIX%20TECH/Desktop/skin-cancer-project/results/metrics/cbir_summary.csv), [cbir_macro_metrics.csv](file:///c:/Users/QUBIX%20TECH/Desktop/skin-cancer-project/results/metrics/cbir_macro_metrics.csv).

| Aggregation | mAP / Macro AP | Precision@1 | Precision@5 | Precision@10 |
|---|---:|---:|---:|---:|
| Query-averaged | 0.5280 | 0.6742 | 0.6617 | 0.6524 |
| Class-macro-averaged | 0.1906 | 0.3453 | 0.3357 | 0.3224 |

---

## 9. Project Structure

```text
HAM10000-Skin-Lesion-Classification/
├── README.md
├── requirements.txt
├── .gitignore
├── configs/
│   ├── class_names.json
│   └── preprocessing_config.json
├── data/
│   └── prepared/                   # Metadata, quality audit, and lesion-wise split CSVs
├── notebooks/
│   ├── person1_data_preparation.ipynb
│   ├── person2_traditional_ml.ipynb
│   ├── person3_deep_learning.ipynb
│   ├── person4_transformer_ensemble.ipynb
│   └── person5_evaluation_cbir.ipynb
├── src/
│   ├── common/                     # Constants, seeds, device helpers
│   ├── data/                       # Dataset class, image lookup, split checks, transforms
│   ├── classical_ml/               # EfficientNet feature extractor & sklearn/XGBoost builders
│   ├── deep_learning/              # EfficientNet-B0, ConvNeXt-Tiny & training loops
│   ├── transformers/               # Swin-Tiny & probability ensemble optimization
│   ├── evaluation/                 # Metrics, plots, error analysis, lesion aggregation
│   └── cbir/                       # Cosine-similarity image retrieval & mAP/P@K
├── results/
│   ├── figures/                    # Confusion matrix PNGs
│   ├── metrics/                    # Metric CSVs, training histories, error analysis
│   ├── predictions/                # Saved .npz (git-ignored) and .csv prediction tables
│   ├── model_artifacts/            # .pth checkpoints (git-ignored)
│   └── feature_artifacts/          # Extracted .npz embeddings (git-ignored)
└── docs/
    ├── FILE_INVENTORY.md
    ├── METHODOLOGY_AUDIT.md
    ├── TEAM_DIVISION.md
    ├── ORGANIZATION_REPORT.md
    ├── methodology.md
    ├── final_report.md
    └── handoff/MODEL_INFO.txt
```

---

## 10. Installation Instructions

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

---

## 11. How to Run the Notebooks

1. Download the original HAM10000 images from Kaggle (`kmader/skin-cancer-mnist-ham10000`) or Harvard Dataverse (`doi:10.7910/DVN/DBW86T`), keeping `HAM10000_images_part_1/` and `HAM10000_images_part_2/`.
2. Set `KAGGLE_USERNAME` and `KAGGLE_KEY` in environment variables if downloading via Kaggle CLI inside `person1_data_preparation.ipynb` (never hardcode API keys).
3. Run notebooks in order (`person1` -> `person2` -> `person3` -> `person4` -> `person5`), updating `PROJECT_DIR` / `PREPARED_DIR` paths if running locally instead of Google Colab.
4. Note that `person5_evaluation_cbir.ipynb` can run directly from saved predictions (`results/predictions/`), embeddings (`results/feature_artifacts/`), and `data/prepared/splits/` without raw images.

---

## 12. How to Load the Trained ConvNeXt-Tiny Model

If `results/model_artifacts/best_convnext_tiny.pth` is present locally, use [src/deep_learning/models.py](file:///c:/Users/QUBIX%20TECH/Desktop/skin-cancer-project/src/deep_learning/models.py):

```python
from PIL import Image
import torch
from torchvision.models import ConvNeXt_Tiny_Weights
from src.common import CLASS_NAMES, get_device
from src.deep_learning import load_convnext_checkpoint

device = get_device()
model, checkpoint = load_convnext_checkpoint(
    "results/model_artifacts/best_convnext_tiny.pth",
    device=device,
    num_classes=len(CLASS_NAMES),
)
preprocess = ConvNeXt_Tiny_Weights.DEFAULT.transforms()

image = Image.open("path/to/lesion.jpg").convert("RGB")
tensor = preprocess(image).unsqueeze(0).to(device)
with torch.inference_mode():
    probs = torch.softmax(model(tensor), dim=1).squeeze(0).cpu().numpy()
```

---

## 13. Team Responsibilities

See [TEAM_DIVISION.md](file:///c:/Users/QUBIX%20TECH/Desktop/skin-cancer-project/docs/TEAM_DIVISION.md) for the exact cell-by-cell assignment across Persons 1–5 and documented cell overlaps.

---

## 14. Dataset Source & License

- **Source:** Tschandl, P., Rosendahl, C., & Kittler, H. (2018). *The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions.* Scientific Data, 5, 180161.
- **Harvard Dataverse:** https://doi.org/10.7910/DVN/DBW86T
- **Kaggle Mirror:** https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000
- **Dataset License:** `CC-BY-NC-SA-4.0` (as reported by Kaggle metadata in `Skin Cancer.ipynb`).

---

## 15. Academic Research Disclaimer

This software, trained weights, and experimental outputs are provided strictly for **academic research and educational purposes**. The models are **not clinically validated** and **must not** be used for medical diagnosis, clinical decision-making, or patient triage. Predictions represent experimental AI outputs, not medical advice.
