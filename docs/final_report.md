# Final Report Outline — HAM10000 Skin Lesion Classification

> **Note:** This is a structured report outline populated strictly with verified facts, methods, and metrics observed in the repository artifacts. Unimplemented experiments and missing test evaluations are marked explicitly as gaps rather than filled with unsupported claims.

---

## 1. Introduction & Problem Statement
- Automated multi-class dermoscopic skin lesion classification across 7 diagnostic categories (`akiec`, `bcc`, `bkl`, `df`, `mel`, `nv`, `vasc`) on the HAM10000 dataset (10,015 images; 7,470 unique lesions).
- Core challenges: severe class imbalance (`nv` = 4,796/7,116 train images vs. `df`/`vasc` = 89/7,116 each), inter-class visual similarity (especially `mel`, `nv`, and `bkl`), dermoscopic artifacts (hair occlusion, dark borders/vignetting), and multi-image-per-lesion leakage risk.
- Secondary objective: Content-Based Image Retrieval (CBIR) to retrieve visually similar reference cases from the training gallery.

## 2. Dataset & Experimental Protocol
- **Splits:** 7-fold `StratifiedGroupKFold(random_state=42)` grouped by `lesion_id` -> Train (7,116 images / 5,335 lesions), Validation (1,458 images / 1,068 lesions), Test (1,441 images / 1,067 lesions). Zero lesion overlap verified.
- **Quality & Duplicate Audit:** 2 exact duplicate image pairs verified within the same split; per-image hair/vignette indicators stored in `data/prepared/metadata/image_quality.csv`.
- **Evaluation Metrics:** Accuracy, Balanced Accuracy, Macro-F1, Weighted-F1, per-class precision/recall/F1, and lesion-level mean-probability aggregation.

## 3. Methodology Overview
- **Implemented:**
  - Frozen ImageNet `EfficientNet-B0` 1,280-D embeddings + classical ML (`SVM`, `Random Forest` / OOB, `XGBoost`, `AdaBoost`, `Stacking`).
  - End-to-end / two-stage CNNs: `EfficientNet-B0` (2-stage) and `ConvNeXt-Tiny`.
  - Vision Transformer: `Swin-Tiny`.
  - Probability ensembling (`ConvNeXt-Tiny + Swin-Tiny` weight sweep) and `differential_evolution` class-multiplier optimization.
  - Cosine-similarity CBIR on frozen `EfficientNet-B0` embeddings.
- **Not Implemented / Incomplete (to report transparently):**
  - Classical handcrafted CV descriptors (HOG, LBP, HSV histograms) were planned in a section heading but not implemented.
  - Classical ML models, `EfficientNet-B0` fine-tuned, `Swin-Tiny`, and `ConvNeXt + Swin` ensemble were evaluated on **Validation only**; frozen **Test** evaluation was performed only for `ConvNeXt-Tiny` (baseline and class-adjusted).

## 4. Quantitative Results

### 4.1 Validation Comparison (1,458 images)
| Model | Accuracy | Balanced Accuracy | Macro-F1 |
|---|---:|---:|---:|
| Random Forest (OOB) | 0.6804 | 0.2333 | 0.2625 |
| AdaBoost | 0.6790 | 0.3189 | 0.3515 |
| Classical Stacking | 0.6948 | 0.5923 | 0.5071 |
| SVM (RBF) | 0.7407 | 0.5514 | 0.5361 |
| EfficientNet-B0 (Fine-tuned) | 0.6900 | 0.6312 | 0.5506 |
| XGBoost | 0.7757 | 0.5429 | 0.5725 |
| Swin-Tiny | 0.8100 | 0.7717 | 0.7132 |
| ConvNeXt + Swin (50/50) | **0.8546** | **0.8052** | 0.7804 |
| **ConvNeXt-Tiny** | 0.8525 | 0.7922 | **0.7895** |

*(Discussion point: Validation class-multiplier tuning raised ConvNeXt Macro-F1 to 0.7930 and 50/50 Ensemble Macro-F1 to 0.7917.)*

### 4.2 Frozen Test Results — ConvNeXt-Tiny (`results/metrics/convnext_test_*.csv`)
- **Image-Level Baseline (1,441 images):** Accuracy `0.8314`, Balanced Accuracy `0.6881`, Macro-F1 `0.6878`, Weighted-F1 `0.8354`.
- **Image-Level Class-Adjusted (1,441 images):** Accuracy `0.8293`, Balanced Accuracy `0.6942`, Macro-F1 `0.6929`, Weighted-F1 `0.8340`.
- **Lesion-Level Mean Aggregation (1,067 lesions):** Accuracy `0.8688`, Balanced Accuracy `0.7243`, Macro-F1 `0.7376`, Weighted-F1 `0.8712`.
- **Per-Class Test Highlights (Baseline Image-Level):** Strongest on `nv` (F1 `0.9206`, support 974), `vasc` (F1 `0.8500`, support 21), and `bcc` (F1 `0.8043`, support 89); lowest on `akiec` (F1 `0.5000`, support 34), `df` (F1 `0.5000`, support 9), and `mel` (F1 `0.5430`, support 146).

### 4.3 CBIR Retrieval Results (`results/metrics/cbir_*.csv`)
- **Query-averaged (1,458 queries vs 7,116 gallery):** `mAP = 0.5280`, `P@1 = 0.6742`, `P@5 = 0.6617`, `P@10 = 0.6524`, `R@5 = 0.0018`, `R@10 = 0.0035`.
- **Class-macro-averaged:** `Macro AP = 0.1906`, `Macro P@1 = 0.3453`, `Macro P@5 = 0.3357`, `Macro P@10 = 0.3224`.
- *(Observation: Per-class retrieval AP is highest for majority `nv` at `0.7482` and lower for rare classes such as `df` at `0.0223` and `vasc` at `0.0426`.)*

## 5. Error Analysis & Clinical Failure Modes (`results/metrics/convnext_error_analysis.csv`)
- **Total test errors (ConvNeXt-Tiny):** 243 / 1,441 images.
- **Top confusion pairs:** `nv -> bkl` (50), `nv -> mel` (47), `mel -> nv` (31), `mel -> bkl` (27), `bkl -> nv` (13).
- **Melanoma false negatives:** 67 / 146 melanoma test images misclassified (primarily as `nv` [31] and `bkl` [27]); at the lesion level, 41 / 83 melanoma lesions misclassified (19 as `nv`, 16 as `bkl`).
- **Confidence calibration:** Mean predicted confidence was `0.9430` on correct predictions vs `0.7802` on incorrect predictions.
- **Metadata & Image Quality Associations (observed on test set):**
  - Accuracy decreased with higher hair occlusion (`hair_frac` Q1 `0.9280` vs Q3 `0.7750` / Q4 `0.7778`), dark regions (`dark_frac` low `0.8668` vs high `0.7250`), presence of vignetting (`False` `0.8369` vs `True` `0.7297`), and older age groups (`0–20` `0.9459` vs `81+` `0.6452`).

## 6. Limitations & Future Work
1. Complete test-set evaluation for `Swin-Tiny` and the `ConvNeXt + Swin` ensemble to verify whether the validation gain (`80.52%` balanced accuracy) generalizes to `test.csv`.
2. Re-run CBIR using fine-tuned `ConvNeXt-Tiny` / `EfficientNet-B0` embeddings instead of frozen ImageNet features, and evaluate on `test.csv`.
3. Implement handcrafted descriptors (HOG, LBP, HSV) if classical feature baselines are required for comparison.
4. Recover or re-serialize missing `.joblib` classical models if classical inference is needed.
5. Address melanoma sensitivity (54.11% image recall / 50.60% lesion recall) via threshold calibration or cost-sensitive loss before any research deployment.

## 7. Ethical & Clinical Disclaimer
Experimental academic research system only; not intended for clinical diagnosis or medical advice.
