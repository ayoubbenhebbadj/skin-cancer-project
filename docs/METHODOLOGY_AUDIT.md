# Methodology Audit — HAM10000 Skin Lesion Classification

This document audits every methodological area in the project based strictly on code inspection and verified saved outputs in [Skin Cancer.ipynb](file:///c:/Users/QUBIX%20TECH/Desktop/skin-cancer-project/all%20files/Colab_Notebooks/Skin%20Cancer.ipynb) and `all files/HAM10000_Project/`. No method is claimed as implemented based solely on headings or filenames.

---

## Summary Audit Matrix

| Area / Method | Implemented? | Source Location | Inputs | Outputs / Saved Results | Status |
|---|---|---|---|---|---|
| **Data Prep & Cleaning** | **Partial** (verification & loading implemented; generation scripts absent) | `Skin Cancer.ipynb` cells 2, 6–13, 152, 161–162; pre-built outputs in `ham10000_prepared/` | Kaggle `kmader/skin-cancer-mnist-ham10000` + pre-built `ham10000_prepared.zip` | `metadata_clean.csv`, `metadata_final.csv`, `image_quality.csv`, `duplicate_report.csv`, `preprocessing_config.json`, `train/val/test.csv` | **Pre-built artifacts complete; generation code missing** |
| **HOG Descriptor** | **No** | Cell 85 heading (`# classical Descriptors`) only | — | None | **Not implemented** |
| **LBP Descriptor** | **No** | Cell 85 heading only | — | None | **Not implemented** |
| **HSV Histograms** | **No** | Cell 85 heading only | — | None | **Not implemented** |
| **EfficientNet-B0 Feature Extraction** | **Yes** | `Skin Cancer.ipynb` cells 15–24 | `train.csv` (7,116), `val.csv` (1,458) + raw JPGs | `efficientnet_features_train.npz` `(7116, 1280)`, `efficientnet_features_val.npz` `(1458, 1280)` | **Complete** (Train + Val; Test not extracted) |
| **SVM (RBF)** | **Yes** | `Skin Cancer.ipynb` cells 25–31 | 1280-D EfficientNet-B0 features | `experiment_A_results.csv` (Val Acc=0.7407, BalAcc=0.5514, Macro-F1=0.5361) | **Complete on Val** (No Test; model not saved) |
| **Random Forest (and RF OOB)** | **Yes** | `Skin Cancer.ipynb` cells 32–36 (Run 1) & cell 139 (Run 2 OOB) | 1280-D EfficientNet-B0 features | `experiment_A_results.csv`, `classical_experiments/random_forest_oob_*` (Val Acc=0.6804, BalAcc=0.2333, Macro-F1=0.2625) | **Complete on Val** (`.joblib` missing locally; no Test) |
| **XGBoost** | **Yes** | `Skin Cancer.ipynb` cells 37–44 | 1280-D EfficientNet-B0 features + balanced sample weights | `experiment_A_results.csv` (Val Acc=0.7757, BalAcc=0.5429, Macro-F1=0.5725) | **Complete on Val** (No Test; model not saved) |
| **AdaBoost** | **Yes** | `Skin Cancer.ipynb` cell 139 (initial) & cell 140 (corrected) | 1280-D EfficientNet-B0 features | `classical_experiments/adaboost_*` (Val Acc=0.6790, BalAcc=0.3189, Macro-F1=0.3515) | **Complete on Val** (`.joblib` missing locally; no Test) |
| **Stacking Ensemble (Classical)** | **Yes** | `Skin Cancer.ipynb` cell 139 (initial) & cell 141 (executed) | 1280-D EfficientNet-B0 features | `classical_experiments/stacking_*` (Val Acc=0.6948, BalAcc=0.5923, Macro-F1=0.5071) | **Complete on Val** (`.joblib` missing locally; no Test) |
| **EfficientNet-B0 (2-Stage Fine-Tuning)** | **Yes** | `Skin Cancer.ipynb` cells 45–74 | Raw images + `train.csv` / `val.csv` | `best_head_model.pth`, `best_finetuned_model.pth`, `stage1_training_history.csv`, `stage2_training_history.csv` (Val Acc=0.6900, BalAcc=0.6312, Macro-F1=0.5506) | **Complete on Val** (No Test) |
| **ConvNeXt-Tiny** | **Yes** | `Skin Cancer.ipynb` cells 79–81, 84, 106–114, 164–169 | Raw images + `train.csv` / `val.csv` / `test.csv` | `best_convnext_tiny.pth`, histories, reports, `convnext_test_predictions.npz`, Test metrics (Acc=0.8314, BalAcc=0.6881, Macro-F1=0.6878) | **Complete (Train + Val + Test)** |
| **Swin-Tiny** | **Yes** | `Skin Cancer.ipynb` cells 82–83 | Raw images + `train.csv` / `val.csv` | `best_swin_tiny.pth`, `swin_training_history.csv`, `validation_probabilities.npz` (Val Acc=0.8100, BalAcc=0.7717, Macro-F1=0.7132) | **Complete on Val; Incomplete on Test** (no test probs saved) |
| **ConvNeXt + Swin Ensemble** | **Partial** | `Skin Cancer.ipynb` cells 83, 117–121 | `validation_probabilities.npz` (Val); `convnext_test_predictions.npz` (Test) | `ensemble_comparison.csv`, `optimized_ensemble_weights_validation.csv` (Val 50/50 Acc=0.8546, BalAcc=0.8052, Macro-F1=0.7804); `final_candidate_test_comparison.csv` (ConvNeXt only) | **Complete on Val; Incomplete on Test** (Swin test probs missing) |
| **CBIR (Cosine Similarity)** | **Yes** | `Skin Cancer.ipynb` cells 91–92, 98–104 (setup in cell 75 unused) | `efficientnet_features_train.npz` (gallery) & `efficientnet_features_val.npz` (queries) | `cbir_query_results.csv`, `cbir_summary.csv` (mAP=0.5280, P@1=0.6742), `cbir_class_metrics.csv`, `cbir_macro_metrics.csv` (Macro AP=0.1906) | **Complete** (uses frozen ImageNet EfficientNet-B0 features) |
| **Image & Lesion-Level Evaluation** | **Yes** | `Skin Cancer.ipynb` cells 84, 106–114, 164–169 | `convnext_test_predictions.npz` + `test.csv` | `convnext_error_analysis.csv` (243 errors), `convnext_melanoma_false_negatives.csv` (67), `convnext_lesion_level_metrics.csv` (Acc=0.8688, BalAcc=0.7243, Macro-F1=0.7376), `convnext_lesion_level_predictions.csv` | **Complete for ConvNeXt-Tiny** |

---

## Detailed Method-by-Method Findings

### 1. Data Preparation and Cleaning
- **What exists in the workspace:** Pre-built outputs under `all files/HAM10000_Project/ham10000_prepared/` (and `ham10000_prepared.zip`):
  - `metadata_clean.csv` & `metadata_final.csv`: 10,015 rows, 21 columns (`image_id`, `lesion_id`, `group`, `dx`, `age`, `sex`, `localization`, `split`, `is_clean`, `dx_type`, `age_missing`, `age_zero`, `loc_unknown`, `dark_frac`, `corner_dark`, `has_vignette`, `hair_frac`, `high_hair_candidate`, `hair_level`, `age_raw`, `relative_path`).
  - `duplicate_report.csv`: records 2 exact duplicate image pairs (`same_split=True` for both).
  - `image_quality.csv`: quality metrics for 10,015 images computed at audit resize `300×225` (`preprocessing_config.json`).
  - `splits/`: `StratifiedGroupKFold(n_splits=7, random_state=42)` grouped by `lesion_id`: `train.csv` (7,116 images / 5,335 lesions), `val.csv` (1,458 images / 1,068 lesions, fold 1), `test.csv` (1,441 images / 1,067 lesions, fold 0).
- **What is actually implemented in code:** `Skin Cancer.ipynb` (cells 2–13, 152, 161–162) extracts `ham10000_prepared.zip`, downloads the raw Kaggle archive, resolves the duplicated uppercase/lowercase folders inside the Kaggle unzip (`20,030` files -> `10,015` unique `ISIC_*` images), and verifies zero `image_id` and zero `lesion_id` overlap across splits.
- **Gap:** The upstream notebook/script that originally ran `StratifiedGroupKFold`, computed `hair_frac`/`dark_frac`/`corner_dark`, and produced `metadata_final.csv` is **not present** in the repository.

### 2. Classical Computer Vision Descriptors (HOG, LBP, HSV Histograms)
- **Audit result:** **Not implemented.**
- Cell 85 contains only the markdown heading `# classical Descriptors`. Cells 86–92 immediately mount Google Drive, inspect `efficientnet_features_train.npz` and `efficientnet_features_val.npz`, and set up L2-normalized EfficientNet-B0 embeddings for CBIR. No OpenCV (`cv2`), `scikit-image` (`hog`, `local_binary_pattern`), or HSV color histogram code exists anywhere in the project.

### 3. Classical Machine Learning (on Frozen EfficientNet-B0 Embeddings)
All classical ML models operate on **1,280-D feature vectors** extracted from frozen ImageNet-pretrained `efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT)` (`classifier = nn.Identity()`, `EfficientNet_B0_Weights.DEFAULT.transforms()` -> resize 256, center crop 224, ImageNet mean/std).
- **SVM** (cells 26–31): `Pipeline([StandardScaler(), SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced")])`. Validation: Accuracy `0.7407`, Balanced Accuracy `0.5514`, Macro-F1 `0.5361`. Saved in `experiment_A_results.csv`.
- **Random Forest & Random Forest OOB** (cells 32–36 & cell 139): `RandomForestClassifier(n_estimators=500, max_features="sqrt", min_samples_leaf=2, class_weight="balanced_subsample", bootstrap=True, oob_score=True, random_state=42)`. OOB Train: Accuracy `0.7178`, Balanced Accuracy `0.2467`, Macro-F1 `0.2814`. Validation: Accuracy `0.6804`, Balanced Accuracy `0.2333`, Macro-F1 `0.2625`, Weighted-F1 `0.5925`. Saved in `experiment_A_results.csv` and `classical_experiments/random_forest_oob_*`.
- **XGBoost** (cells 37–44): `XGBClassifier(n_estimators=500, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, objective="multi:softprob", num_class=7, eval_metric="mlogloss", random_state=42, tree_method="hist")` with `compute_sample_weight("balanced", y_train)`. Validation: Accuracy `0.7757`, Balanced Accuracy `0.5429`, Macro-F1 `0.5725`. Saved in `experiment_A_results.csv`.
- **AdaBoost** (cell 139 initial, cell 140 corrected): Cell 140 trained `AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=2, random_state=42), n_estimators=100, learning_rate=0.5, random_state=42)`. Validation: Accuracy `0.6790`, Balanced Accuracy `0.3189`, Macro-F1 `0.3515`, Weighted-F1 `0.6510`. Saved in `classical_experiments/adaboost_*`.
- **Missing local artifacts:** `.joblib` model files written to Drive in cells 139–141 (`random_forest_oob_model.joblib`, `adaboost_model.joblib`, `stacking_model.joblib`) are not included in `all files/`. None of the classical ML models were evaluated on `test.csv`.

### 4. Deep Learning (CNNs)
- **EfficientNet-B0 (Two-Stage Fine-Tuning)** (cells 45–74):
  - Architecture: `efficientnet_b0(weights=DEFAULT)`, `classifier = Sequential(Dropout(0.3), Linear(1280, 7))`.
  - Loss: `CrossEntropyLoss` with balanced class weights (`compute_class_weight("balanced")`).
  - Stage 1 (5 epochs, head only, `AdamW(lr=1e-3, weight_decay=1e-4)`): Best val Macro-F1 `0.4722` (Epoch 5), saved `best_head_model.pth` & `stage1_training_history.csv`.
  - Stage 2 (8 epochs, unfreeze `features[6:]` + classifier = 3,164,707 trainable params, `AdamW` with `backbone_lr=1e-5`, `head_lr=1e-4`, `ReduceLROnPlateau(mode="max", factor=0.5, patience=2)`, `PATIENCE=4`): Best val Accuracy `0.6900`, Balanced Accuracy `0.6312`, Macro-F1 `0.5506` (Epoch 8), saved `best_finetuned_model.pth` & `stage2_training_history.csv`. Not evaluated on test set.
- **ConvNeXt-Tiny** (cells 79–81, 84):
  - Architecture: `convnext_tiny(weights=ConvNeXt_Tiny_Weights.DEFAULT)`, `classifier[2] = Linear(768, 7)`.
  - Training: `BATCH_SIZE=16`, `EPOCHS=10`, `PATIENCE=4`, `SEED=42`, `AdamW(lr=1e-4, weight_decay=1e-4)`, `ReduceLROnPlateau(mode="max", factor=0.5, patience=2, min_lr=1e-7)`, AMP fp16, class-weighted `CrossEntropyLoss`, augmentation (`Resize(256)`, `RandomResizedCrop(224, scale=(0.85,1.0), ratio=(0.95,1.05))`, HFlip, VFlip, `RandomRotation(20)`, `ColorJitter(0.10, 0.10, 0.05)`).
  - Best Validation (Epoch 9): Accuracy `0.8525`, Balanced Accuracy `0.7922`, Macro-F1 `0.7895`, Weighted-F1 `0.8557`.
  - Frozen Test (1,441 images): Accuracy `0.8314` (`83.1367%`), Balanced Accuracy `0.6881` (`68.8099%`), Macro-F1 `0.6878` (`68.7799%`), Weighted-F1 `0.8354`.

### 5. Transformers
- **Swin-Tiny** (cell 82):
  - Architecture: `swin_t(weights=Swin_T_Weights.DEFAULT)`, `head = Linear(768, 7)`.
  - Training: `BATCH_SIZE=16`, `EPOCHS=8`, `PATIENCE=3`, `SEED=42`, `AdamW(lr=1e-4, weight_decay=1e-4)`, `ReduceLROnPlateau`, AMP fp16, class-weighted `CrossEntropyLoss`, same augmentation recipe using `Swin_T_Weights.DEFAULT` normalization stats.
  - Best Validation (Epoch 7): Accuracy `0.8100`, Balanced Accuracy `0.7717`, Macro-F1 `0.7132`, Weighted-F1 `0.8197`.
  - Saved: `best_swin_tiny.pth`, `swin_training_history.csv`, and `swin_probs` in `validation_probabilities.npz`.
  - **Gap:** Never evaluated on `test.csv`.

### 6. Ensemble Methods
- **Classical Stacking** (cell 141):
  - `StackingClassifier` on 1280-D EfficientNet-B0 features: base estimators `RandomForestClassifier(150)`, `ExtraTreesClassifier(150)`, `Pipeline(StandardScaler(), LogisticRegression(max_iter=1500, class_weight="balanced"))`; meta-estimator `LogisticRegression(max_iter=2000, class_weight="balanced")`; `cv=5`, `stack_method="predict_proba"`.
  - Validation: Accuracy `0.6948`, Balanced Accuracy `0.5923`, Macro-F1 `0.5071`, Weighted-F1 `0.7193`. Saved in `classical_experiments/stacking_*`.
- **ConvNeXt + Swin Probability Ensemble** (cells 83, 117–121):
  - Validation weight sweep (`ensemble_comparison.csv` step 0.1, `optimized_ensemble_weights_validation.csv` step 0.02): 50/50 blend achieved Accuracy `0.8546`, Balanced Accuracy `0.8052`, Macro-F1 `0.7804`, Weighted-F1 `0.8575`. Optimizing strictly for Macro-F1 selected `conv=0.92, swin=0.08` (`0.7895`, tied with ConvNeXt alone).
  - Class-specific multiplier tuning via `scipy.optimize.differential_evolution` (bounds `[0.75, 1.50]`, cells 119–120): improved validation Macro-F1 to `0.7930` (ConvNeXt) and `0.7917` (50/50 ensemble). On test (cell 121, `final_candidate_test_comparison.csv`), `ConvNeXt class-adjusted` scored Accuracy `0.8293`, Balanced Accuracy `0.6942`, Macro-F1 `0.6929`.
  - **Gap:** `ConvNeXt + Swin` was **not evaluated on the test set** because Swin test probabilities were never saved.

### 7. CBIR (Content-Based Image Retrieval)
- **Implemented & Complete** (cells 91–92, 98–104):
  - Uses frozen ImageNet EfficientNet-B0 1280-D embeddings (`efficientnet_features_train.npz` as 7,116-image gallery, `efficientnet_features_val.npz` as 1,458-image query set). Note: cell 75 built data loaders for fine-tuned retrieval, but cells 91–104 used the frozen ImageNet features instead.
  - L2 normalization (`sklearn.preprocessing.normalize`), cosine similarity (`X_queries @ X_gallery.T`), explicit exclusion of `same_lesion` pairs (0 excluded because splits are lesion-disjoint), diagnosis-match relevance (`train_labels == val_labels`).
  - Micro/query-averaged (`cbir_summary.csv`): `mAP = 0.5280`, `P@1 = 0.6742`, `P@5 = 0.6617`, `P@10 = 0.6524`, `R@5 = 0.0018`, `R@10 = 0.0035`.
  - Macro-averaged across 7 classes (`cbir_macro_metrics.csv`): `AP = 0.1906`, `P@1 = 0.3453`, `P@5 = 0.3357`, `P@10 = 0.3224`, `R@5 = 0.0042`, `R@10 = 0.0079`.

### 8. Image-Level and Lesion-Level Evaluation
- **Implemented & Complete for ConvNeXt-Tiny on frozen Test set (`test.csv`)**:
  - Image-level (1,441 images, cell 84 & 165): Accuracy `0.8314`, Balanced Accuracy `0.6881`, Macro-F1 `0.6878`, Weighted-F1 `0.8354`.
  - Error analysis (cells 108–113, 166): 243 misclassifications analyzed across confidence, age, sex, localization, hair occlusion (`hair_frac`, `hair_level`), and vignetting (`dark_frac`, `has_vignette`). 67/146 melanoma test images missed (`convnext_melanoma_false_negatives.csv`), most frequently confused with `nv` (31) and `bkl` (27).
  - Lesion-level aggregation (1,067 unique lesions, cells 114 & 167–169): Mean predicted class probabilities per `lesion_id`, argmax prediction -> Accuracy `0.8688` (`86.8791%`), Balanced Accuracy `0.7243` (`72.4279%`), Macro-F1 `0.7376` (`73.7555%`), Weighted-F1 `0.8712`. Reproducibility verified against `convnext_lesion_level_predictions.csv` within `2.98e-8`.
