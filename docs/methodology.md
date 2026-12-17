# Experimental Methodology — HAM10000 Skin Lesion Classification

This document describes the **actual implemented experimental pipeline** verified in [Skin Cancer.ipynb](file:///c:/Users/QUBIX%20TECH/Desktop/skin-cancer-project/all%20files/Colab_Notebooks/Skin%20Cancer.ipynb) and `src/`. Any methods not implemented in code are explicitly noted.

---

## 1. Data Preparation & Leakage Prevention

- **Dataset:** HAM10000 (10,015 RGB dermoscopic images, `600 × 450`, 7,470 unique `lesion_id` values across 7 classes: `akiec`, `bcc`, `bkl`, `df`, `mel`, `nv`, `vasc`).
- **Pre-built Split Protocol (`configs/preprocessing_config.json`):**
  - 7-fold `StratifiedGroupKFold(random_state=42)` grouped by `lesion_id`.
  - **Test set (`fold 0`):** 1,441 images (1,067 unique lesions).
  - **Validation set (`fold 1`):** 1,458 images (1,068 unique lesions).
  - **Training set (`folds 2–6`):** 7,116 images (5,335 unique lesions).
- **In-Notebook Verification (`src/data/dataset.py`):**
  - Deduplication of raw Kaggle directory copies (uppercase vs lowercase folders yielded 20,030 files -> 10,015 unique `ISIC_*` image IDs).
  - Zero `image_id` and zero `lesion_id` intersection verified across `train`, `val`, and `test`.
  - Note: The upstream script that generated `metadata_clean.csv`, `image_quality.csv` (hair/vignette heuristics computed at `300 × 225`), and `duplicate_report.csv` (2 exact duplicate pairs, both `same_split=True`) is external to the notebook.

---

## 2. Feature Extraction & Classical Machine Learning

> **Scope Clarification:** Handcrafted computer vision descriptors (HOG, LBP, HSV color histograms) were **not implemented**. All classical ML classifiers and CBIR experiments operate on **1,280-dimensional deep feature vectors** extracted from frozen ImageNet-pretrained `EfficientNet-B0` (`EfficientNet_B0_Weights.DEFAULT`, `classifier = nn.Identity()`), preprocessed via `EfficientNet_B0_Weights.DEFAULT.transforms()` (resize 256, center crop 224, bicubic interpolation, ImageNet normalization).

Class imbalance in classical models is addressed via class/sample weighting (`src/classical_ml/models.py`):

1. **RBF SVM:** `StandardScaler` -> `SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced")`.
2. **Random Forest (and RF OOB):** `RandomForestClassifier(n_estimators=500, max_features="sqrt", min_samples_leaf=2, class_weight="balanced_subsample", bootstrap=True, oob_score=True, random_state=42)`.
3. **XGBoost:** `XGBClassifier(n_estimators=500, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, objective="multi:softprob", num_class=7, eval_metric="mlogloss", tree_method="hist", random_state=42)` trained with `compute_sample_weight("balanced", y_train)`.
4. **AdaBoost (Corrected Run):** `AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=2, random_state=42), n_estimators=100, learning_rate=0.5, random_state=42)` (replaces an earlier `class_weight="balanced"` weak-learner run).
5. **Stacking Classifier:** 5-fold `StackingClassifier(stack_method="predict_proba", passthrough=False)` combining `RandomForestClassifier(150)`, `ExtraTreesClassifier(150)`, and `Pipeline(StandardScaler(), LogisticRegression(max_iter=1500, class_weight="balanced"))` with a `LogisticRegression(max_iter=2000, class_weight="balanced")` meta-learner.

*Limitation:* Classical models were trained on `train` (7,116) and evaluated only on `val` (1,458); `test` embeddings were not extracted.

---

## 3. Deep Learning (CNNs)

All deep models use inverse-frequency balanced class weights (`compute_class_weight("balanced")`) inside `nn.CrossEntropyLoss`, `AdamW` (`weight_decay=1e-4`), and training-time geometric/photometric augmentation (`Resize(256)`, `RandomResizedCrop(224, ratio=(0.95, 1.05))`, random horizontal/vertical flips, `RandomRotation(20)`, `ColorJitter(0.10, 0.10, 0.05)`), with deterministic `weights.transforms()` for evaluation. Best checkpoints are selected strictly by **validation Macro-F1**.

### 3.1 EfficientNet-B0 (Two-Stage Fine-Tuning)
- **Head replacement:** `Dropout(p=0.3)` + `Linear(1280, 7)`.
- **Stage 1 (5 epochs):** Backbone frozen (8,967 trainable params), `AdamW(lr=1e-3)`, `BATCH_SIZE=32`, `crop_scale=(0.90, 1.0)`.
- **Stage 2 (up to 8 epochs, patience=4):** Unfreeze `features[6:]` + classifier (3,164,707 / 4,016,515 trainable params), differential LR (`backbone=1e-5`, `head=1e-4`), `ReduceLROnPlateau(mode="max", factor=0.5, patience=2, min_lr=1e-7)`.

### 3.2 ConvNeXt-Tiny
- **Architecture:** `convnext_tiny(weights=ConvNeXt_Tiny_Weights.DEFAULT)`, `classifier[2] = Linear(768, 7)`.
- **Training:** `BATCH_SIZE=16`, `EPOCHS=10`, `PATIENCE=4`, `SEED=42`, `AdamW(lr=1e-4, weight_decay=1e-4)`, `ReduceLROnPlateau(mode="max", factor=0.5, patience=2, min_lr=1e-7)`, mixed-precision AMP (`float16` on CUDA), `crop_scale=(0.85, 1.0)`. Best checkpoint saved at Epoch 9.

---

## 4. Transformer & Probability Ensemble

### 4.1 Swin-Tiny
- **Architecture:** `swin_t(weights=Swin_T_Weights.DEFAULT)`, `head = Linear(768, 7)`.
- **Training:** `BATCH_SIZE=16`, `EPOCHS=8`, `PATIENCE=3`, `SEED=42`, `AdamW(lr=1e-4, weight_decay=1e-4)`, `ReduceLROnPlateau`, AMP `float16`, `crop_scale=(0.85, 1.0)`. Best checkpoint saved at Epoch 7. Evaluated on validation only.

### 4.2 ConvNeXt-Tiny + Swin-Tiny Ensembling & Class Multiplier Tuning
- **Probability Blending:** `w * P_convnext + (1 - w) * P_swin` swept on `validation_probabilities.npz` at steps `0.1` and `0.02`.
- **Class-Specific Multipliers:** `scipy.optimize.differential_evolution` (bounds `[0.75, 1.50]`, `maxiter=35`, `popsize=10`) tuned 7 per-class multipliers on validation probabilities to maximize validation Macro-F1.
- **Test-Set Transfer:** Because Swin-Tiny test probabilities were not saved, test evaluation compared only `ConvNeXt baseline` vs `ConvNeXt class-adjusted`.

---

## 5. Content-Based Image Retrieval (CBIR)

- **Gallery & Queries:** Frozen ImageNet `EfficientNet-B0` 1,280-D embeddings for `train` (7,116 gallery images) and `val` (1,458 query images), L2-normalized (`src/cbir/retrieval.py`).
- **Similarity & Filtering:** Cosine similarity `X_queries @ X_gallery.T`; any same-lesion pairs masked to `-inf` (0 pairs masked due to lesion-disjoint splits).
- **Relevance & Metrics:** Ground-truth diagnosis match (`dx_query == dx_gallery`). Evaluated via Average Precision (`AP`), `Precision@{1,5,10}`, and `Recall@{5,10}` reported both across all 1,458 queries and macro-averaged across the 7 classes.

---

## 6. Frozen Test Evaluation, Error Analysis & Lesion-Level Aggregation

- **Image-Level Test Evaluation (`test.csv`, 1,441 images):** Accuracy, Balanced Accuracy, Macro-F1, Weighted-F1, per-class report, and normalized confusion matrix (`src/evaluation/metrics.py`).
- **Error Analysis (`src/evaluation/error_analysis.py`):** Prediction confidence comparison (correct vs incorrect), accuracy/error-rate breakdown across age groups, sex, anatomical localization, `hair_level`, `has_vignette`, and quartiles of `hair_frac` / `dark_frac`, plus extraction of all 67 missed melanoma (`mel`) test images.
- **Lesion-Level Aggregation (`src/evaluation/lesion_level.py`):** Unweighted mean of predicted class probabilities across all images sharing the same `lesion_id` (1,067 unique test lesions; max 4 images/lesion; mean 1.351 images/lesion), followed by `argmax`.
