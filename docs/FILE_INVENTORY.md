# File Inventory — HAM10000 Skin Lesion Classification Project

**Inspection Date:** 2026-12-17  
**Workspace Root:** `c:\Users\QUBIX TECH\Desktop\skin-cancer-project`  
**Total Non-`.git` Files Inspected:** 91 files (plus 1 tracked file deleted in working tree: `Skin_Cancer_sanitized_master.ipynb`)  
**Missing File Types:** No `.py`, `.yaml`/`.yml`, `.pdf`, `.joblib`/`.pkl`, or raw HAM10000 `.jpg` image files exist in the workspace.

---

## 1. Key Inspection Findings

1. **Master Notebook vs. Previous Split Draft:**
   - The true, complete experimental master notebook is `all files/Colab_Notebooks/Skin Cancer.ipynb` (172 cells, 152 with saved outputs).
   - `all files/Website_Model_Handoff/Skin_Cancer_training_notebook.ipynb` (171 cells) is an almost identical copy of `Skin Cancer.ipynb` (cells 0–169 match identically, omitting cell 170 which packaged the website handoff).
   - The existing root notebooks (`person1_data_preparation.ipynb` through `person5_evaluation_cbir.ipynb`) were generated from only **cells 0–114** of `Skin Cancer.ipynb` (with outputs cleared), **omitting cells 115–170**, which contain the ConvNeXt + Swin ensemble optimization & final test evaluation (cells 115–121), the Classical ML Experiments — Random Forest OOB, AdaBoost, and Stacking (cells 139–144, 148), and final test/lesion-level verification (cells 161–170).
   - `data_preparation.ipynb` at the root is a byte-for-byte SHA256 duplicate (`19430e32d27d`) of `person1_data_preparation.ipynb`.
2. **Security Alerts (Hardcoded Credentials):**
   - `all files/Colab_Notebooks/Skin Cancer.ipynb` (cells 5 & 157) and `all files/Website_Model_Handoff/Skin_Cancer_training_notebook.ipynb` (cells 5 & 157) contain a literal `KAGGLE_KEY` credential. They must **never** be committed to Git in raw form.
   - `all files/Colab_Notebooks/YoloDetection.ipynb` (unrelated waste-detection notebook) contains a literal Roboflow `api_key`.
3. **Unrelated Colab Notebooks:**
   - 15 of the 16 notebooks in `all files/Colab_Notebooks/` are unrelated coursework/personal notebooks (diabetes, iris, p5.js, PyTorch basics, sales, weather, garbage classification, MedMNIST/BloodMNIST, Oxford-IIIT Pet segmentation, YOLOv8 waste detection, empty notebooks).
4. **Exact Duplicates Found (SHA256-Verified):**
   - `data_preparation.ipynb` == `person1_data_preparation.ipynb` (`19430e32d27d`)
   - `all files/Website_Model_Handoff/` duplicates 6 files from `all files/HAM10000_Project/results/`: `best_convnext_tiny.pth` (`48a43464a9d4`), `convnext_lesion_level_metrics.csv` (`ef15eb758a1c`), `convnext_lesion_level_predictions.csv` (`8f5e26aade05`), `convnext_test_confusion_matrix.png` (`5f4a95ba977e`), `convnext_test_metrics.csv` (`f3acd3130904`), `convnext_test_report.csv` (`2a6213a3a7fe`).
   - `ham10000_prepared.zip` (9 files inside) matches all 9 files in `all files/HAM10000_Project/ham10000_prepared/` byte-for-byte.
5. **Missing / External Artifacts Referenced by Notebooks:**
   - Raw HAM10000 images (`HAM10000_images_part_1/`, `HAM10000_images_part_2/`) are intentionally absent.
   - Classical `.joblib` models (`random_forest_oob_model.joblib`, `adaboost_model.joblib`, `stacking_model.joblib`) referenced in cells 139–141, 145, 148 are not present in `all files/`.
   - **No classical CV descriptor code (HOG, LBP, HSV) was implemented** anywhere in the notebooks (cell 85 `# classical Descriptors` is followed immediately by loading `efficientnet_features_*.npz` and CBIR setup).
6. **Git History Caveat:**
   - Commit `8f73758` previously committed `results for rapport usage.zip` (208 MB) into `.git/objects/pack/`, and commit `a04a52d` deleted it in the tree. The `.git` pack file (~208.5 MB) still contains that blob in history, which would exceed GitHub's 100 MB single-file limit if pushed as-is without user-approved history cleanup.

---

## 2. Complete File Inventory

### A. Root Directory Files

| Original File Path | File Type | Size | Description of Contents | Relevant Project Component | Proposed Destination | Git Disposition |
|---|---|---|---|---|---|---|
| `.gitignore` | Git config | 197 B | Basic ignore rules (`.env`, `.kaggle/`, `*.pth`, `*.zip`, etc.); incomplete for `.npz`, `.pkl`, `.joblib`, raw `all files/` | Repo Config | `.gitignore` (root, expanded) | **Keep in Git** |
| `README.md` | Markdown | 2,903 B | Initial team-split draft README describing old 0–115 cell split and security note | Documentation | `README.md` (root, replaced with full documentation) | **Keep in Git** |
| `requirements.txt` | Text | 83 B | Minimal 10-package list (`numpy`, `pandas`, `scikit-learn`, `torch`, `torchvision`, `Pillow`, `matplotlib`, `seaborn`, `tqdm`, `xgboost`) | Dependencies | `requirements.txt` (root, audited & updated) | **Keep in Git** |
| `ham10000_prepared.zip` | ZIP archive | 787,417 B | Zipped copy of `ham10000_prepared/` (9 metadata, split, and config files; CRC/SHA256-identical to `all files/HAM10000_Project/ham10000_prepared/`) | Data Preparation | `archive/ham10000_prepared.zip` (or keep unzipped CSVs/JSON in `data/prepared/` and exclude `.zip`) | **Exclude from Git** (redundant archive; keep unzipped metadata/splits or archive locally) |
| `data_preparation.ipynb` | Jupyter Notebook | 496,396 B | 16 cells (outputs cleared); SHA256-identical (`19430e32d27d`) to `person1_data_preparation.ipynb` | Data Preparation (Duplicate) | `archive/duplicates/data_preparation.ipynb` | **Archive locally / Exclude duplicate from Git** |
| `person1_data_preparation.ipynb` | Jupyter Notebook | 496,396 B | 16 cells (cells 0–14 of master notebook + markdown header, Kaggle credential cell omitted, outputs cleared) | Person 1 — Data Preparation | `notebooks/person1_data_preparation.ipynb` (review/complete against master) | **Keep in Git** |
| `person2_traditional_ml.ipynb` | Jupyter Notebook | 507,223 B | 31 cells (cells 15–44 of master: EfficientNet-B0 feature extraction + SVM, RF, XGBoost; outputs cleared; missing cells 137–141 classical experiments) | Person 2 — Traditional ML | `notebooks/person2_traditional_ml.ipynb` (preserve original in `archive/previous_splits/`, update with missing classical ML cells) | **Keep in Git** |
| `person3_deep_learning.ipynb` | Jupyter Notebook | 556,483 B | 38 cells (cells 45–81 of master: EfficientNet-B0 2-stage fine-tuning + ConvNeXt-Tiny training/test; outputs cleared) | Person 3 — Deep Learning | `notebooks/person3_deep_learning.ipynb` | **Keep in Git** |
| `person4_transformer_ensemble.ipynb` | Jupyter Notebook | 514,848 B | 4 cells (only cells 82–84 of master: Swin-Tiny, initial ConvNeXt+Swin ensemble, initial ConvNeXt test; **missing cells 115–121 ensemble optimization & cells 139–141 stacking/AdaBoost**) | Person 4 — Transformers & Ensembles | `notebooks/person4_transformer_ensemble.ipynb` (preserve original in `archive/previous_splits/`, merge missing ensemble/stacking/AdaBoost cells) | **Keep in Git** |
| `person5_evaluation_cbir.ipynb` | Jupyter Notebook | 530,946 B | 32 cells (cells 85–114 of master: `# classical Descriptors` header + CBIR setup/evaluation + initial ConvNeXt error & lesion analysis; **missing cells 143–144, 161–169**) | Person 5 — Evaluation & CBIR | `notebooks/person5_evaluation_cbir.ipynb` (preserve original in `archive/previous_splits/`, add missing evaluation cells) | **Keep in Git** |
| *(git HEAD only)* `Skin_Cancer_sanitized_master.ipynb` | Jupyter Notebook | — | Tracked in commit `a04a52d`, deleted in working tree; 118 cells (cells 0–115 of master, outputs cleared, Kaggle key omitted) | Master Notebook (Partial Archive) | Restore to `archive/notebooks/Skin_Cancer_sanitized_master.ipynb` or leave removed once full sanitized master is archived | **Archive locally / Optional Git** |

---

### B. `all files/` Root & `all files/Colab_Notebooks/`

| Original File Path | File Type | Size | Description of Contents | Relevant Project Component | Proposed Destination | Git Disposition |
|---|---|---|---|---|---|---|
| `all files/FILE_INVENTORY.txt` | Text | 6,477 B | Handoff inventory listing contents of `all files/`, dataset counts, and verified ConvNeXt-Tiny metrics | Provenance / Handoff Metadata | `archive/handoff/FILE_INVENTORY.txt` | **Archive locally / Keep or Exclude** |
| `all files/Colab_Notebooks/Skin Cancer.ipynb` | Jupyter Notebook | 1,518,149 B | **TRUE Master Notebook** (172 cells, 152 with outputs): full HAM10000 pipeline from Kaggle download through ConvNeXt/Swin/CBIR/Classical ML/Lesion-level eval/Handoff. **CONTAINS `KAGGLE_KEY` IN CELLS 5 & 157.** | Master HAM10000 Notebook | Keep original untouched in `archive/raw_notebooks/Skin Cancer.ipynb` (local only); create sanitized version `archive/notebooks/Skin_Cancer_master_sanitized.ipynb` | **Raw file: EXCLUDE FROM GIT (secret!)**; Sanitized copy: **Keep/Archive** |
| `all files/Colab_Notebooks/insulin_predictor.ipynb` | Jupyter Notebook | 1,883,006 B | Diabetes insulin linear regression tutorial (`diabetes_insulin_dataset.csv`) | **Unrelated to HAM10000** | `archive/unrelated_notebooks/insulin_predictor.ipynb` | **Archive locally / Exclude from Git** |
| `all files/Colab_Notebooks/K-means_Clustering.ipynb` | Jupyter Notebook | 16,362 B | 3-cell Iris dataset loader (`sns.load_dataset('iris')`) | **Unrelated to HAM10000** | `archive/unrelated_notebooks/K-means_Clustering.ipynb` | **Archive locally / Exclude from Git** |
| `all files/Colab_Notebooks/PhotoClassification.ipynb` | Jupyter Notebook | 3,476 B | p5.js/ml5.js webcam classifier HTML/JS snippet | **Unrelated to HAM10000** | `archive/unrelated_notebooks/PhotoClassification.ipynb` | **Archive locally / Exclude from Git** |
| `all files/Colab_Notebooks/pytorch-course-ML.ipynb` | Jupyter Notebook | 1,175 B | 3-cell PyTorch `torch.tensor(7)` tutorial | **Unrelated to HAM10000** | `archive/unrelated_notebooks/pytorch-course-ML.ipynb` | **Archive locally / Exclude from Git** |
| `all files/Colab_Notebooks/sales.ipynb` | Jupyter Notebook | 24,057 B | Store area & sales Kaggle dataset (`Stores.csv`) | **Unrelated to HAM10000** | `archive/unrelated_notebooks/sales.ipynb` | **Archive locally / Exclude from Git** |
| `all files/Colab_Notebooks/Untitled0.ipynb` | Jupyter Notebook | 694 B | 1-cell `!python3 -m http.server 8000` | **Unrelated to HAM10000** | `archive/unrelated_notebooks/Untitled0.ipynb` | **Archive locally / Exclude from Git** |
| `all files/Colab_Notebooks/Untitled1.ipynb` | Jupyter Notebook | 2,741 B | Australian rain dataset (`weatherAUS.csv`) | **Unrelated to HAM10000** | `archive/unrelated_notebooks/Untitled1.ipynb` | **Archive locally / Exclude from Git** |
| `all files/Colab_Notebooks/Untitled2.ipynb` | Jupyter Notebook | 19,908 B | Rossmann store sales Kaggle dataset | **Unrelated to HAM10000** | `archive/unrelated_notebooks/Untitled2.ipynb` | **Archive locally / Exclude from Git** |
| `all files/Colab_Notebooks/Untitled3.ipynb` | Jupyter Notebook | 324 B | Empty 1-cell notebook | **Unrelated to HAM10000** | `archive/unrelated_notebooks/Untitled3.ipynb` | **Archive locally / Exclude from Git** |
| `all files/Colab_Notebooks/Untitled4.ipynb` | Jupyter Notebook | 356,045 B | TensorFlow/Keras EfficientNetB0 on `garbage_dataset` | **Unrelated to HAM10000** | `archive/unrelated_notebooks/Untitled4.ipynb` | **Archive locally / Exclude from Git** |
| `all files/Colab_Notebooks/Untitled5.ipynb` | Jupyter Notebook | 74,242 B | PyTorch training on MedMNIST `BloodMNIST` | **Unrelated to HAM10000** | `archive/unrelated_notebooks/Untitled5.ipynb` | **Archive locally / Exclude from Git** |
| `all files/Colab_Notebooks/Untitled6.ipynb` | Jupyter Notebook | 24,854 B | `timm` training on MedMNIST `bloodmnist` | **Unrelated to HAM10000** | `archive/unrelated_notebooks/Untitled6.ipynb` | **Archive locally / Exclude from Git** |
| `all files/Colab_Notebooks/Untitled7.ipynb` | Jupyter Notebook | 1,302,463 B | `segmentation-models-pytorch` U-Net on `OxfordIIITPet` | **Unrelated to HAM10000** | `archive/unrelated_notebooks/Untitled7.ipynb` | **Archive locally / Exclude from Git** |
| `all files/Colab_Notebooks/Untitled8.ipynb` | Jupyter Notebook | 324 B | Empty 1-cell notebook | **Unrelated to HAM10000** | `archive/unrelated_notebooks/Untitled8.ipynb` | **Archive locally / Exclude from Git** |
| `all files/Colab_Notebooks/YoloDetection.ipynb` | Jupyter Notebook | 150,325 B | YOLOv8 waste detection (`Waste-Detection-2`) via Roboflow. **CONTAINS ROBOFLOW API KEY.** | **Unrelated to HAM10000** | `archive/unrelated_notebooks/YoloDetection.ipynb` | **EXCLUDE FROM GIT (unrelated + API key!)** |

---

### C. `all files/HAM10000_Project/features/` (Extracted Feature Arrays)

| Original File Path | File Type | Size | Description of Contents | Relevant Project Component | Proposed Destination | Git Disposition |
|---|---|---|---|---|---|---|
| `all files/HAM10000_Project/features/efficientnet_features_train.npz` | NumPy NPZ | 33,413,060 B | ImageNet-pretrained EfficientNet-B0 embeddings for train split: `X (7116, 1280) float32`, `y (7116,) int64` | Person 2 (Traditional ML) & Person 5 (CBIR Gallery) | `results/feature_artifacts/efficientnet_features_train.npz` | **Exclude from Git** (31.9 MB binary artifact; keep locally) |
| `all files/HAM10000_Project/features/efficientnet_features_val.npz` | NumPy NPZ | 6,848,319 B | ImageNet-pretrained EfficientNet-B0 embeddings for val split: `X (1458, 1280) float32`, `y (1458,) int64` | Person 2 (Traditional ML) & Person 5 (CBIR Queries) | `results/feature_artifacts/efficientnet_features_val.npz` | **Exclude from Git** (6.5 MB binary artifact; keep locally) |

---

### D. `all files/HAM10000_Project/ham10000_prepared/` (Prepared Metadata & Splits)

| Original File Path | File Type | Size | Description of Contents | Relevant Project Component | Proposed Destination | Git Disposition |
|---|---|---|---|---|---|---|
| `all files/HAM10000_Project/ham10000_prepared/README.md` | Markdown | 1,190 B | Dataset overview, DOI/Kaggle links, StratifiedGroupKFold (7 folds, `random_state=42`, `lesion_id` grouping) documentation | Person 1 — Data Preparation | `data/prepared/README.md` | **Keep in Git** |
| `all files/HAM10000_Project/ham10000_prepared/preprocessing/preprocessing_config.json` | JSON | 1,036 B | Official split/audit configuration (`total_images: 10015`, `unique_lesions: 7470`, 7 classes, fold assignment, age/duplicate flags) | Person 1 — Data Preparation / `configs/` | `configs/preprocessing_config.json` (and copy/symlink or keep in `data/prepared/preprocessing/preprocessing_config.json`) | **Keep in Git** |
| `all files/HAM10000_Project/ham10000_prepared/metadata/duplicate_report.csv` | CSV | 162 B | 2 exact duplicate image pairs (`image_id_1`, `image_id_2`, `lesion_id`, `diagnosis`, `split`, `same_split`) | Person 1 — Data Preparation | `data/prepared/metadata/duplicate_report.csv` | **Keep in Git** |
| `all files/HAM10000_Project/ham10000_prepared/metadata/image_quality.csv` | CSV | 707,300 B | Per-image quality audit for 10,015 images (`dark_frac`, `corner_dark`, `has_vignette`, `hair_frac`, `high_hair_candidate`, `hair_level`, `is_clean`) | Person 1 & Person 5 (Error Analysis) | `data/prepared/metadata/image_quality.csv` | **Keep in Git** (or exclude if keeping repo light; 0.7 MB CSV) |
| `all files/HAM10000_Project/ham10000_prepared/metadata/metadata_clean.csv` | CSV | 1,872,393 B | Cleaned HAM10000 metadata (10,015 rows, 21 columns including `relative_path`, quality & missingness flags) | Person 1 — Data Preparation | `data/prepared/metadata/metadata_clean.csv` | **Keep in Git** (metadata CSV, ~1.8 MB) |
| `all files/HAM10000_Project/ham10000_prepared/metadata/metadata_final.csv` | CSV | 1,872,456 B | Final master metadata table (10,015 rows, 21 columns) | Person 1 — Data Preparation | `data/prepared/metadata/metadata_final.csv` | **Keep in Git** (~1.8 MB) |
| `all files/HAM10000_Project/ham10000_prepared/splits/train.csv` | CSV | 1,332,973 B | Training split manifest (7,116 images, lesion-grouped) | All Modeling & CBIR | `data/prepared/splits/train.csv` | **Keep in Git** (~1.3 MB) |
| `all files/HAM10000_Project/ham10000_prepared/splits/val.csv` | CSV | 271,596 B | Validation split manifest (1,458 images, fold 1) | All Modeling & CBIR | `data/prepared/splits/val.csv` | **Keep in Git** |
| `all files/HAM10000_Project/ham10000_prepared/splits/test.csv` | CSV | 268,293 B | Frozen test split manifest (1,441 images, fold 0) | Final Test Evaluation | `data/prepared/splits/test.csv` | **Keep in Git** |

---

### E. `all files/HAM10000_Project/results/` (Checkpoints, Predictions, Metrics & Figures)

#### E.1 Model Checkpoints (`.pth`)
| Original File Path | File Type | Size | Description of Contents | Relevant Project Component | Proposed Destination | Git Disposition |
|---|---|---|---|---|---|---|
| `all files/HAM10000_Project/results/best_head_model.pth` | PyTorch Checkpoint | 16,367,391 B | EfficientNet-B0 Stage 1 (head-only) best checkpoint | Person 3 — Deep Learning | `results/model_artifacts/best_head_model.pth` | **Exclude from Git** (15.6 MB `.pth`) |
| `all files/HAM10000_Project/results/best_finetuned_model.pth` | PyTorch Checkpoint | 16,369,221 B | EfficientNet-B0 Stage 2 (fine-tuned) best checkpoint | Person 3 — Deep Learning | `results/model_artifacts/best_finetuned_model.pth` | **Exclude from Git** (15.6 MB `.pth`) |
| `all files/HAM10000_Project/results/best_convnext_tiny.pth` | PyTorch Checkpoint | 111,370,983 B | ConvNeXt-Tiny best checkpoint (SHA256 `48a43464a9d4`) | Person 3 — Deep Learning | `results/model_artifacts/best_convnext_tiny.pth` | **Exclude from Git** (106.2 MB `.pth`, exceeds GitHub 100 MB limit!) |
| `all files/HAM10000_Project/results/best_swin_tiny.pth` | PyTorch Checkpoint | 110,396,934 B | Swin-Tiny best checkpoint | Person 4 — Transformers | `results/model_artifacts/best_swin_tiny.pth` | **Exclude from Git** (105.3 MB `.pth`, exceeds GitHub 100 MB limit!) |

#### E.2 Prediction & Probability Archives (`.npz`)
| Original File Path | File Type | Size | Description of Contents | Relevant Project Component | Proposed Destination | Git Disposition |
|---|---|---|---|---|---|---|
| `all files/HAM10000_Project/results/convnext_test_predictions.npz` | NumPy NPZ | 38,804 B | ConvNeXt-Tiny test predictions: `y_true (1441,)`, `y_pred (1441,)`, `probabilities (1441, 7) float32` | Person 3 / Person 5 | `results/predictions/convnext_test_predictions.npz` | **Exclude from Git** (binary `.npz` prediction artifact) |
| `all files/HAM10000_Project/results/validation_probabilities.npz` | NumPy NPZ | 77,308 B | Saved validation probabilities for ensemble search: `y_true (1458,)`, `conv_probs (1458, 7)`, `swin_probs (1458, 7)` | Person 4 — Ensemble | `results/predictions/validation_probabilities.npz` | **Exclude from Git** (binary `.npz` prediction artifact) |

#### E.3 Figures (`.png`)
| Original File Path | File Type | Size | Description of Contents | Relevant Project Component | Proposed Destination | Git Disposition |
|---|---|---|---|---|---|---|
| `all files/HAM10000_Project/results/convnext_confusion_matrix.png` | PNG Image | 126,470 B | ConvNeXt-Tiny confusion matrix plot (validation) | Person 3 / Person 5 | `results/figures/convnext_confusion_matrix.png` | **Keep in Git** |
| `all files/HAM10000_Project/results/convnext_test_confusion_matrix.png` | PNG Image | 129,061 B | ConvNeXt-Tiny test-set confusion matrix plot (SHA256 `5f4a95ba977e`) | Person 3 / Person 5 | `results/figures/convnext_test_confusion_matrix.png` | **Keep in Git** |

#### E.4 Metrics, Reports, Histories & Error Analysis (`.csv`)
| Original File Path | File Type | Size | Description of Contents | Relevant Project Component | Proposed Destination | Git Disposition |
|---|---|---|---|---|---|---|
| `all files/HAM10000_Project/results/experiment_A_results.csv` | CSV | 293 B | Validation comparison of EfficientNet-B0 embeddings + SVM, Random Forest, XGBoost | Person 2 — Traditional ML | `results/metrics/experiment_A_results.csv` | **Keep in Git** |
| `all files/HAM10000_Project/results/stage1_training_history.csv` | CSV | 780 B | EfficientNet-B0 Stage 1 (head-only) per-epoch train/val loss, accuracy, balanced acc, macro F1 | Person 3 — Deep Learning | `results/metrics/stage1_training_history.csv` | **Keep in Git** |
| `all files/HAM10000_Project/results/stage2_training_history.csv` | CSV | 1,302 B | EfficientNet-B0 Stage 2 (fine-tuned) per-epoch metrics + `backbone_lr`, `head_lr` | Person 3 — Deep Learning | `results/metrics/stage2_training_history.csv` | **Keep in Git** |
| `all files/HAM10000_Project/results/convnext_training_history.csv` | CSV | 1,455 B | ConvNeXt-Tiny per-epoch train/val metrics | Person 3 — Deep Learning | `results/metrics/convnext_training_history.csv` | **Keep in Git** |
| `all files/HAM10000_Project/results/convnext_validation_report.csv` | CSV | 704 B | ConvNeXt-Tiny validation per-class classification report | Person 3 — Deep Learning | `results/metrics/convnext_validation_report.csv` | **Keep in Git** |
| `all files/HAM10000_Project/results/convnext_test_metrics.csv` | CSV | 123 B | ConvNeXt-Tiny image-level test summary (`accuracy`, `balanced_accuracy`, `macro_f1`, `weighted_f1`) | Person 3 / Person 5 | `results/metrics/convnext_test_metrics.csv` | **Keep in Git** |
| `all files/HAM10000_Project/results/convnext_test_report.csv` | CSV | 691 B | ConvNeXt-Tiny image-level test per-class classification report | Person 3 / Person 5 | `results/metrics/convnext_test_report.csv` | **Keep in Git** |
| `all files/HAM10000_Project/results/swin_training_history.csv` | CSV | 1,178 B | Swin-Tiny per-epoch train/val metrics | Person 4 — Transformers | `results/metrics/swin_training_history.csv` | **Keep in Git** |
| `all files/HAM10000_Project/results/ensemble_comparison.csv` | CSV | 1,392 B | Validation metrics across ConvNeXt-Tiny, Swin-Tiny, and weight sweeps (0.0 to 1.0) | Person 4 — Ensembles | `results/metrics/ensemble_comparison.csv` | **Keep in Git** |
| `all files/HAM10000_Project/results/optimized_ensemble_weights_validation.csv` | CSV | 4,745 B | Fine-grained validation weight grid (`convnext_weight`, `swin_weight`) | Person 4 — Ensembles | `results/metrics/optimized_ensemble_weights_validation.csv` | **Keep in Git** |
| `all files/HAM10000_Project/results/final_candidate_test_comparison.csv` | CSV | 250 B | Test comparison: `ConvNeXt baseline` vs `ConvNeXt class-adjusted` | Person 4 / Person 5 | `results/metrics/final_candidate_test_comparison.csv` | **Keep in Git** |
| `all files/HAM10000_Project/results/all_models_validation_comparison.csv` | CSV | 290 B | Consolidated validation comparison of 7 models (ConvNeXt, Ensemble, Swin, XGBoost, Stacking, AdaBoost, RF) | Person 5 — Evaluation | `results/metrics/all_models_validation_comparison.csv` | **Keep in Git** |
| `all files/HAM10000_Project/results/final_model_comparison.csv` | CSV | 379 B | Summary table (SVM, RF, XGBoost, EfficientNet-B0, Swin, ConvNeXt, Ensemble on Val; ConvNeXt on Test) | Person 5 — Evaluation | `results/metrics/final_model_comparison.csv` | **Keep in Git** |
| `all files/HAM10000_Project/results/cbir_summary.csv` | CSV | 190 B | Macro-averaged CBIR retrieval summary (`Metric`, `Score`) | Person 5 — CBIR | `results/metrics/cbir_summary.csv` | **Keep in Git** |
| `all files/HAM10000_Project/results/cbir_macro_metrics.csv` | CSV | 198 B | CBIR macro metrics across query set | Person 5 — CBIR | `results/metrics/cbir_macro_metrics.csv` | **Keep in Git** |
| `all files/HAM10000_Project/results/cbir_class_metrics.csv` | CSV | 899 B | Per-class CBIR metrics (`AP`, `Precision_at_1/5/10`, `Recall_at_5/10`) | Person 5 — CBIR | `results/metrics/cbir_class_metrics.csv` | **Keep in Git** |
| `all files/HAM10000_Project/results/cbir_query_results.csv` | CSV | 158,141 B | Per-query CBIR metrics for all 1,458 validation queries | Person 5 — CBIR | `results/metrics/cbir_query_results.csv` | **Keep in Git** |
| `all files/HAM10000_Project/results/convnext_confusion_matrix_recomputed.csv` | CSV | 240 B | Recomputed 7×7 ConvNeXt test confusion matrix table | Person 5 — Evaluation | `results/metrics/convnext_confusion_matrix_recomputed.csv` | **Keep in Git** |
| `all files/HAM10000_Project/results/convnext_class_confusions.csv` | CSV | 316 B | Top off-diagonal class confusion pairs (`true_class`, `predicted_class`, `count`) | Person 5 — Evaluation | `results/metrics/convnext_class_confusions.csv` | **Keep in Git** |
| `all files/HAM10000_Project/results/convnext_error_analysis.csv` | CSV | 29,707 B | Misclassified test images joined with metadata & image quality (`hair_frac`, `dark_frac`, `has_vignette`) | Person 5 — Error Analysis | `results/metrics/convnext_error_analysis.csv` | **Keep in Git** |
| `all files/HAM10000_Project/results/convnext_melanoma_false_negatives.csv` | CSV | 15,400 B | Subset of test melanoma (`mel`) false negatives with predicted probabilities and metadata | Person 5 — Error Analysis | `results/metrics/convnext_melanoma_false_negatives.csv` | **Keep in Git** |
| `all files/HAM10000_Project/results/convnext_lesion_level_metrics.csv` | CSV | 146 B | Lesion-level aggregated test metrics (`accuracy`, `balanced_accuracy`, `macro_f1`, `weighted_f1`, `number_of_lesions`) | Person 5 — Lesion Evaluation | `results/metrics/convnext_lesion_level_metrics.csv` | **Keep in Git** |
| `all files/HAM10000_Project/results/convnext_lesion_level_predictions.csv` | CSV | 123,774 B | Per-lesion mean-aggregated class probabilities and predictions | Person 5 — Lesion Evaluation | `results/predictions/convnext_lesion_level_predictions.csv` (or `results/metrics/`) | **Keep in Git** |

#### E.5 `all files/HAM10000_Project/results/classical_experiments/` (13 Files)
| Original File Path | File Type | Size | Description of Contents | Relevant Project Component | Proposed Destination | Git Disposition |
|---|---|---|---|---|---|---|
| `all files/HAM10000_Project/results/classical_experiments/adaboost_classification_report.csv` | CSV | 661 B | AdaBoost validation classification report | Person 2 / Person 4 (Classical ML) | `results/metrics/classical_experiments/adaboost_classification_report.csv` | **Keep in Git** |
| `all files/HAM10000_Project/results/classical_experiments/adaboost_confusion_matrix.csv` | CSV | 175 B | AdaBoost 7×7 validation confusion matrix | Person 2 / Person 4 | `results/metrics/classical_experiments/adaboost_confusion_matrix.csv` | **Keep in Git** |
| `all files/HAM10000_Project/results/classical_experiments/adaboost_validation_predictions.csv` | CSV | 5,846 B | AdaBoost validation `y_true`, `y_pred` (1,458 rows) | Person 2 / Person 4 | `results/predictions/classical_experiments/adaboost_validation_predictions.csv` | **Keep in Git** |
| `all files/HAM10000_Project/results/classical_experiments/adaboost_validation_predictions.npz` | NumPy NPZ | 72,726 B | AdaBoost validation `y_true`, `y_pred`, `probabilities (1458, 7)` | Person 2 / Person 4 | `results/predictions/classical_experiments/adaboost_validation_predictions.npz` | **Exclude from Git** (binary `.npz`) |
| `all files/HAM10000_Project/results/classical_experiments/random_forest_oob_classification_report.csv` | CSV | 609 B | Random Forest (OOB) validation classification report | Person 2 — Traditional ML | `results/metrics/classical_experiments/random_forest_oob_classification_report.csv` | **Keep in Git** |
| `all files/HAM10000_Project/results/classical_experiments/random_forest_oob_confusion_matrix.csv` | CSV | 171 B | Random Forest (OOB) 7×7 validation confusion matrix | Person 2 — Traditional ML | `results/metrics/classical_experiments/random_forest_oob_confusion_matrix.csv` | **Keep in Git** |
| `all files/HAM10000_Project/results/classical_experiments/random_forest_oob_train_predictions.npz` | NumPy NPZ | 334,449 B | Random Forest OOB train predictions & probabilities `(7116, 7)` | Person 2 — Traditional ML | `results/predictions/classical_experiments/random_forest_oob_train_predictions.npz` | **Exclude from Git** (binary `.npz`) |
| `all files/HAM10000_Project/results/classical_experiments/random_forest_oob_validation_predictions.csv` | CSV | 5,846 B | Random Forest OOB validation `y_true`, `y_pred` | Person 2 — Traditional ML | `results/predictions/classical_experiments/random_forest_oob_validation_predictions.csv` | **Keep in Git** |
| `all files/HAM10000_Project/results/classical_experiments/random_forest_oob_validation_predictions.npz` | NumPy NPZ | 74,980 B | Random Forest OOB validation `y_true`, `y_pred`, `probabilities (1458, 7)` | Person 2 — Traditional ML | `results/predictions/classical_experiments/random_forest_oob_validation_predictions.npz` | **Exclude from Git** (binary `.npz`) |
| `all files/HAM10000_Project/results/classical_experiments/stacking_classification_report.csv` | CSV | 680 B | Stacking Classifier validation classification report | Person 4 — Ensembles | `results/metrics/classical_experiments/stacking_classification_report.csv` | **Keep in Git** |
| `all files/HAM10000_Project/results/classical_experiments/stacking_confusion_matrix.csv` | CSV | 179 B | Stacking Classifier 7×7 validation confusion matrix | Person 4 — Ensembles | `results/metrics/classical_experiments/stacking_confusion_matrix.csv` | **Keep in Git** |
| `all files/HAM10000_Project/results/classical_experiments/stacking_validation_predictions.csv` | CSV | 5,846 B | Stacking Classifier validation `y_true`, `y_pred` | Person 4 — Ensembles | `results/predictions/classical_experiments/stacking_validation_predictions.csv` | **Keep in Git** |
| `all files/HAM10000_Project/results/classical_experiments/stacking_validation_predictions.npz` | NumPy NPZ | 78,542 B | Stacking Classifier validation `y_true`, `y_pred`, `probabilities (1458, 7)` | Person 4 — Ensembles | `results/predictions/classical_experiments/stacking_validation_predictions.npz` | **Exclude from Git** (binary `.npz`) |

---

### F. `all files/Website_Model_Handoff/` (9 Files)

| Original File Path | File Type | Size | Description of Contents | Relevant Project Component | Proposed Destination | Git Disposition |
|---|---|---|---|---|---|---|
| `all files/Website_Model_Handoff/MODEL_INFO.txt` | Text | 1,015 B | Handoff instructions for ConvNeXt-Tiny (`best_convnext_tiny.pth`), class order, verified test metrics, medical disclaimer | Deployment / Handoff Docs | `docs/handoff/MODEL_INFO.txt` (or `archive/handoff/`) | **Keep in Git** |
| `all files/Website_Model_Handoff/class_names.json` | JSON | 80 B | 7-class index mapping list (`["akiec","bcc","bkl","df","mel","nv","vasc"]`) | Shared Config / Handoff | `configs/class_names.json` | **Keep in Git** |
| `all files/Website_Model_Handoff/Skin_Cancer_training_notebook.ipynb` | Jupyter Notebook | 1,509,697 B | 171 cells; identical to cells 0–169 of `Skin Cancer.ipynb` + 1 empty cell. **CONTAINS `KAGGLE_KEY` IN CELLS 5 & 157.** | Master Notebook (Handoff Copy) | `archive/raw_notebooks/Skin_Cancer_training_notebook.ipynb` (local only) | **EXCLUDE FROM GIT (duplicate + hardcoded Kaggle secret!)** |
| `all files/Website_Model_Handoff/best_convnext_tiny.pth` | PyTorch Checkpoint | 111,370,983 B | Exact SHA256 duplicate (`48a43464a9d4`) of `HAM10000_Project/results/best_convnext_tiny.pth` | Duplicate Checkpoint | `archive/duplicates/handoff_best_convnext_tiny.pth` (or point to single canonical `results/model_artifacts/best_convnext_tiny.pth`) | **Exclude from Git** (106.2 MB duplicate `.pth`) |
| `all files/Website_Model_Handoff/convnext_lesion_level_metrics.csv` | CSV | 146 B | Exact SHA256 duplicate (`ef15eb758a1c`) of `results/convnext_lesion_level_metrics.csv` | Duplicate Metric | Deduplicate -> canonical in `results/metrics/` (archive handoff copy) | **Exclude duplicate** |
| `all files/Website_Model_Handoff/convnext_lesion_level_predictions.csv` | CSV | 123,774 B | Exact SHA256 duplicate (`8f5e26aade05`) of `results/convnext_lesion_level_predictions.csv` | Duplicate Prediction | Deduplicate -> canonical in `results/predictions/` | **Exclude duplicate** |
| `all files/Website_Model_Handoff/convnext_test_confusion_matrix.png` | PNG Image | 129,061 B | Exact SHA256 duplicate (`5f4a95ba977e`) of `results/convnext_test_confusion_matrix.png` | Duplicate Figure | Deduplicate -> canonical in `results/figures/` | **Exclude duplicate** |
| `all files/Website_Model_Handoff/convnext_test_metrics.csv` | CSV | 123 B | Exact SHA256 duplicate (`f3acd3130904`) of `results/convnext_test_metrics.csv` | Duplicate Metric | Deduplicate -> canonical in `results/metrics/` | **Exclude duplicate** |
| `all files/Website_Model_Handoff/convnext_test_report.csv` | CSV | 691 B | Exact SHA256 duplicate (`2a6213a3a7fe`) of `results/convnext_test_report.csv` | Duplicate Metric | Deduplicate -> canonical in `results/metrics/` | **Exclude duplicate** |

---

## 3. Notebook-to-Artifact Dependency Map (Observed in `Skin Cancer.ipynb`)

- **Cells 0–14 (`person1_data_preparation`)**: Mounts Drive, downloads Kaggle `kmader/skin-cancer-mnist-ham10000`, extracts `ham10000_prepared.zip` (note: the actual code that *created* `metadata_final.csv`, `image_quality.csv`, `duplicate_report.csv`, and `StratifiedGroupKFold` splits is **not** inside `Skin Cancer.ipynb`; only verification of the pre-built `ham10000_prepared.zip` is present).
- **Cells 15–44 (`person2_traditional_ml`, Part 1)**: Uses `train.csv` / `val.csv` + raw JPG images -> extracts ImageNet EfficientNet-B0 1280-D embeddings -> saves `features/efficientnet_features_train.npz` & `efficientnet_features_val.npz` -> trains `SVM`, `RandomForest`, `XGBoost` -> saves `results/experiment_A_results.csv`.
- **Cells 45–81 (`person3_deep_learning`)**:
  - Cells 45–75: Fine-tunes `EfficientNet-B0` (Stage 1 head, Stage 2 fine-tune) -> saves `best_head_model.pth`, `best_finetuned_model.pth`, `stage1_training_history.csv`, `stage2_training_history.csv`.
  - Cells 76–81: Trains `ConvNeXt-Tiny` -> saves `best_convnext_tiny.pth`, `convnext_training_history.csv`, `convnext_validation_report.csv`, `convnext_confusion_matrix.png`.
- **Cells 82–84 (`person4_transformer_ensemble`, Part 1)**: Trains `Swin-Tiny` -> saves `best_swin_tiny.pth`, `swin_training_history.csv`, `validation_probabilities.npz`, `ensemble_comparison.csv`; evaluates `ConvNeXt-Tiny` on test -> saves `convnext_test_predictions.npz`, `convnext_test_metrics.csv`, `convnext_test_report.csv`, `convnext_test_confusion_matrix.png`.
- **Cells 85–114 (`person5_evaluation_cbir`, Part 1)**: Loads `efficientnet_features_train/val.npz` + `ham10000_prepared.zip` -> runs L2-normalized cosine CBIR -> saves `cbir_query_results.csv`, `cbir_summary.csv`, `cbir_macro_metrics.csv`, `cbir_class_metrics.csv`, `final_model_comparison.csv`. Runs ConvNeXt test error analysis & lesion-level aggregation -> saves `convnext_error_analysis.csv`, `convnext_melanoma_false_negatives.csv`, `convnext_lesion_level_predictions.csv`, `convnext_lesion_level_metrics.csv`.
- **Cells 115–121 (Missed in previous `person4` split)**: Loads `validation_probabilities.npz` + `convnext_test_predictions.npz` -> grid-searches ensemble weights (`optimized_ensemble_weights_validation.csv`) + class-specific thresholds (`final_candidate_test_comparison.csv`).
- **Cells 137–148 (Missed in previous `person2`/`person4` splits)**: Loads `efficientnet_features_train/val.npz` -> runs `RandomForestClassifier(oob_score=True)`, `AdaBoostClassifier`, `StackingClassifier` -> saves `results/classical_experiments/*` and `all_models_validation_comparison.csv`.
- **Cells 161–170 (Missed in previous `person5` split)**: Re-verifies `convnext_test_predictions.npz` & `convnext_lesion_level_predictions.csv` (`convnext_confusion_matrix_recomputed.csv`, `convnext_class_confusions.csv`) and builds `Website_Model_Handoff`.
