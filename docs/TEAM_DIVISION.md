# Team Division & Notebook Mapping

This document maps the master experimental notebook ([Skin Cancer.ipynb](file:///c:/Users/QUBIX%20TECH/Desktop/skin-cancer-project/all%20files/Colab_Notebooks/Skin%20Cancer.ipynb), 172 cells) into five clean, responsibility-scoped notebooks under `notebooks/`. Original raw notebooks and the earlier partial 0–114 split drafts are preserved in `all files/` and `archive/original_root/`.

---

## Responsibility Matrix

| Teammate | Notebook | Master Cells Included | Reusable `src/` Package | Key Artifacts Owned |
|---|---|---|---|---|
| **Person 1** | [person1_data_preparation.ipynb](file:///c:/Users/QUBIX%20TECH/Desktop/skin-cancer-project/notebooks/person1_data_preparation.ipynb) | `0–14`, `152`, `161–162` | `src/data/` | `data/prepared/` (metadata, quality report, duplicate report, splits), `configs/preprocessing_config.json` |
| **Person 2** | [person2_traditional_ml.ipynb](file:///c:/Users/QUBIX%20TECH/Desktop/skin-cancer-project/notebooks/person2_traditional_ml.ipynb) | `15–44`, `137–139` | `src/classical_ml/` | `efficientnet_features_{train,val}.npz`, `experiment_A_results.csv`, `random_forest_oob_*` |
| **Person 3** | [person3_deep_learning.ipynb](file:///c:/Users/QUBIX%20TECH/Desktop/skin-cancer-project/notebooks/person3_deep_learning.ipynb) | `45–81` | `src/deep_learning/` | `best_head_model.pth`, `best_finetuned_model.pth`, `best_convnext_tiny.pth`, `stage{1,2}_training_history.csv`, `convnext_training_history.csv`, `convnext_validation_report.csv`, `convnext_confusion_matrix.png` |
| **Person 4** | [person4_transformer_ensemble.ipynb](file:///c:/Users/QUBIX%20TECH/Desktop/skin-cancer-project/notebooks/person4_transformer_ensemble.ipynb) | `82–83`, `115–121`, `140–141`, `143`, `148` | `src/transformers/`, `src/classical_ml/` | `best_swin_tiny.pth`, `swin_training_history.csv`, `validation_probabilities.npz`, `ensemble_comparison.csv`, `optimized_ensemble_weights_validation.csv`, `final_candidate_test_comparison.csv`, `adaboost_*`, `stacking_*` |
| **Person 5** | [person5_evaluation_cbir.ipynb](file:///c:/Users/QUBIX%20TECH/Desktop/skin-cancer-project/notebooks/person5_evaluation_cbir.ipynb) | `84`, `86–114`, `144`, `163–170` | `src/evaluation/`, `src/cbir/` | `convnext_test_*`, `cbir_*`, `final_model_comparison.csv`, `all_models_validation_comparison.csv`, `convnext_error_analysis.csv`, `convnext_melanoma_false_negatives.csv`, `convnext_lesion_level_*`, `Website_Model_Handoff` |

---

## Detailed Cell Ownership & Overlaps

### Person 1 — Data Preparation (`0–14, 152, 161–162`)
- **Included:** Environment check (`0`), Drive mount & extraction of `ham10000_prepared.zip` (`1–2`), Kaggle CLI download & extraction (`3–8`, with credential cell `5` sanitized to use environment variables), duplicate uppercase/lowercase directory cleanup (`9–11`, reducing 20,030 extracted paths to 10,015 unique IDs), split loading & image/lesion overlap verification (`12–13`, `152`, `161–162`), library version check (`14`).
- **Missing / External:** The original preprocessing script that performed age-zero cleaning, hair/vignette quality scoring, exact duplicate detection, and 7-fold `StratifiedGroupKFold` (`random_state=42`) splitting is external to the notebook; its pre-built outputs are stored in `data/prepared/` and `configs/preprocessing_config.json`.

### Person 2 — Traditional Computer Vision & ML (`15–44, 137–139`)
- **Included:** Frozen `EfficientNet-B0` embedding extraction (`15–24`), `HAM10000Dataset` (`19`), RBF SVM (`25–31`), Random Forest (`32–36`), XGBoost (`37–44`), feature/split alignment checks (`137–138`), and `RandomForestClassifier(oob_score=True)` (`139`).
- **Important Overlap (Cell 139):** Master cell 139 defines `evaluate_and_save` and executes Random Forest OOB, an initial AdaBoost run, and an initial Stacking run in a single cell. Cell 139 is kept in Person 2's notebook for RF OOB and shared helper context, while the **corrected AdaBoost** (`140`) and **final Stacking** (`141`) runs are placed in Person 4's notebook.
- **Unimplemented Scope:** HOG, LBP, and HSV classical descriptors were **not implemented**.

### Person 3 — Deep Learning (`45–81`)
- **Included:** Data augmentation & DataLoaders (`45–48`), EfficientNet-B0 two-stage fine-tuning (`49–74`: Stage 1 head-only 5 epochs, Stage 2 `features[6:]` + head 8 epochs, validation evaluation & normalized confusion matrix), retrieval DataLoader setup (`75`), and ConvNeXt-Tiny environment/split check, 10-epoch AMP training, and validation evaluation (`76–81`).
- **Overlap (Cell 75):** Cell 75 sets up `train_retrieval_loader`/`val_retrieval_loader` for fine-tuned retrieval, which belongs conceptually to Person 5 (CBIR), though Person 5 later used frozen `efficientnet_features_*.npz` instead.

### Person 4 — Transformers & Ensembles (`82–83, 115–121, 140–141, 143, 148`)
- **Included:** Swin-Tiny training & validation (`82`), ConvNeXt + Swin probability validation sweep (`83`), fine-grained ensemble weight search (`115–118`), `differential_evolution` class-multiplier optimization on ConvNeXt and 50/50 ensemble (`119–120`), final candidate test evaluation (`121`), corrected AdaBoost (`140`), final Stacking Classifier (`141`), Stacking report inspection (`143`), and `.joblib` parameter inspection (`148`).
- **Overlap Notes:**
  - Cells `140–141` depend on `X_train`, `X_val`, `classes`, `OUTPUT_DIR`, and `evaluate_and_save` defined in master cell `139` (Person 2) or `src/classical_ml/`.
  - Cell `121` evaluates ConvNeXt test candidates using `convnext_test_predictions.npz` generated by cell `84` (Person 5 / Person 3).

### Person 5 — Evaluation & CBIR (`84, 86–114, 144, 163–170`)
- **Included:** ConvNeXt-Tiny frozen test evaluation (`84`), CBIR gallery/query normalization, alignment checks, cosine similarity matrix, mAP / P@K / R@K & class-balanced metrics (`86–104`), consolidated comparison tables (`105`, `144`), ConvNeXt test error analysis across clinical metadata & image quality (`106–113`), lesion-level mean probability aggregation (`114`), artifact/prediction/lesion verification (`163–169`), and website handoff builder (`170`).
- **Omitted Cells & Reason:**
  - Master cell `85` (`# classical Descriptors` markdown header) is omitted from Person 5 because it mislabeled the CBIR section that actually operates on EfficientNet-B0 `.npz` embeddings.
  - Diagnostic/Colab-Drive utility cells (`122–136`, `142`, `145–147`, `149–160`) are retained in `archive/notebooks/Skin_Cancer_master_sanitized.ipynb` rather than the person notebooks to keep each teammate notebook focused and clean (with credential cell `157` sanitized).
