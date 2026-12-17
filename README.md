# HAM10000 Skin Lesion Classification — Team Split Draft

## Team roles and notebook allocation

1. **Person 1 — Dataset & preprocessing:** `person1_data_preparation.ipynb` (original cells 0–14; credential cell removed)
2. **Person 2 — Traditional ML:** `person2_traditional_ml.ipynb` (original cells 15–44)
3. **Person 3 — CNN deep learning:** `person3_deep_learning.ipynb` (original cells 45–81)
4. **Person 4 — Swin Transformer & ensemble:** `person4_transformer_ensemble.ipynb` (original cells 82–84)
5. **Person 5 — Evaluation, CBIR & analysis:** `person5_evaluation_cbir.ipynb` (original cells 85–115)

`Skin_Cancer_sanitized_master.ipynb` is a safe archival copy with outputs cleared and the credential cell omitted.

## Important caveats

- These are organized extracts preserving the source cell sequence, not yet fully standalone/refactored notebooks. Some cells depend on variables and runtime setup from other sections. Team members should coordinate on shared config, paths, and dataset/split files.
- Keep the official lesion-group split fixed. Do not allow images from the same lesion to cross train/validation/test.
- Choose hyperparameters on validation only. Reserve test data for final frozen evaluation.
- Do not upload original HAM10000 image files or model checkpoints to ordinary GitHub. Keep images/checkpoints in controlled storage and document paths.
- Clean notebook outputs before committing; output-clearing was performed in these generated copies.
- Dataset attribution/license terms should be documented in the repository.

## Security action required

The uploaded source notebook contained a Kaggle API credential. It was omitted from the generated notebooks. **Revoke that Kaggle API token immediately and generate a replacement.** Keep the replacement in Colab Secrets/environment variables; never commit it.

## Suggested repository layout

```text
HAM10000-Skin-Lesion-Classification/
├── README.md
├── requirements.txt
├── .gitignore
├── notebooks/
│   ├── person1_data_preparation.ipynb
│   ├── person2_traditional_ml.ipynb
│   ├── person3_deep_learning.ipynb
│   ├── person4_transformer_ensemble.ipynb
│   └── person5_evaluation_cbir.ipynb
├── src/
│   ├── common/
│   ├── data/
│   ├── classical_ml/
│   ├── deep_learning/
│   ├── transformers/
│   ├── evaluation/
│   └── cbir/
├── configs/
├── results/
│   ├── figures/
│   └── metrics/
└── docs/
    ├── methodology.md
    └── final_report.md
```

## What may be committed

- Python source, notebooks (with outputs cleared), configs, selected non-sensitive metadata/split CSVs, small CSV metric reports, figures, and documentation.
- Do not commit API credentials, raw images, bulky archives, or model checkpoints.
