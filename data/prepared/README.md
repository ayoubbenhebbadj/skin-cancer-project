
# HAM10000 Prepared Dataset

## Overview

This package contains the prepared metadata and split manifests
for the HAM10000 skin lesion image dataset.

Total images: 10,015
Unique lesions: 7,470
Number of classes: 7

## Dataset source

HAM10000 dataset:
https://doi.org/10.7910/DVN/DBW86T

Kaggle:
https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000

## Folder structure

- metadata/: cleaned metadata, final metadata,
  duplicate report, and image quality report.
- splits/: train.csv, val.csv, test.csv.
- preprocessing/: preprocessing configuration.

## Images

The original image files are not included in this package.

Download or attach the original HAM10000 dataset and
preserve its original folder structure:

HAM10000_images_part_1/
HAM10000_images_part_2/

Each CSV contains a relative_path column.

Example:

HAM10000_images_part_1/ISIC_0027419.jpg

## Splitting

StratifiedGroupKFold with 7 folds,
random_state=42.

Grouping variable: lesion_id.

No lesion appears across multiple splits.

## Important

The test set must only be used for final evaluation.
Do not use it for model selection or hyperparameter tuning.

The original images are preserved unchanged.
