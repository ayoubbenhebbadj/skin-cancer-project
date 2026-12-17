"""HAM10000 dataset class, split loading, and leakage verification helpers."""

from pathlib import Path
from typing import Iterable

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset

from src.common.constants import CLASS_TO_IDX


class HAM10000Dataset(Dataset):
    """PyTorch Dataset for HAM10000 dermoscopic images and diagnosis labels."""

    def __init__(
        self,
        dataframe: pd.DataFrame,
        transform=None,
        class_to_idx: dict[str, int] | None = None,
        image_root: str | Path | None = None,
    ) -> None:
        self.df = dataframe.reset_index(drop=True)
        self.transform = transform
        mapping = class_to_idx or CLASS_TO_IDX

        if "path" in self.df.columns:
            missing = int(self.df["path"].isna().sum())
            if missing > 0:
                raise ValueError(f"{missing} image paths are missing.")
            self.paths = self.df["path"].tolist()
        elif "relative_path" in self.df.columns and image_root is not None:
            root = Path(image_root)
            self.paths = [str(root / rel) for rel in self.df["relative_path"].tolist()]
        else:
            raise ValueError(
                "DataFrame must contain a 'path' column or 'relative_path' with image_root."
            )

        self.labels = [mapping[label] for label in self.df["dx"].tolist()]

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, index: int):
        image = Image.open(self.paths[index]).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, self.labels[index]


def build_image_lookup(
    search_roots: Iterable[str | Path],
    extensions: tuple[str, ...] = (".jpg", ".jpeg", ".png"),
) -> dict[str, str]:
    """Map unique image_id stems to the first matching image file path."""
    lookup: dict[str, str] = {}
    ext_set = {ext.lower() for ext in extensions}
    for root in search_roots:
        root_path = Path(root)
        if not root_path.exists():
            continue
        for file_path in sorted(root_path.rglob("*")):
            if file_path.is_file() and file_path.suffix.lower() in ext_set:
                lookup.setdefault(file_path.stem, str(file_path))
    return lookup


def attach_image_paths(
    splits: dict[str, pd.DataFrame],
    image_lookup: dict[str, str],
) -> dict[str, pd.DataFrame]:
    """Attach resolved file paths to each split DataFrame via image_id."""
    updated: dict[str, pd.DataFrame] = {}
    for name, df in splits.items():
        copy_df = df.copy()
        copy_df["path"] = copy_df["image_id"].map(image_lookup)
        updated[name] = copy_df
    return updated


def load_splits(prepared_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load train.csv, val.csv, and test.csv from a prepared HAM10000 folder."""
    splits_dir = Path(prepared_dir) / "splits"
    train_df = pd.read_csv(splits_dir / "train.csv")
    val_df = pd.read_csv(splits_dir / "val.csv")
    test_df = pd.read_csv(splits_dir / "test.csv")
    return train_df, val_df, test_df


def verify_split_integrity(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> dict[str, int]:
    """Check for image_id and lesion_id overlap across train, val, and test splits."""
    train_imgs, val_imgs, test_imgs = (
        set(train_df["image_id"]),
        set(val_df["image_id"]),
        set(test_df["image_id"]),
    )
    train_lesions, val_lesions, test_lesions = (
        set(train_df["lesion_id"]),
        set(val_df["lesion_id"]),
        set(test_df["lesion_id"]),
    )
    return {
        "train_images": len(train_df),
        "val_images": len(val_df),
        "test_images": len(test_df),
        "image_overlap_train_val": len(train_imgs & val_imgs),
        "image_overlap_train_test": len(train_imgs & test_imgs),
        "image_overlap_val_test": len(val_imgs & test_imgs),
        "lesion_overlap_train_val": len(train_lesions & val_lesions),
        "lesion_overlap_train_test": len(train_lesions & test_lesions),
        "lesion_overlap_val_test": len(val_lesions & test_lesions),
    }
