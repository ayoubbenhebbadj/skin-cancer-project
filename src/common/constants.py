"""Project-wide constants matching the HAM10000 prepared dataset and checkpoints."""

CLASS_NAMES: list[str] = [
    "akiec",
    "bcc",
    "bkl",
    "df",
    "mel",
    "nv",
    "vasc",
]

CLASS_TO_IDX: dict[str, int] = {name: idx for idx, name in enumerate(CLASS_NAMES)}
IDX_TO_CLASS: dict[int, str] = {idx: name for idx, name in enumerate(CLASS_NAMES)}

DEFAULT_SEED: int = 42
