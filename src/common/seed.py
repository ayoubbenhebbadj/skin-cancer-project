"""Random seed and PyTorch device helpers."""

import numpy as np


def set_seed(seed: int = 42) -> None:
    """Set NumPy and PyTorch random seeds for reproducibility."""
    import torch

    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device():
    """Return CUDA device if available, otherwise CPU."""
    import torch

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
