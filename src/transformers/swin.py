"""Swin-Tiny model builder and checkpoint loader (cells 82–83)."""

from pathlib import Path

import torch
import torch.nn as nn
from torchvision.models import Swin_T_Weights, swin_t


def build_swin_tiny(num_classes: int = 7, pretrained: bool = True) -> nn.Module:
    """Build Swin-Tiny with 7-class linear classification head (cell 82)."""
    weights = Swin_T_Weights.DEFAULT if pretrained else None
    model = swin_t(weights=weights)
    in_features = model.head.in_features
    model.head = nn.Linear(in_features, num_classes)
    return model


def load_swin_checkpoint(
    checkpoint_path: str | Path,
    device: torch.device,
    num_classes: int = 7,
) -> tuple[nn.Module, dict]:
    """Load saved Swin-Tiny checkpoint dict (containing 'model_state_dict')."""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = build_swin_tiny(num_classes=num_classes, pretrained=False)
    state_dict = checkpoint["model_state_dict"] if "model_state_dict" in checkpoint else checkpoint
    model.load_state_dict(state_dict)
    model = model.to(device).eval()
    return model, checkpoint
