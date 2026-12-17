"""CNN architecture builders and checkpoint loaders for EfficientNet-B0 and ConvNeXt-Tiny."""

from pathlib import Path

import torch
import torch.nn as nn
from torchvision.models import (
    ConvNeXt_Tiny_Weights,
    EfficientNet_B0_Weights,
    convnext_tiny,
    efficientnet_b0,
)


def build_efficientnet_b0_classifier(
    num_classes: int = 7,
    dropout: float = 0.3,
    pretrained: bool = True,
) -> nn.Module:
    """Build EfficientNet-B0 with Dropout(0.3) + Linear head (cell 49)."""
    weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
    model = efficientnet_b0(weights=weights)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_features, num_classes),
    )
    return model


def freeze_backbone_for_head(model: nn.Module) -> None:
    """Stage 1: freeze all parameters except the classifier head (cell 50)."""
    for param in model.parameters():
        param.requires_grad = False
    for param in model.classifier.parameters():
        param.requires_grad = True


def unfreeze_efficientnet_tail(model: nn.Module, start_block: int = 6) -> None:
    """Stage 2: unfreeze features[start_block:] and classifier head (cell 61)."""
    for param in model.features.parameters():
        param.requires_grad = False
    for param in model.features[start_block:].parameters():
        param.requires_grad = True
    for param in model.classifier.parameters():
        param.requires_grad = True


def build_convnext_tiny(num_classes: int = 7, pretrained: bool = True) -> nn.Module:
    """Build ConvNeXt-Tiny with 7-class linear classifier (cell 80)."""
    weights = ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
    model = convnext_tiny(weights=weights)
    in_features = model.classifier[2].in_features
    model.classifier[2] = nn.Linear(in_features, num_classes)
    return model


def load_convnext_checkpoint(
    checkpoint_path: str | Path,
    device: torch.device,
    num_classes: int = 7,
) -> tuple[nn.Module, dict]:
    """Load saved ConvNeXt-Tiny checkpoint dict (containing 'model_state_dict') for inference."""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = build_convnext_tiny(num_classes=num_classes, pretrained=False)
    state_dict = checkpoint["model_state_dict"] if "model_state_dict" in checkpoint else checkpoint
    model.load_state_dict(state_dict)
    model = model.to(device).eval()
    return model, checkpoint
