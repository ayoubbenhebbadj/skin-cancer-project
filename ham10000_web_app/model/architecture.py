"""ConvNeXt-Tiny architecture exactly as built in training (notebook cell 80 / 84)."""
import torch.nn as nn
from torchvision.models import convnext_tiny

from .constants import NUM_CLASSES


def build_model(num_classes: int = NUM_CLASSES) -> nn.Module:
    """Torchvision ConvNeXt-Tiny with the final Linear layer replaced.

    Training did: model = convnext_tiny(weights=ConvNeXt_Tiny_Weights.DEFAULT);
                  model.classifier[2] = nn.Linear(768, 7)
    For inference we start from weights=None (no download) because every tensor
    is overwritten by the checkpoint's state dict (loaded with strict=True).

    The network ends in a plain nn.Linear, so its outputs are raw logits.
    """
    model = convnext_tiny(weights=None)
    in_features = model.classifier[2].in_features  # 768
    model.classifier[2] = nn.Linear(in_features, num_classes)
    return model
