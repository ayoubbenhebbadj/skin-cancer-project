"""Frozen ImageNet EfficientNet-B0 1,280-D feature extractor."""

import numpy as np
import torch
import torch.nn as nn
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0


def build_efficientnet_feature_extractor(device: torch.device) -> nn.Module:
    """Load frozen ImageNet-pretrained EfficientNet-B0 with classifier replaced by Identity."""
    weights = EfficientNet_B0_Weights.DEFAULT
    model = efficientnet_b0(weights=weights)
    model.classifier = nn.Identity()
    for param in model.parameters():
        param.requires_grad = False
    return model.to(device).eval()


def extract_features(model: nn.Module, dataloader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    """Extract feature matrix X and label array y from a DataLoader."""
    all_features = []
    all_labels = []
    model.eval()
    with torch.inference_mode():
        for images, labels in dataloader:
            images = images.to(device)
            features = model(images)
            all_features.append(features.cpu().numpy())
            all_labels.append(labels.numpy())
    return np.concatenate(all_features, axis=0), np.concatenate(all_labels, axis=0)
