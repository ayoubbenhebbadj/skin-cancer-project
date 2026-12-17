"""Image preprocessing and augmentation transforms matching the training notebook."""

from torchvision import transforms
from torchvision.models import EfficientNet_B0_Weights


def get_efficientnet_inference_transform():
    """Return official EfficientNet-B0 inference preprocessing (resize 256, crop 224)."""
    return EfficientNet_B0_Weights.DEFAULT.transforms()


def get_train_transform(
    mean: tuple[float, ...],
    std: tuple[float, ...],
    crop_scale: tuple[float, float] = (0.85, 1.0),
):
    """Build training augmentation pipeline used for EfficientNet-B0, ConvNeXt-Tiny, and Swin-Tiny.

    Note: EfficientNet-B0 fine-tuning used crop_scale=(0.90, 1.0), while ConvNeXt-Tiny
    and Swin-Tiny used crop_scale=(0.85, 1.0).
    """
    return transforms.Compose(
        [
            transforms.Resize(256),
            transforms.RandomResizedCrop(224, scale=crop_scale, ratio=(0.95, 1.05)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(20),
            transforms.ColorJitter(brightness=0.10, contrast=0.10, saturation=0.05),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )


def get_val_transform(weights):
    """Return deterministic evaluation transform from torchvision Weights enum."""
    return weights.transforms()
