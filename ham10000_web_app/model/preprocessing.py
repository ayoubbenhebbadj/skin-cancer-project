"""Image validation/loading and the evaluation transform.

The transform is the *same call* used for validation and test in the notebook:
    ConvNeXt_Tiny_Weights.DEFAULT.transforms()
No extra steps (no EXIF rotation, no extra resize, no TTA) are added.
"""
from __future__ import annotations

import io
from dataclasses import dataclass, field

import numpy as np
import torch
from PIL import Image, UnidentifiedImageError
from torchvision.models import ConvNeXt_Tiny_Weights
from torchvision.transforms import InterpolationMode

from .constants import CROP_SIZE, IMAGENET_MEAN, IMAGENET_STD, RESIZE_SIZE

MAX_FILE_BYTES = 25 * 1024 * 1024
MAX_PIXELS = 50_000_000
MIN_SIDE = 32
ALLOWED_FORMATS = {"JPEG", "PNG"}


class ImageValidationError(ValueError):
    """Raised with a user-readable message when an upload cannot be used."""


@dataclass
class LoadedImage:
    image: Image.Image                      # RGB, decoded exactly like the training Dataset
    info: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)


def build_eval_transform():
    """The evaluation transform used in training/testing."""
    return ConvNeXt_Tiny_Weights.DEFAULT.transforms()


def transform_spec_problems(transform=None) -> list[str]:
    """Compare the library transform with the values recorded for this project."""
    t = transform or build_eval_transform()
    problems = []
    if list(t.resize_size) != [RESIZE_SIZE]:
        problems.append(f"resize_size {list(t.resize_size)} != [{RESIZE_SIZE}]")
    if list(t.crop_size) != [CROP_SIZE]:
        problems.append(f"crop_size {list(t.crop_size)} != [{CROP_SIZE}]")
    if t.interpolation != InterpolationMode.BILINEAR:
        problems.append(f"interpolation {t.interpolation} != BILINEAR")
    if tuple(np.round(t.mean, 6)) != IMAGENET_MEAN:
        problems.append(f"mean {t.mean} != {IMAGENET_MEAN}")
    if tuple(np.round(t.std, 6)) != IMAGENET_STD:
        problems.append(f"std {t.std} != {IMAGENET_STD}")
    return problems


def load_image(data: bytes, filename: str = "") -> LoadedImage:
    """Validate raw upload bytes and decode to RGB (same as Image.open(...).convert('RGB'))."""
    if not data:
        raise ImageValidationError("The file is empty.")
    if len(data) > MAX_FILE_BYTES:
        raise ImageValidationError(
            f"The file is too large ({len(data)/1e6:.1f} MB). The limit is {MAX_FILE_BYTES//2**20} MB.")

    try:
        probe = Image.open(io.BytesIO(data))
        fmt = probe.format
        width, height = probe.size
        if fmt not in ALLOWED_FORMATS:
            raise ImageValidationError(
                f"Unsupported image format ({fmt or 'unknown'}). Please upload a JPG, JPEG or PNG file.")
        if width * height > MAX_PIXELS:
            raise ImageValidationError(
                f"The image is too large ({width}x{height} pixels). Maximum is {MAX_PIXELS:,} pixels.")
        probe.verify()                      # structural integrity check (invalidates `probe`)
        img = Image.open(io.BytesIO(data))  # re-open for a real decode
        img.load()                          # forces full decode; raises on truncated data
        mode = img.mode
        rgb = img.convert("RGB")
    except ImageValidationError:
        raise
    except (UnidentifiedImageError, Image.DecompressionBombError, SyntaxError,
            OSError, ValueError, EOFError) as exc:
        raise ImageValidationError(
            "The file could not be read as a valid JPG/PNG image. It may be corrupted, "
            f"truncated or not an image. ({type(exc).__name__})") from exc

    if min(width, height) < MIN_SIDE:
        raise ImageValidationError(
            f"The image is too small ({width}x{height}). The shorter side must be at least {MIN_SIDE} px.")

    warnings = []
    if min(width, height) < CROP_SIZE:
        warnings.append(
            f"The image is smaller than the {CROP_SIZE}px model input and will be upscaled; "
            "results may be less reliable.")
    ratio = max(width, height) / min(width, height)
    if ratio > 1.6:
        warnings.append(
            f"Unusual aspect ratio ({ratio:.2f}:1). The model uses a central square crop, so the "
            "outer parts of the image are not seen. HAM10000 images are 4:3.")
    if mode not in ("RGB", "L"):
        warnings.append(f"Colour mode {mode} was converted to RGB (alpha/palette removed).")

    info = {"filename": filename, "format": fmt, "mode": mode, "width": width,
            "height": height, "size_bytes": len(data)}
    return LoadedImage(image=rgb, info=info, warnings=warnings)


def denormalize_for_display(tensor: torch.Tensor) -> Image.Image:
    """Turn a normalised (3,H,W) model input back into a viewable image (display only)."""
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    arr = (tensor.detach().cpu() * std + mean).clamp(0, 1).mul(255).round().byte()
    return Image.fromarray(arr.permute(1, 2, 0).numpy())
