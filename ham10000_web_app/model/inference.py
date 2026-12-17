"""Checkpoint loading and single-image inference."""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .architecture import build_model
from .constants import CLASSES, NUM_CLASSES
from .preprocessing import build_eval_transform, denormalize_for_display, transform_spec_problems


class CheckpointError(RuntimeError):
    """Checkpoint missing, malformed or inconsistent with the expected model."""


@dataclass
class Prediction:
    probabilities: np.ndarray          # shape (7,), float64, order == CLASSES
    predicted_index: int
    predicted_class: str
    ranked: list                       # [(class_code, probability)] sorted descending
    model_input: Image.Image           # what the network saw (224x224 crop), display only
    device: str
    inference_ms: float


def pick_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class ConvNeXtClassifier:
    """Loads best_convnext_tiny.pth and predicts one image at a time."""

    def __init__(self, checkpoint_path, device=None, amp: bool = False):
        path = Path(checkpoint_path)
        if not path.is_file():
            raise CheckpointError(f"Checkpoint not found: {path}")
        self.device = torch.device(device) if device else pick_device()
        # amp=True mimics the notebook's fp16 autocast on CUDA; default fp32 is the safer choice.
        self.amp = bool(amp) and self.device.type == "cuda"

        problems = transform_spec_problems()
        if problems:
            raise CheckpointError(
                "The installed torchvision's ConvNeXt transform differs from the training "
                "pipeline: " + "; ".join(problems))
        self.transform = build_eval_transform()

        try:
            # weights_only=True: the file only holds tensors/lists/numbers, so the safe
            # loader works and prevents arbitrary code execution from untrusted pickles.
            ckpt = torch.load(path, map_location="cpu", weights_only=True)
        except Exception as exc:
            raise CheckpointError(f"Could not read checkpoint: {exc}") from exc

        if not isinstance(ckpt, dict) or "model_state_dict" not in ckpt:
            raise CheckpointError("Unexpected checkpoint layout: 'model_state_dict' not found.")
        if list(ckpt.get("classes", [])) != CLASSES:
            raise CheckpointError(
                f"Class order in checkpoint {ckpt.get('classes')} differs from expected {CLASSES}.")
        self.checkpoint_meta = {"epoch": ckpt.get("epoch"), "val_macro_f1": ckpt.get("val_macro_f1")}

        model = build_model()
        try:
            model.load_state_dict(ckpt["model_state_dict"], strict=True)
        except RuntimeError as exc:
            raise CheckpointError(f"State dict does not match ConvNeXt-Tiny: {exc}") from exc
        self.model = model.to(self.device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    def predict(self, image: Image.Image) -> Prediction:
        """`image` must already be RGB (see preprocessing.load_image)."""
        start = time.perf_counter()
        x = self.transform(image)                       # (3,224,224), normalised
        batch = x.unsqueeze(0).to(self.device)
        with torch.inference_mode():
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=self.amp):
                logits = self.model(batch)
            # The head is a bare nn.Linear => raw logits => softmax is required here.
            probs = torch.softmax(logits.float(), dim=1)[0].cpu().numpy().astype(np.float64)

        if probs.shape != (NUM_CLASSES,) or not np.isfinite(probs).all() \
                or abs(probs.sum() - 1.0) > 1e-4:
            raise RuntimeError("Model returned invalid probabilities.")

        idx = int(probs.argmax())
        order = np.argsort(-probs)
        return Prediction(
            probabilities=probs,
            predicted_index=idx,
            predicted_class=CLASSES[idx],
            ranked=[(CLASSES[i], float(probs[i])) for i in order],
            model_input=denormalize_for_display(x),
            device=str(self.device),
            inference_ms=(time.perf_counter() - start) * 1000,
        )
