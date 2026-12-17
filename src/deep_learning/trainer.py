"""Training and validation epoch helpers matching cells 51, 56, 57, 80, and 82."""

import numpy as np
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.utils.class_weight import compute_class_weight


def compute_balanced_class_weights(
    labels: np.ndarray,
    num_classes: int,
    device: torch.device,
) -> torch.Tensor:
    """Compute sklearn balanced class weights as float32 tensor on target device."""
    weights = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(num_classes),
        y=labels,
    )
    return torch.tensor(weights, dtype=torch.float32).to(device)


def train_one_epoch(
    model: torch.nn.Module,
    loader,
    criterion,
    optimizer,
    device: torch.device,
    scaler=None,
    use_amp: bool = False,
) -> tuple[float, float, float]:
    """Run one training epoch and return (loss, accuracy, macro_f1)."""
    model.train()
    running_loss = 0.0
    all_predictions = []
    all_labels = []

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        if use_amp and scaler is not None:
            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=(device.type == "cuda"),
            ):
                outputs = model(images)
                loss = criterion(outputs, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

        running_loss += loss.item() * images.size(0)
        predictions = torch.argmax(outputs, dim=1)
        all_predictions.extend(predictions.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    epoch_loss = running_loss / len(loader.dataset)
    epoch_accuracy = accuracy_score(all_labels, all_predictions)
    epoch_macro_f1 = f1_score(all_labels, all_predictions, average="macro", zero_division=0)
    return float(epoch_loss), float(epoch_accuracy), float(epoch_macro_f1)


def validate_one_epoch(
    model: torch.nn.Module,
    loader,
    criterion,
    device: torch.device,
    use_amp: bool = False,
) -> tuple[float, float, float, float]:
    """Evaluate one epoch and return (loss, accuracy, balanced_accuracy, macro_f1)."""
    model.eval()
    running_loss = 0.0
    all_predictions = []
    all_labels = []

    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            if use_amp:
                with torch.autocast(
                    device_type="cuda",
                    dtype=torch.float16,
                    enabled=(device.type == "cuda"),
                ):
                    outputs = model(images)
                    loss = criterion(outputs, labels)
            else:
                outputs = model(images)
                loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)
            predictions = torch.argmax(outputs, dim=1)
            all_predictions.extend(predictions.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    epoch_loss = running_loss / len(loader.dataset)
    epoch_accuracy = accuracy_score(all_labels, all_predictions)
    epoch_balanced_accuracy = balanced_accuracy_score(all_labels, all_predictions)
    epoch_macro_f1 = f1_score(all_labels, all_predictions, average="macro", zero_division=0)
    return (
        float(epoch_loss),
        float(epoch_accuracy),
        float(epoch_balanced_accuracy),
        float(epoch_macro_f1),
    )
