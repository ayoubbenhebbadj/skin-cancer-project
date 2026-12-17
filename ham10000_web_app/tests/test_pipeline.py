"""Automated checks for the inference pipeline.  Run:  pytest -q"""
import io
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from model import preprocessing as pp
from model.constants import CLASSES
from model.inference import CheckpointError, ConvNeXtClassifier, pick_device
from model.preprocessing import ImageValidationError, load_image

ROOT = Path(__file__).resolve().parent.parent
CKPT = ROOT / "checkpoints" / "best_convnext_tiny.pth"


@pytest.fixture(scope="module")
def clf():
    return ConvNeXtClassifier(CKPT)


def _bytes(img, fmt="JPEG"):
    buf = io.BytesIO(); img.save(buf, fmt); return buf.getvalue()


def _synthetic(w=600, h=450, seed=0):
    rng = np.random.default_rng(seed)
    return Image.fromarray((rng.random((h, w, 3)) * 255).astype("uint8"))


def test_checkpoint_layout_and_class_order():
    ck = torch.load(CKPT, map_location="cpu", weights_only=True)
    assert set(ck) >= {"model_state_dict", "classes", "epoch", "val_macro_f1"}
    assert ck["classes"] == CLASSES
    assert json.loads((ROOT / "assets" / "class_names.json").read_text()) == CLASSES
    assert tuple(ck["model_state_dict"]["classifier.2.weight"].shape) == (7, 768)


def test_strict_load_and_eval_mode(clf):
    assert not clf.model.training
    assert all(not p.requires_grad for p in clf.model.parameters())


def test_transform_matches_recorded_training_spec():
    assert pp.transform_spec_problems() == []


def test_seven_probabilities_sum_to_one(clf):
    p = clf.predict(load_image(_bytes(_synthetic())).image)
    assert p.probabilities.shape == (7,)
    assert np.all(p.probabilities >= 0)
    assert abs(p.probabilities.sum() - 1) < 1e-5
    assert p.predicted_class == CLASSES[int(p.probabilities.argmax())]
    assert [c for c, _ in p.ranked][0] == p.predicted_class
    assert p.model_input.size == (224, 224)


def test_inference_is_deterministic(clf):
    img = load_image(_bytes(_synthetic())).image
    assert np.array_equal(clf.predict(img).probabilities, clf.predict(img).probabilities)


@pytest.mark.parametrize("size", [(600, 450), (224, 224), (100, 300), (1000, 60), (4000, 3000)])
def test_unexpected_dimensions_work(clf, size):
    p = clf.predict(load_image(_bytes(_synthetic(*size))).image)
    assert abs(p.probabilities.sum() - 1) < 1e-5


def test_loader_adds_no_hidden_pixel_changes():
    """load_image must equal Image.open(...).convert('RGB') (what the training Dataset did)."""
    raw = _bytes(_synthetic(), "JPEG")
    ref = Image.open(io.BytesIO(raw)).convert("RGB")
    assert np.array_equal(np.asarray(load_image(raw).image), np.asarray(ref))


@pytest.mark.parametrize("mode", ["RGBA", "L", "P"])
def test_other_png_modes_accepted(clf, mode):
    img = _synthetic(300, 300).convert(mode)
    out = load_image(_bytes(img, "PNG"))
    assert out.image.mode == "RGB"
    clf.predict(out.image)


def test_invalid_uploads_raise_validation_error(monkeypatch):
    good = _bytes(_synthetic())
    cases = {
        "empty": b"",
        "random bytes": b"\x00\x01notanimage" * 100,
        "text file": b"hello world, this is not an image",
        "truncated jpeg": good[: len(good) // 3],
        "gif renamed": _bytes(_synthetic(64, 64).convert("P"), "GIF"),
        "bmp": _bytes(_synthetic(64, 64), "BMP"),
        "too small": _bytes(_synthetic(16, 16), "PNG"),
        "oversize file": b"\xff" * (pp.MAX_FILE_BYTES + 1),
    }
    for name, data in cases.items():
        with pytest.raises(ImageValidationError):
            load_image(data, name)
    monkeypatch.setattr(pp, "MAX_PIXELS", 1000)
    with pytest.raises(ImageValidationError):
        load_image(good)


def test_missing_or_bad_checkpoint(tmp_path):
    with pytest.raises(CheckpointError):
        ConvNeXtClassifier(tmp_path / "nope.pth")
    bad = tmp_path / "bad.pth"; torch.save({"foo": 1}, bad)
    with pytest.raises(CheckpointError):
        ConvNeXtClassifier(bad)
    wrong_classes = tmp_path / "wrong.pth"
    ck = torch.load(CKPT, map_location="cpu", weights_only=True)
    ck["classes"] = list(reversed(CLASSES)); torch.save(ck, wrong_classes)
    with pytest.raises(CheckpointError):
        ConvNeXtClassifier(wrong_classes)


def test_device_selection():
    assert pick_device().type == ("cuda" if torch.cuda.is_available() else "cpu")
