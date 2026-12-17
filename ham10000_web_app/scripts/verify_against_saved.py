"""Compare the app's inference with the predictions saved by the training notebook.

Needs files NOT shipped with this project:
  * convnext_test_predictions.npz  (keys: y_true, y_pred, probabilities)  - notebook cell 84
  * splits/test.csv                (columns image_id, dx; same row order as the npz)
  * the HAM10000 images            (ISIC_xxxxxxx.jpg, searched recursively)

Example:
  python scripts/verify_against_saved.py \
      --npz convnext_test_predictions.npz --test-csv ham10000_prepared/splits/test.csv \
      --images-dir /path/to/HAM10000 --n 100

Each image is read as raw file bytes and sent through the app's own load_image() + predict(),
i.e. exactly the path an upload takes. Saved probabilities came from a Colab T4 with fp16
autocast, so tiny numeric differences are expected on fp32/CPU; use --amp on a CUDA machine
to mimic the notebook more closely.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from model.constants import CLASSES  # noqa: E402
from model.inference import ConvNeXtClassifier  # noqa: E402
from model.preprocessing import load_image  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--npz", required=True)
    ap.add_argument("--test-csv", required=True)
    ap.add_argument("--images-dir", required=True)
    ap.add_argument("--checkpoint", default=str(Path(__file__).resolve().parent.parent / "checkpoints" / "best_convnext_tiny.pth"))
    ap.add_argument("--n", type=int, default=100, help="random sample size; 0 = all test images")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--atol", type=float, default=1e-2, help="max allowed |prob difference|")
    ap.add_argument("--amp", action="store_true", help="fp16 autocast (CUDA only), as in the notebook")
    a = ap.parse_args(argv)

    saved = np.load(a.npz, allow_pickle=False)
    y_true, y_pred, probs = saved["y_true"], saved["y_pred"], saved["probabilities"]
    meta = pd.read_csv(a.test_csv)
    idx_of = {c: i for i, c in enumerate(CLASSES)}

    # 1) the saved file must line up with test.csv (same check as notebook cell 107)
    assert len(meta) == len(y_true) == len(probs), "row counts differ between test.csv and npz"
    assert np.array_equal(meta["dx"].map(idx_of).to_numpy(), y_true), "labels/class order do not match test.csv"
    assert np.array_equal(probs.argmax(1), y_pred), "saved y_pred != argmax(saved probabilities)"
    print(f"Saved file consistent with test.csv: {len(meta)} images, class order {CLASSES}")

    paths = {p.stem: p for p in Path(a.images_dir).rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")}
    missing = [i for i in meta["image_id"] if i not in paths]
    if missing:
        print(f"WARNING: {len(missing)} test images not found under --images-dir (e.g. {missing[:3]})")
    avail = np.array([i for i, im in enumerate(meta["image_id"]) if im in paths])
    if len(avail) == 0:
        print("No test images found; cannot compare."); return 2
    if a.n and a.n < len(avail):
        avail = np.sort(np.random.default_rng(a.seed).choice(avail, a.n, replace=False))

    clf = ConvNeXtClassifier(a.checkpoint, amp=a.amp)
    print(f"Device: {clf.device} | amp: {clf.amp} | comparing {len(avail)} images")

    diffs, flips = [], []
    for i in avail:
        pred = clf.predict(load_image(paths[meta["image_id"][i]].read_bytes()).image)
        d = np.abs(pred.probabilities - probs[i]).max()
        diffs.append(d)
        if pred.predicted_index != int(y_pred[i]):
            top2 = np.sort(probs[i])[-2:]
            flips.append((meta["image_id"][i], CLASSES[int(y_pred[i])], pred.predicted_class, float(top2[1] - top2[0])))

    diffs = np.array(diffs)
    print(f"\nmax |prob diff|  : {diffs.max():.2e}\nmean |prob diff| : {diffs.mean():.2e}")
    print(f"argmax agreement : {len(avail) - len(flips)}/{len(avail)}")
    for f in flips:
        print(f"  MISMATCH {f[0]}: saved={f[1]} app={f[2]} (saved top-2 gap {f[3]:.4f})")
    ok = diffs.max() <= a.atol and not flips
    print("\nRESULT:", "PASS" if ok else "FAIL", f"(tolerance {a.atol:g})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
