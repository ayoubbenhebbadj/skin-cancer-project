import hashlib
import logging
import os
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from model.constants import CLASSES, CLASS_INFO
from model.inference import CheckpointError, ConvNeXtClassifier
from model.preprocessing import ImageValidationError, load_image
from .common import ACCENT, MUTED, ROOT, card, disclaimer, load_metrics, pct

log = logging.getLogger(__name__)
CHECKPOINT = Path(os.environ.get("HAM10000_CHECKPOINT", ROOT / "checkpoints" / "best_convnext_tiny.pth"))


@st.cache_resource(show_spinner="Loading ConvNeXt-Tiny checkpoint…")
def get_classifier() -> ConvNeXtClassifier:
    return ConvNeXtClassifier(CHECKPOINT)


def _label(code: str) -> str:
    return f"{CLASS_INFO[code][0]} ({code})"


def _chart(ranked):
    codes = [c for c, _ in ranked]
    probs = [p for _, p in ranked]
    fig = go.Figure(go.Bar(
        x=[p * 100 for p in probs], y=[_label(c) for c in codes], orientation="h",
        marker_color=[ACCENT if i == 0 else MUTED for i in range(len(codes))],
        text=[pct(p) for p in probs], textposition="outside", cliponaxis=False,
        hovertemplate="%{y}: %{x:.2f}%<extra></extra>"))
    fig.update_layout(template="simple_white", height=360, margin=dict(l=0, r=50, t=10, b=30),
                      xaxis=dict(title="Model probability (%)", range=[0, 105]),
                      yaxis=dict(autorange="reversed"), font=dict(size=13))
    return fig


def _results(loaded, pred):
    st.subheader("Results")
    left, right = st.columns([1, 1.15], gap="large")
    with left:
        st.image(loaded.image, caption="Uploaded image", width="stretch")
        with st.expander("What the model actually sees"):
            st.image(pred.model_input, caption="224×224 central crop after resizing (display only)")
            st.caption("The model sees only this centre region; edges of non-square images are cropped.")
    with right:
        code = pred.predicted_class
        st.markdown(
            f'<div class="card"><div class="label">Highest-probability category</div>'
            f'<div class="result-class">{CLASS_INFO[code][0]}</div>'
            f'<div class="sub">code: <code>{code}</code></div>'
            f'<div class="result-prob">{pct(pred.probabilities[pred.predicted_index])}</div>'
            f'<div class="sub">model probability (softmax output)</div></div>', unsafe_allow_html=True)
        st.caption("This number is the network’s softmax output for this image. It is not a calibrated "
                   "or clinically reliable confidence score.")
        if pred.ranked[0][1] < 0.5:
            st.info("The probability is spread over several categories; no single category dominates.")

        st.markdown("**Top three categories**")
        top3 = pd.DataFrame([{"Rank": i + 1, "Category": CLASS_INFO[c][0], "Code": c, "Probability": pct(p)}
                             for i, (c, p) in enumerate(pred.ranked[:3])])
        st.dataframe(top3, hide_index=True, width="stretch")

    st.markdown("**Probability for all seven categories (ranked)**")
    st.plotly_chart(_chart(pred.ranked), width="stretch", config={"displayModeBar": False})

    full = pd.DataFrame({"code": CLASSES, "category": [CLASS_INFO[c][0] for c in CLASSES],
                         "probability": pred.probabilities})
    with st.expander("Full probability table"):
        st.dataframe(full.assign(probability=full.probability.map(lambda p: f"{p:.6f}")),
                     hide_index=True, width="stretch")
        st.download_button("Download probabilities (CSV)", full.to_csv(index=False),
                           file_name="probabilities.csv", mime="text/csv")
    st.caption(f"Inference on {pred.device.upper()} in {pred.inference_ms:.0f} ms. "
               "This is a prediction for this single image only; no multi-image (lesion-level) aggregation is performed.")

    m = load_metrics()
    mel = f"{m['report'].loc['mel', 'recall'] * 100:.1f}%" if m else "about half"
    st.warning(
        f"**Read with caution.** On the held-out test images this model recognised melanoma in only "
        f"{mel} of cases (melanoma recall), so a prediction other than melanoma does not rule it out. "
        "More generally, no predicted category — including one usually considered benign — means a "
        "lesion is safe. Only a qualified dermatologist can assess a skin lesion.")


def render():
    st.title("Analyze Image")
    disclaimer()
    try:
        classifier = get_classifier()
    except CheckpointError as exc:
        st.error(f"The model could not be loaded. {exc}\n\nPlace `best_convnext_tiny.pth` in "
                 "`checkpoints/` (or set the HAM10000_CHECKPOINT environment variable).")
        return
    except Exception as exc:  # unexpected: log details, show a short message
        log.exception("Model loading failed")
        st.error(f"Unexpected error while loading the model: {type(exc).__name__}")
        return

    st.caption("Uploads are processed in memory only. This app does not save images to disk or "
               "keep them after your session.")
    up = st.file_uploader("Drag and drop a dermoscopic image, or browse", type=["jpg", "jpeg", "png"],
                          help="JPG, JPEG or PNG, up to 25 MB.")
    if up is None:
        st.info("Upload an image to begin.")
        return

    data = up.getvalue()
    key = hashlib.sha256(data).hexdigest()
    try:
        loaded = load_image(data, up.name)
    except ImageValidationError as exc:
        st.error(str(exc))
        return

    c1, c2 = st.columns([1.2, 1], gap="large")
    with c1:
        st.image(loaded.image, caption="Preview", width="stretch")
    with c2:
        i = loaded.info
        st.markdown("**File information**")
        st.table(pd.DataFrame({"": ["File name", "Format", "Dimensions", "Colour mode", "File size"],
                               " ": [i["filename"], i["format"], f"{i['width']} × {i['height']} px",
                                     i["mode"], f"{i['size_bytes'] / 1024:.1f} KB"]}).set_index(""))
        for w in loaded.warnings:
            st.warning(w)
        analyze = st.button("Analyze Image", type="primary")

    if analyze:
        try:
            with st.spinner("Running ConvNeXt-Tiny…"):
                st.session_state["result"] = (key, classifier.predict(loaded.image))
        except Exception as exc:
            log.exception("Inference failed")
            st.error(f"Inference failed ({type(exc).__name__}). Please try a different image.")
            return

    res = st.session_state.get("result")
    if res and res[0] == key:
        st.divider()
        _results(loaded, res[1])
