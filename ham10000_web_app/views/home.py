import pandas as pd
import streamlit as st

from model.constants import CLASSES, CLASS_INFO, SPLIT_COUNTS, SPLIT_LESIONS
from .common import card, disclaimer


def _go_analyze():
    st.session_state["page"] = "Analyze Image"


def render():
    st.title("HAM10000 Skin Lesion Classification")
    st.markdown(
        "An interactive demonstration of a deep-learning model that assigns a dermoscopic image to "
        "one of seven lesion categories from the HAM10000 dataset. Upload an image, run the model, "
        "and inspect the probability it assigns to every category."
    )
    disclaimer()

    c1, c2, c3, c4 = st.columns(4)
    with c1: card("Dataset", "HAM10000", "10,015 dermoscopic images")
    with c2: card("Model", "ConvNeXt-Tiny", "ImageNet-initialised, fine-tuned")
    with c3: card("Categories", "7", "single-label classification")
    with c4: card("Input", "224 × 224", "after resize + centre crop")

    st.write("")
    st.button("Analyze an image →", type="primary", on_click=_go_analyze)

    st.subheader("Dataset")
    tot = {k: sum(v.values()) for k, v in SPLIT_COUNTS.items()}
    st.markdown(
        f"HAM10000 (“Human Against Machine with 10000 training images”) is a public collection of "
        f"dermoscopic images. The project splits it by **lesion**, so images of the same lesion never "
        f"appear in more than one split: **{tot['train']:,}** training images "
        f"({SPLIT_LESIONS['train']:,} lesions), **{tot['val']:,}** validation "
        f"({SPLIT_LESIONS['val']:,}) and **{tot['test']:,}** test ({SPLIT_LESIONS['test']:,})."
    )

    st.subheader("The seven categories")
    rows = [{"Code": c, "Category": CLASS_INFO[c][0], "Description": CLASS_INFO[c][1],
             "Train": SPLIT_COUNTS["train"][c], "Val": SPLIT_COUNTS["val"][c],
             "Test": SPLIT_COUNTS["test"][c]} for c in CLASSES]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("Image counts per split. The dataset is strongly imbalanced: melanocytic nevi make up "
               "about two thirds of the images.")
