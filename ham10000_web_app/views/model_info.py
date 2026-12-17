import pandas as pd
import streamlit as st

from model.constants import CLASSES, CLASS_INFO, SPLIT_COUNTS
from .common import METRICS, card, disclaimer, load_metrics


def render():
    st.title("Model Information")
    disclaimer()
    m = load_metrics()
    t1, t2, t3, t4, t5 = st.tabs(["Architecture", "Dataset", "Training & evaluation", "Performance", "Limitations"])

    with t1:
        st.markdown(
            "**ConvNeXt-Tiny** (Liu et al., 2022) is a convolutional network modernised with design "
            "choices from vision transformers (large 7×7 depth-wise kernels, LayerNorm, GELU, inverted "
            "bottlenecks). The torchvision implementation is used, initialised from ImageNet-1K "
            "weights; its final linear layer was replaced by a 768 → 7 layer. The checkpoint contains "
            "27.8 M parameters.")
        st.markdown("**Inference pipeline (identical to validation/test in training)**")
        st.table(pd.DataFrame({"Step": ["Colour conversion", "Resize (shorter side)", "Centre crop",
                                        "Scale + normalise", "Output"],
                               "Setting": ["RGB", "236 px, bilinear", "224 × 224", "ImageNet mean/std",
                                           "7 logits → softmax"]}).set_index("Step"))
        st.caption("Class order: " + ", ".join(CLASSES))

    with t2:
        st.markdown(
            "HAM10000 contains 10,015 dermoscopic images of pigmented lesions in seven diagnostic "
            "categories. It was collected at two sites (Austria and Australia) and is a standard "
            "benchmark for dermoscopic classification. Splits are grouped by lesion with no overlap.")
        df = pd.DataFrame(SPLIT_COUNTS).loc[CLASSES]
        df.index = [f"{c} – {CLASS_INFO[c][0]}" for c in CLASSES]
        df.loc["Total"] = df.sum()
        st.dataframe(df.rename(columns=str.capitalize), width="stretch")

    with t3:
        st.markdown(
            "- **Fine-tuning:** all layers, AdamW (lr 1e-4, weight decay 1e-4), batch size 16, up to 10 epochs.\n"
            "- **Loss:** cross-entropy with class weights inversely proportional to class frequency.\n"
            "- **Augmentation (training only):** resize 256, random-resized crop 224, flips, ±20° rotation, mild colour jitter.\n"
            "- **Schedule:** reduce-on-plateau on validation macro-F1; early stopping (patience 4); mixed precision on GPU.\n"
            "- **Model selection:** checkpoint with the best validation macro-F1 (epoch 9, 0.789). "
            "ConvNeXt-Tiny was preferred over EfficientNet-B0 variants, Swin-Tiny and a ConvNeXt + Swin "
            "ensemble on validation macro-F1.\n"
            "- **Final evaluation:** held-out test split, image level (each image scored independently).")

    with t4:
        if not m:
            st.warning("Metric files were not found in assets/metrics.")
        else:
            o = m["overall"]
            st.markdown("**Test set, image level** (1,441 images)")
            a, b, c, d = st.columns(4)
            with a: card("Accuracy", f"{o['accuracy']*100:.2f}%")
            with b: card("Balanced accuracy", f"{o['balanced_accuracy']*100:.2f}%")
            with c: card("Macro-F1", f"{o['macro_f1']*100:.2f}%")
            with d: card("Weighted-F1", f"{o['weighted_f1']*100:.2f}%")
            r = m["report"].loc[CLASSES].copy()
            r.insert(0, "category", [CLASS_INFO[c][0] for c in CLASSES])
            for col in ("precision", "recall", "f1-score"):
                r[col] = (r[col] * 100).round(1)
            r["support"] = r["support"].astype(int)
            st.dataframe(r, width="stretch")
            st.caption("Precision, recall and F1 in %. Support = number of test images.")
            if (METRICS / "test_confusion_matrix.png").is_file():
                st.image(str(METRICS / "test_confusion_matrix.png"),
                         caption="Row-normalised test confusion matrix (rows: true class).", width=620)
            les = m["lesion"]
            with st.expander("Offline lesion-level evaluation (not what this app does)"):
                st.markdown(
                    f"In the project evaluation, probabilities of all test images of the same lesion were "
                    f"averaged ({int(les['number_of_lesions'])} lesions): accuracy {les['accuracy']*100:.2f}%, "
                    f"balanced accuracy {les['balanced_accuracy']*100:.2f}%, macro-F1 {les['macro_f1']*100:.2f}%. "
                    "This web app scores a single image and does not aggregate; the figures above "
                    "(image level) are the relevant ones.")

    with t5:
        mel = f"{m['report'].loc['mel','recall']*100:.1f}%" if m else "≈54%"
        st.markdown(
            f"- **Melanoma recall is low ({mel} on test images).** In the confusion matrix, roughly one in five "
            "melanoma images is predicted as melanocytic nevus and almost one in five as benign keratosis. "
            "A non-melanoma prediction must never be read as reassurance.\n"
            "- **Small classes, noisy estimates.** The test set has only 9 dermatofibroma and 21 vascular "
            "images; their metrics have wide uncertainty. Test performance is also lower than validation "
            "(macro-F1 78.9% validation vs 68.8% test).\n"
            "- **Class imbalance and uncalibrated probabilities.** Class-weighted training shifts the output "
            "probabilities; they are not calibrated likelihoods and not clinical confidence.\n"
            "- **Narrow data.** Dermoscopic images from two sites; no evaluation on smartphone photos, other "
            "devices, other populations or skin types, or any external dataset.\n"
            "- **Single image, centre crop.** Only the central 224×224 region (after resizing) is analysed; "
            "no clinical history, no multi-image aggregation.\n"
            "- **Closed label set.** Anything that is not one of the seven categories is still forced into one.\n"
            "- **Not a medical device.** No regulatory validation of any kind.")
