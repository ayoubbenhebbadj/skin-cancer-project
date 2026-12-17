"""HAM10000 skin lesion classification – academic demo (Streamlit).

Run:  streamlit run app.py
"""
import streamlit as st

from model.inference import pick_device
from views import analyze, home, model_info
from views.common import ASSETS, inject_css

st.set_page_config(page_title="HAM10000 Skin Lesion Classification", page_icon=str(ASSETS / "logo.png"),
                   layout="wide")
inject_css()

PAGES = {"Home": home.render, "Analyze Image": analyze.render, "Model Information": model_info.render}
st.session_state.setdefault("page", "Home")

with st.sidebar:
    st.image(str(ASSETS / "logo.png"), width=64)
    st.markdown("### HAM10000 Classifier")
    st.radio("Navigate", list(PAGES), key="page", label_visibility="collapsed")
    st.divider()
    st.caption(f"Model: ConvNeXt-Tiny · Device: {pick_device().type.upper()}")
    st.caption("Academic research prototype. Not a medical device.")

PAGES[st.session_state["page"]]()
