"""Shared UI helpers: styling, disclaimer, metric loading, formatting."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"
METRICS = ASSETS / "metrics"

ACCENT = "#0F5C7A"
MUTED = "#9FB6C3"

DISCLAIMER = (
    "This application is an academic research prototype for skin lesion image classification. "
    "It is not a medical device and must not be used to diagnose skin cancer or make medical "
    "decisions. Predictions may be incorrect. Consult a qualified dermatologist for medical "
    "assessment."
)

CSS = f"""
<style>
.block-container {{ max-width: 1100px; padding-top: 1.8rem; }}
h1, h2, h3 {{ letter-spacing: -0.01em; }}
.disclaimer {{ border-left: 4px solid #B45309; background: #FFF7ED; color: #7C2D12;
  padding: .7rem 1rem; border-radius: 6px; font-size: .9rem; margin: .5rem 0 1.2rem 0; }}
.card {{ border: 1px solid #DCE5EB; border-radius: 10px; padding: 1rem 1.2rem; background: #fff; height: 100%; }}
.card .label {{ color: #5B6B78; font-size: .78rem; text-transform: uppercase; letter-spacing: .06em; }}
.card .value {{ color: {ACCENT}; font-size: 1.7rem; font-weight: 650; line-height: 1.2; }}
.card .sub {{ color: #5B6B78; font-size: .85rem; }}
.result-class {{ font-size: 1.5rem; font-weight: 650; color: #1B2733; margin: .15rem 0; }}
.result-prob {{ font-size: 2.2rem; font-weight: 700; color: {ACCENT}; }}
.small-note {{ color: #5B6B78; font-size: .84rem; }}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def disclaimer() -> None:
    st.markdown(f'<div class="disclaimer"><strong>Academic research prototype.</strong> {DISCLAIMER}</div>',
                unsafe_allow_html=True)


def card(label: str, value: str, sub: str = "") -> None:
    st.markdown(f'<div class="card"><div class="label">{label}</div>'
                f'<div class="value">{value}</div><div class="sub">{sub}</div></div>',
                unsafe_allow_html=True)


def pct(p: float) -> str:
    return "<0.1%" if 0 < p < 0.001 else f"{p * 100:.1f}%"


@st.cache_data(show_spinner=False)
def load_metrics() -> dict | None:
    """Read the metric files saved by the notebook. Returns None if unavailable."""
    try:
        overall = pd.read_csv(METRICS / "test_metrics.csv").iloc[0].to_dict()
        report = pd.read_csv(METRICS / "test_report.csv", index_col=0)
        lesion = pd.read_csv(METRICS / "lesion_level_metrics.csv").iloc[0].to_dict()
        return {"overall": overall, "report": report, "lesion": lesion}
    except Exception:
        return None
