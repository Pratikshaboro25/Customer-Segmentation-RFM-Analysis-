"""Shared data loading, theme and UI helpers for the CustomerIQ dashboard."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from customeriq.rfm import SEGMENT_ORDER  # noqa: E402

__all__ = ["SEGMENT_ORDER"]

DATA = ROOT / "data" / "processed"

# Validated categorical order (fixed; colour follows the entity, never its rank).
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
SEGMENT_COLORS = dict(zip(SEGMENT_ORDER, SERIES, strict=True))
BLUES = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
TEXT, TEXT_2, GRID, SURFACE = "#191919", "#666666", "#eceef1", "#ffffff"
MODEL_COLORS = {"Recency baseline": "#9a9a9a", "Logistic Regression": SERIES[0], "Random Forest": SERIES[1]}

pio.templates["customeriq"] = go.layout.Template(layout=go.Layout(
    font=dict(family="Inter, Segoe UI, system-ui, sans-serif", size=13, color=TEXT),
    paper_bgcolor=SURFACE, plot_bgcolor=SURFACE, colorway=SERIES,
    margin=dict(l=10, r=10, t=64, b=10),
    xaxis=dict(automargin=True, gridcolor=GRID, linecolor="#d0d3d8", zeroline=False, tickfont=dict(color=TEXT_2), title_font=dict(color=TEXT_2)),
    yaxis=dict(automargin=True, gridcolor=GRID, linecolor="#d0d3d8", zeroline=False, tickfont=dict(color=TEXT_2), title_font=dict(color=TEXT_2)),
    legend=dict(orientation="h", yanchor="bottom", y=1.0, x=1, xanchor="right", font=dict(color=TEXT_2), title_text=""),
    hoverlabel=dict(bgcolor="#ffffff", bordercolor="#d0d3d8", font=dict(color=TEXT, size=12)),
    title=dict(font=dict(size=14, color=TEXT), x=0.005, xanchor="left", y=0.98, yanchor="top"),
    bargap=0.25,
))
pio.templates.default = "customeriq"

CSS = """
<style>
.block-container {padding-top: 2.2rem; max-width: 1280px;}
h1 {font-size: 1.6rem !important; font-weight: 650 !important; letter-spacing: -0.01em;}
h2, h3 {font-weight: 600 !important; letter-spacing: -0.005em;}
[data-testid="stMetricValue"] {font-size: 1.55rem; font-weight: 600;}
[data-testid="stMetricLabel"] p {color: #555; font-size: 0.82rem;}
.ciq-note {color: #5f6368; font-size: 0.85rem; line-height: 1.45;}
.ciq-tag {display:inline-block; padding:2px 8px; border-radius:4px; background:#fff4e5; color:#7a4a00;
          font-size:0.78rem; font-weight:600; margin-bottom:6px;}
</style>
"""


def setup(title: str, subtitle: str) -> None:
    st.markdown(CSS, unsafe_allow_html=True)
    st.title(title)
    st.markdown(f"<div class='ciq-note'>{subtitle}</div>", unsafe_allow_html=True)


def note(text: str) -> None:
    st.markdown(f"<div class='ciq-note'>{text}</div>", unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def load_parquet(name: str) -> pd.DataFrame:
    return pd.read_parquet(DATA / f"{name}.parquet")


@st.cache_data(show_spinner=False)
def load_csv(name: str, **kw) -> pd.DataFrame:
    return pd.read_csv(DATA / f"{name}.csv", **kw)


@st.cache_data(show_spinner=False)
def summary() -> dict:
    return json.loads((DATA / "summary.json").read_text(encoding="utf-8"))


def gbp(x: float, decimals: int = 0) -> str:
    if pd.isna(x):
        return "n/a"
    if abs(x) >= 1e6:
        return f"£{x / 1e6:,.2f}M"
    if abs(x) >= 1e4:
        return f"£{x / 1e3:,.1f}K"
    return f"£{x:,.{decimals}f}"


def pct(x: float, decimals: int = 1) -> str:
    return "n/a" if pd.isna(x) else f"{x * 100:.{decimals}f}%"


def chart(fig: go.Figure, key: str | None = None, height: int | None = None) -> None:
    if height:
        fig.update_layout(height=height)
    st.plotly_chart(fig, theme=None, key=key, config={"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]})


def download(df: pd.DataFrame, filename: str, label: str = "Download CSV", key: str | None = None) -> None:
    st.download_button(label, df.to_csv(index=False).encode("utf-8"), file_name=filename, mime="text/csv",
                       key=key or f"dl_{filename}", icon=":material/download:")


RWR_HELP = "Inactivity score × last-365-day net revenue. A prioritisation indicator, not a forecast of lost revenue"
OBS_HELP = "Net revenue in the 365 days after first purchase; blank if not fully observed"
SCORE_HELP = "Model score 0–1 for no order in the next 90 days (uncalibrated). Blank = no order in the last 365 days (not scored)"

CUSTOMER_COLUMNS = {
    "Net revenue (£)": st.column_config.NumberColumn(format="£%.0f"),
    "AOV (£)": st.column_config.NumberColumn(format="£%.0f"),
    "Risk-weighted revenue (£)": st.column_config.NumberColumn(format="£%.0f", help=RWR_HELP),
    "Observed 365-day revenue (£)": st.column_config.NumberColumn(format="£%.0f", help=OBS_HELP),
    "Inactivity score": st.column_config.NumberColumn(format="%.2f", help=SCORE_HELP),
}


def customers_view(c: pd.DataFrame) -> pd.DataFrame:
    """Columns shown in customer tables and downloads."""
    cols = {
        "customer_id": "Customer ID", "country": "Country", "segment": "Segment", "cluster_label": "Cluster",
        "orders": "Orders", "net_revenue": "Net revenue (£)", "aov": "AOV (£)", "recency_days": "Days since last order",
        "r_score": "R", "f_score": "F", "m_score": "M", "inactivity_prob": "Inactivity score",
        "risk_weighted_revenue": "Risk-weighted revenue (£)", "observed_365d_revenue": "Observed 365-day revenue (£)",
    }
    return c[list(cols)].rename(columns=cols)
