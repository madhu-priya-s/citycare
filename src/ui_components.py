"""Shared UI/UX styling, KPI cards, and data/artifact loaders for CityCare."""

from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import (
    CLUSTER_PROFILES_PATH,
    DAILY_DEMAND_CSV_PATH,
    DATA_PROVENANCE_PATH,
    MODEL_METRICS_PATH,
    PROCESSED_CSV_PATH,
)
from src.evaluation import load_all_metrics

PALETTE = {
    "bg": "#0A192F",
    "card": "#112240",
    "card_border": "#1E3A5F",
    "cyan": "#00D4FF",
    "teal": "#14B8A6",
    "amber": "#F59E0B",
    "coral": "#F43F5E",
    "text": "#F0F6FC",
    "muted": "#94A3B8",
}

PLOTLY_COLORS = ["#00D4FF", "#14B8A6", "#38BDF8", "#F59E0B", "#A78BFA", "#F43F5E"]


def inject_custom_css() -> None:
    """Inject modern dark-navy smart-city CSS theme."""
    st.markdown(
        """
        <style>
        .stApp {
            background-color: #0A192F;
            color: #F0F6FC;
        }
        [data-testid="stSidebar"] {
            background-color: #081224;
            border-right: 1px solid #1E3A5F;
        }
        .citycare-header {
            background: linear-gradient(135deg, #0F2747 0%, #112240 60%, #0D3B49 100%);
            border: 1px solid #1E3A5F;
            border-left: 5px solid #00D4FF;
            border-radius: 14px;
            padding: 1.25rem 1.5rem;
            margin-bottom: 1.25rem;
            box-shadow: 0 8px 24px rgba(0, 0, 0, 0.25);
        }
        .citycare-title {
            font-size: 2.0rem;
            font-weight: 800;
            letter-spacing: 0.08em;
            color: #FFFFFF;
            margin: 0;
        }
        .citycare-subtitle {
            font-size: 1.0rem;
            font-weight: 500;
            color: #00D4FF;
            margin: 0.25rem 0 0 0;
        }
        .citycare-tagline {
            font-size: 0.88rem;
            color: #94A3B8;
            margin: 0.2rem 0 0 0;
            font-style: italic;
        }
        .kpi-card {
            background-color: #112240;
            border: 1px solid #1E3A5F;
            border-top: 3px solid #00D4FF;
            border-radius: 12px;
            padding: 1rem 1.1rem;
            box-shadow: 0 4px 14px rgba(0, 0, 0, 0.2);
            margin-bottom: 0.75rem;
        }
        .kpi-label {
            font-size: 0.80rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #94A3B8;
            margin-bottom: 0.3rem;
        }
        .kpi-value {
            font-size: 1.55rem;
            font-weight: 700;
            color: #FFFFFF;
        }
        .kpi-delta {
            font-size: 0.78rem;
            color: #14B8A6;
            margin-top: 0.2rem;
        }
        .info-card {
            background-color: #112240;
            border: 1px solid #1E3A5F;
            border-radius: 12px;
            padding: 1.2rem 1.3rem;
            margin-bottom: 1rem;
            box-shadow: 0 4px 14px rgba(0, 0, 0, 0.18);
        }
        .member-badge {
            display: inline-block;
            background: rgba(0, 212, 255, 0.15);
            color: #00D4FF;
            border: 1px solid rgba(0, 212, 255, 0.35);
            border-radius: 999px;
            padding: 0.2rem 0.75rem;
            font-size: 0.78rem;
            font-weight: 600;
            margin-bottom: 0.5rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_header(page_subtitle: Optional[str] = None) -> None:
    """Render main CityCare smart-city banner."""
    extra = f" — {page_subtitle}" if page_subtitle else ""
    st.markdown(
        f"""
        <div class="citycare-header">
            <div class="citycare-title">CITYCARE</div>
            <div class="citycare-subtitle">Smart Urban Infrastructure &amp; Maintenance Intelligence{extra}</div>
            <div class="citycare-tagline">"Predict. Classify. Cluster. Build Better Cities." &nbsp;|&nbsp; Data Source: NYC 311 Open Data</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, subtext: str = "") -> None:
    """Render a styled KPI card."""
    sub_html = f'<div class="kpi-delta">{subtext}</div>' if subtext else ""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_plotly_fig(fig: go.Figure, height: int = 380) -> go.Figure:
    """Apply consistent dark-navy Plotly styling."""
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(17, 34, 64, 0.0)",
        plot_bgcolor="rgba(17, 34, 64, 0.45)",
        font=dict(color="#F0F6FC", family="sans-serif"),
        height=height,
        margin=dict(l=20, r=20, t=45, b=20),
        legend=dict(bgcolor="rgba(10, 25, 47, 0.6)", bordercolor="#1E3A5F", borderwidth=1),
    )
    fig.update_xaxes(gridcolor="rgba(148, 163, 184, 0.12)")
    fig.update_yaxes(gridcolor="rgba(148, 163, 184, 0.12)")
    return fig


def check_artifacts_ready() -> bool:
    """Return True if processed data and trained model metrics exist."""
    return (
        PROCESSED_CSV_PATH.exists()
        and DAILY_DEMAND_CSV_PATH.exists()
        and MODEL_METRICS_PATH.exists()
    )


def render_missing_artifacts_warning() -> None:
    """Show a helpful setup message if train_all.py has not been run yet."""
    st.warning(
        "Trained models and processed datasets were not found yet. "
        "Please run `python train_all.py` in your terminal, or upload a NYC 311 CSV "
        "in the sidebar and click **Process & Train Models**."
    )


@st.cache_data(show_spinner=False)
def load_processed_data() -> pd.DataFrame:
    df = pd.read_csv(PROCESSED_CSV_PATH, low_memory=False)
    df["Created Date"] = pd.to_datetime(df["Created Date"], errors="coerce")
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    return df


@st.cache_data(show_spinner=False)
def load_daily_demand_data() -> pd.DataFrame:
    df = pd.read_csv(DAILY_DEMAND_CSV_PATH)
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    return df


@st.cache_data(show_spinner=False)
def load_cluster_profiles() -> pd.DataFrame:
    return pd.read_csv(CLUSTER_PROFILES_PATH)


@st.cache_data(show_spinner=False)
def load_metrics_cached() -> Dict[str, Any]:
    return load_all_metrics(MODEL_METRICS_PATH)


def load_provenance_text() -> str:
    if DATA_PROVENANCE_PATH.exists():
        return DATA_PROVENANCE_PATH.read_text(encoding="utf-8")
    return "Data provenance report not generated yet. Run `python train_all.py`."
