"""Main Streamlit entry point for CityCare – Smart Urban Infrastructure & Maintenance Intelligence."""

from pathlib import Path
import sys

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pages import (
    about_project,
    admin_staff_portal,
    classification,
    clustering,
    geographic_analysis,
    model_performance,
    overview,
    prediction,
    team_contributions,
)
from src.config import RAW_DATA_DIR, ensure_directories
from src.ui_components import check_artifacts_ready, inject_custom_css
from train_all import run_all_training

st.set_page_config(
    page_title="CityCare | Smart Urban Maintenance Intelligence",
    page_icon="🏙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_custom_css()

PAGES = {
    "Admin Portal (Planning & Updates)": admin_staff_portal.render_admin_view,
    "Staff Portal (Field Queue & Triage)": admin_staff_portal.render_staff_view,
    "Overview Dashboard": overview.render,
    "Maintenance Demand Prediction": prediction.render,
    "Complaint Classification": classification.render,
    "Maintenance Clustering": clustering.render,
    "Geographic Analysis": geographic_analysis.render,
    "Model Performance": model_performance.render,
    "Team Contributions": team_contributions.render,
    "About Project": about_project.render,
}

with st.sidebar:
    st.markdown("## 🏙️ CITYCARE")
    st.caption("Predict. Classify. Cluster. Build Better Cities.")
    st.markdown("---")

    portal_mode = st.radio(
        "Dashboard Mode",
        options=["Admin & Staff (2-Page View)", "Full Analytics (All Pages)"],
        index=0,
    )
    if portal_mode == "Admin & Staff (2-Page View)":
        nav_options = [
            "Admin Portal (Planning & Updates)",
            "Staff Portal (Field Queue & Triage)",
        ]
    else:
        nav_options = [
            "Overview Dashboard",
            "Maintenance Demand Prediction",
            "Complaint Classification",
            "Maintenance Clustering",
            "Geographic Analysis",
            "Model Performance",
            "Team Contributions",
            "About Project",
        ]

    selected_page = st.radio("Navigation", options=nav_options)

    st.markdown("---")
    st.markdown("### Dataset Upload (NYC 311 CSV)")
    uploaded_file = st.file_uploader(
        "Upload NYC 311 CSV",
        type=["csv"],
        help="Upload a CSV exported from NYC 311 Open Data to reprocess and retrain all models.",
    )
    if uploaded_file is not None:
        if st.button("Process & Train Models", type="primary", use_container_width=True):
            ensure_directories()
            target_csv = RAW_DATA_DIR / uploaded_file.name
            target_csv.write_bytes(uploaded_file.getbuffer())
            with st.spinner("Running preprocessing and training all 3 ML models..."):
                run_all_training(csv_path=target_csv, auto_download=False)
            st.cache_data.clear()
            st.success("Dataset processed and all 3 models trained successfully!")
            st.rerun()

    st.markdown("---")
    status_txt = "Models Ready" if check_artifacts_ready() else "Training Required"
    st.caption(f"System Status: **{status_txt}**")
    st.caption("Source: NYC 311 Open Data")

PAGES[selected_page]()
