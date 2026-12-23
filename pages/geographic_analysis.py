"""Page 5: Geographic Analysis (NYC 311 Coordinates)."""

import plotly.express as px
import streamlit as st

from src.ui_components import (
    PLOTLY_COLORS,
    check_artifacts_ready,
    load_processed_data,
    render_header,
    render_kpi_card,
    render_missing_artifacts_warning,
    style_plotly_fig,
)


def render() -> None:
    render_header("Geographic Analysis — New York City")

    if not check_artifacts_ready():
        render_missing_artifacts_warning()
        return

    df = load_processed_data()
    geo_df = df.dropna(subset=["Latitude", "Longitude"]).copy()

    if geo_df.empty:
        st.warning("No valid Latitude/Longitude coordinates are available in this dataset.")
        return

    boroughs = sorted([b for b in geo_df["Borough"].unique() if b != "UNKNOWN"])
    categories = sorted(geo_df["Complaint Category"].unique().tolist())

    c1, c2, c3 = st.columns([2, 2, 1])
    with c1:
        sel_boroughs = st.multiselect("Filter Boroughs", options=boroughs, default=boroughs)
    with c2:
        sel_cats = st.multiselect("Filter Complaint Categories", options=categories, default=categories)
    with c3:
        max_points = st.slider("Map Sample Limit", min_value=500, max_value=5000, value=2500, step=500)

    filtered = geo_df[
        geo_df["Borough"].isin(sel_boroughs if sel_boroughs else boroughs)
        & geo_df["Complaint Category"].isin(sel_cats if sel_cats else categories)
    ]

    if filtered.empty:
        st.info("No geocoded requests match your current filters.")
        return

    k1, k2, k3 = st.columns(3)
    with k1:
        render_kpi_card("Geocoded Requests", f"{len(filtered):,}", "Valid NYC coordinates")
    with k2:
        render_kpi_card("Boroughs Shown", str(filtered["Borough"].nunique()), "New York City")
    with k3:
        render_kpi_card("Top Category", str(filtered["Complaint Category"].mode()[0]), "Most frequent")

    sample_df = filtered.sample(n=min(max_points, len(filtered)), random_state=42)
    fig_map = px.scatter_map(
        sample_df,
        lat="Latitude",
        lon="Longitude",
        color="Complaint Category",
        hover_data=["Borough", "Complaint Type", "Location Type", "Status"],
        zoom=9.8,
        center={"lat": 40.7128, "lon": -74.0060},
        map_style="carto-darkmatter",
        title="NYC 311 Spatial Distribution of Infrastructure Complaints",
        color_discrete_sequence=PLOTLY_COLORS,
    )
    st.plotly_chart(style_plotly_fig(fig_map, height=540), use_container_width=True)

    st.caption(
        "Geographic Attribution: All coordinates represent New York City (NYC 311) service locations."
    )
