"""Page 4: Member 3 – Maintenance Pattern Clustering."""

import pandas as pd
import plotly.express as px
import streamlit as st

from src.ui_components import (
    PLOTLY_COLORS,
    check_artifacts_ready,
    load_cluster_profiles,
    load_metrics_cached,
    render_header,
    render_kpi_card,
    render_missing_artifacts_warning,
    style_plotly_fig,
)


def render() -> None:
    render_header("Member 3: Maintenance Pattern Clustering")

    if not check_artifacts_ready():
        render_missing_artifacts_warning()
        return

    metrics = load_metrics_cached()
    m3 = metrics["member3_clustering"]
    profiles = load_cluster_profiles()

    k1, k2, k3 = st.columns(3)
    with k1:
        render_kpi_card("Optimal Clusters (k)", str(m3["optimal_k"]), "Selected via Silhouette Score")
    with k2:
        render_kpi_card(
            "Silhouette Score",
            f"{m3['best_silhouette_score']:.4f}",
            "Cluster separation quality (not accuracy)",
        )
    with k3:
        render_kpi_card(
            "Area Profiles Clustered",
            str(m3["num_area_profiles"]),
            "Borough × Location Type groups",
        )

    st.markdown("---")
    st.markdown("### Dynamic Zone & Infrastructure Type Filter")
    f1, f2, f3 = st.columns(3)
    boroughs = sorted(profiles["Borough"].dropna().unique().tolist())
    cluster_labels = sorted(profiles["Cluster Label"].dropna().unique().tolist())
    with f1:
        sel_boroughs = st.multiselect("Filter Zone (Borough)", options=boroughs, default=boroughs)
    with f2:
        sel_clusters = st.multiselect("Filter Maintenance Tier", options=cluster_labels, default=cluster_labels)
    with f3:
        focus_type = st.selectbox(
            "Highlight Infrastructure Type",
            options=["All", "Roads", "Drainage", "Streetlights", "Waste", "Other"],
        )

    filtered_profiles = profiles[
        profiles["Borough"].isin(sel_boroughs if sel_boroughs else boroughs)
        & profiles["Cluster Label"].isin(sel_clusters if sel_clusters else cluster_labels)
    ].copy()
    if focus_type != "All" and f"Pct {focus_type}" in filtered_profiles.columns:
        filtered_profiles = filtered_profiles[filtered_profiles[f"Pct {focus_type}"] > 0]

    if filtered_profiles.empty:
        st.info("No area profiles match the selected filters.")
        return

    c1, c2 = st.columns(2)

    with c1:
        elbow_df = pd.DataFrame(
            [{"k": int(k), "Inertia": v} for k, v in m3["elbow_inertias"].items()]
        )
        fig_elbow = px.line(
            elbow_df,
            x="k",
            y="Inertia",
            markers=True,
            title="Elbow Method (Inertia vs Number of Clusters k)",
            color_discrete_sequence=["#00D4FF"],
        )
        st.plotly_chart(style_plotly_fig(fig_elbow), use_container_width=True)

    with c2:
        sil_df = pd.DataFrame(
            [{"k": int(k), "Silhouette Score": v} for k, v in m3["silhouette_scores"].items()]
        )
        fig_sil = px.bar(
            sil_df,
            x="k",
            y="Silhouette Score",
            title="Silhouette Score Comparison Across k",
            color_discrete_sequence=["#14B8A6"],
        )
        st.plotly_chart(style_plotly_fig(fig_sil), use_container_width=True)

    c3, c4 = st.columns([3, 2])
    with c3:
        fig_pca = px.scatter(
            filtered_profiles,
            x="PCA1",
            y="PCA2",
            color="Cluster Label",
            size="Total Request Count",
            hover_data=["Borough", "Location Type", "Total Request Count", "Avg Repair Duration Hours"],
            title="2D PCA Visualization of Maintenance Clusters",
            color_discrete_sequence=PLOTLY_COLORS,
        )
        st.plotly_chart(style_plotly_fig(fig_pca, height=420), use_container_width=True)

    with c4:
        dist_df = (
            filtered_profiles["Cluster Label"]
            .value_counts()
            .reset_index()
        )
        dist_df.columns = ["Cluster Label", "Areas"]
        fig_dist = px.pie(
            dist_df,
            names="Cluster Label",
            values="Areas",
            hole=0.45,
            title="Filtered Cluster Distribution",
            color_discrete_sequence=PLOTLY_COLORS,
        )
        st.plotly_chart(style_plotly_fig(fig_dist, height=420), use_container_width=True)

    st.markdown("### Area-Wise Maintenance Profile Table")
    display_cols = [
        "Borough",
        "Location Type",
        "Cluster Label",
        "Total Request Count",
        "Open Request Count",
        "Closed Request Pct",
        "Avg Repair Duration Hours",
    ]
    if focus_type != "All" and f"Pct {focus_type}" in filtered_profiles.columns:
        display_cols.append(f"Pct {focus_type}")
    available_display = [c for c in display_cols if c in filtered_profiles.columns]
    st.dataframe(
        filtered_profiles[available_display].sort_values("Total Request Count", ascending=False),
        use_container_width=True,
        hide_index=True,
    )
