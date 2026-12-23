"""Admin & Staff Role-Based Operations Hub ('What is Updation Next')."""

import pandas as pd
import plotly.express as px
import streamlit as st

from src.member1_prediction import predict_demand
from src.member2_classification import predict_complaint_category
from src.ui_components import (
    PLOTLY_COLORS,
    check_artifacts_ready,
    load_cluster_profiles,
    load_daily_demand_data,
    load_metrics_cached,
    load_processed_data,
    render_header,
    render_kpi_card,
    render_missing_artifacts_warning,
    style_plotly_fig,
)


def render_admin_view() -> None:
    """Admin Portal: Strategic planning, next-day demand alerts, cluster priorities & model health."""
    render_header("Admin Portal — Planning, Priorities & Next Updates")

    if not check_artifacts_ready():
        render_missing_artifacts_warning()
        return

    df = load_processed_data()
    daily_df = load_daily_demand_data()
    profiles = load_cluster_profiles()
    metrics = load_metrics_cached()

    boroughs = sorted([b for b in df["Borough"].dropna().unique() if b != "UNKNOWN"])
    categories = sorted(df["Complaint Category"].dropna().unique().tolist())

    f1, f2 = st.columns(2)
    with f1:
        sel_zone = st.selectbox("Select Zone (Borough)", ["All Zones"] + boroughs, key="admin_zone")
    with f2:
        sel_type = st.selectbox("Select Infrastructure Type", ["All Types"] + categories, key="admin_type")

    active_b = boroughs if sel_zone == "All Zones" else [sel_zone]
    active_c = categories if sel_type == "All Types" else [sel_type]

    filtered = df[df["Borough"].isin(active_b) & df["Complaint Category"].isin(active_c)]

    total_req = len(filtered)
    open_req = int(total_req - filtered["Is Closed"].sum())
    avg_dur = filtered["Repair Duration Hours"].dropna().mean()
    avg_dur_str = f"{avg_dur:.1f} hrs" if pd.notna(avg_dur) else "N/A"

    latest_daily = daily_df[daily_df["Borough"].isin(active_b)]
    next_pred = 0.0
    if not latest_daily.empty:
        latest_date = latest_daily["Date"].max()
        for _, row in latest_daily[latest_daily["Date"] == latest_date].iterrows():
            next_pred += predict_demand(
                row["Borough"], latest_date, row["Previous Day Count"], row["Previous 7-Day Avg"]
            )

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Filtered Requests", f"{total_req:,}", f"{sel_zone} | {sel_type}")
    with k2:
        render_kpi_card("Open Backlog", f"{open_req:,}", "Pending field action")
    with k3:
        render_kpi_card("Avg Repair Time", avg_dur_str, "Closed requests")
    with k4:
        render_kpi_card("Next-Day Forecast", f"{next_pred:,.0f}", "Predicted volume (Member 1)")

    st.markdown("---")
    st.markdown("### What Needs Admin Attention Next (High-Priority Zones)")

    high_zones = profiles[profiles["Borough"].isin(active_b)].sort_values(
        by=["Open Request Count", "Total Request Count"], ascending=False
    )
    st.dataframe(
        high_zones[
            [
                "Borough",
                "Location Type",
                "Cluster Label",
                "Total Request Count",
                "Open Request Count",
                "Avg Repair Duration Hours",
            ]
        ].head(10),
        use_container_width=True,
        hide_index=True,
    )

    c1, c2 = st.columns(2)
    with c1:
        cat_counts = filtered["Complaint Category"].value_counts().reset_index()
        cat_counts.columns = ["Category", "Count"]
        fig_cat = px.bar(
            cat_counts,
            x="Category",
            y="Count",
            color="Category",
            title="Pending & Historical Volume by Infrastructure Type",
            color_discrete_sequence=PLOTLY_COLORS,
        )
        fig_cat.update_layout(showlegend=False)
        st.plotly_chart(style_plotly_fig(fig_cat), use_container_width=True)

    with c2:
        m1 = metrics["member1_regression"]["best_metrics"]
        m2 = metrics["member2_classification"]["best_metrics"]
        m3 = metrics["member3_clustering"]
        st.markdown("#### System Model Health (Live)")
        st.info(
            f"**Demand Regression ({metrics['member1_regression']['best_model']}):** "
            f"MAE = {m1['mae']:.2f}, RMSE = {m1['rmse']:.2f}, R² = {m1['r2']:.4f}\n\n"
            f"**Complaint Classifier ({metrics['member2_classification']['best_model']}):** "
            f"Accuracy = {m2['accuracy_pct']:.2f}%, F1 = {m2['f1_score']:.4f}\n\n"
            f"**Clustering (K-Means, k={m3['optimal_k']}):** "
            f"Silhouette Score = {m3['best_silhouette_score']:.4f}"
        )


def render_staff_view() -> None:
    """Staff Portal: Field work queue ('What is Updation Next') + quick complaint triage."""
    render_header("Staff Portal — Field Work Queue & Live Triage")

    if not check_artifacts_ready():
        render_missing_artifacts_warning()
        return

    df = load_processed_data()
    boroughs = sorted([b for b in df["Borough"].dropna().unique() if b != "UNKNOWN"])
    categories = sorted(df["Complaint Category"].dropna().unique().tolist())

    st.markdown("### 1. Staff Dispatch Filter (What to Fix Next)")
    s1, s2 = st.columns(2)
    with s1:
        staff_zone = st.selectbox("Assigned Zone (Borough)", ["All Zones"] + boroughs, key="staff_zone")
    with s2:
        staff_type = st.selectbox("Assigned Infrastructure Type", ["All Types"] + categories, key="staff_type")

    active_b = boroughs if staff_zone == "All Zones" else [staff_zone]
    active_c = categories if staff_type == "All Types" else [staff_type]

    open_queue = df[
        (df["Is Closed"] == 0)
        & (df["Borough"].isin(active_b))
        & (df["Complaint Category"].isin(active_c))
    ].sort_values("Created Date", ascending=False)

    k1, k2, k3 = st.columns(3)
    with k1:
        render_kpi_card("Open Tasks in Queue", f"{len(open_queue):,}", f"{staff_zone} | {staff_type}")
    with k2:
        top_loc = open_queue["Location Type"].mode()[0] if not open_queue.empty else "N/A"
        render_kpi_card("Top Location Type", str(top_loc), "Most frequent open site")
    with k3:
        top_agency = open_queue["Agency"].mode()[0] if not open_queue.empty else "N/A"
        render_kpi_card("Primary Agency", str(top_agency), "Responsible department")

    st.markdown("#### Latest Open Service Requests (Next Updation Queue)")
    if open_queue.empty:
        st.success("No open requests in the selected Zone & Infrastructure Type!")
    else:
        st.dataframe(
            open_queue[
                [
                    "Created Date",
                    "Borough",
                    "Complaint Category",
                    "Complaint Type",
                    "Location Type",
                    "Agency",
                    "Status",
                ]
            ].head(25),
            use_container_width=True,
            hide_index=True,
        )

    st.markdown("---")
    st.markdown("### 2. Quick Field Complaint Triage (Log & Classify New Request)")
    agencies = sorted(df["Agency"].dropna().unique().tolist())
    loc_types = sorted(df["Location Type"].dropna().unique().tolist())

    with st.form("staff_triage_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            t_boro = st.selectbox("Zone (Borough)", options=boroughs)
            t_agency = st.selectbox("Agency", options=agencies)
        with c2:
            t_loc = st.selectbox("Location Type", options=loc_types)
            t_dow = st.selectbox(
                "Day of Week",
                options=list(range(7)),
                format_func=lambda d: ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"][d],
            )
        with c3:
            t_month = st.slider("Month", 1, 12, 12)
            t_day = st.slider("Day", 1, 31, 23)
            t_hour = st.slider("Hour", 0, 23, 10)

        triage_btn = st.form_submit_button("Classify & Route Request", type="primary")

    if triage_btn:
        res = predict_complaint_category(t_boro, t_agency, t_loc, t_day, t_month, t_dow, t_hour)
        conf = f"{res['confidence_pct']:.1f}%" if res["confidence_pct"] is not None else "N/A"
        st.success(
            f"Routed Category: **{res['predicted_category']}** (Confidence: **{conf}**)"
        )
