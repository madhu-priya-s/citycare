"""Page 1: Overview Dashboard."""

import pandas as pd
import plotly.express as px
import streamlit as st

from src.member1_prediction import predict_demand
from src.ui_components import (
    PLOTLY_COLORS,
    check_artifacts_ready,
    load_daily_demand_data,
    load_metrics_cached,
    load_processed_data,
    render_header,
    render_kpi_card,
    render_missing_artifacts_warning,
    style_plotly_fig,
)


def render() -> None:
    render_header("Overview Dashboard")

    if not check_artifacts_ready():
        render_missing_artifacts_warning()
        return

    df = load_processed_data()
    daily_df = load_daily_demand_data()
    metrics = load_metrics_cached()

    # Filters
    st.markdown("### Dynamic Interactive Filters (Zone, Infrastructure Type & Date)")
    f_col1, f_col2, f_col3, f_col4 = st.columns([1.4, 1.1, 1.1, 1.2])

    min_date = df["Date"].min().date()
    max_date = df["Date"].max().date()
    with f_col1:
        date_range = st.date_input(
            "Date Range",
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date,
        )
    boroughs = sorted([b for b in df["Borough"].dropna().unique() if b != "UNKNOWN"])
    with f_col2:
        selected_boroughs = st.multiselect(
            "Zone (Borough)",
            options=boroughs,
            default=boroughs,
        )
    categories = sorted(df["Complaint Category"].dropna().unique().tolist())
    with f_col3:
        selected_categories = st.multiselect(
            "Type (Roads, Streetlights, etc.)",
            options=categories,
            default=categories,
        )
    top_locations = df["Location Type"].value_counts().head(20).index.tolist()
    with f_col4:
        selected_locations = st.multiselect(
            "Location / Asset Zone (Optional)",
            options=sorted(top_locations),
            default=[],
            placeholder="All Location Types",
        )

    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_d, end_d = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1])
    else:
        start_d, end_d = pd.to_datetime(min_date), pd.to_datetime(max_date)

    active_boroughs = selected_boroughs if selected_boroughs else boroughs
    active_categories = selected_categories if selected_categories else categories

    mask = (
        (df["Date"] >= start_d)
        & (df["Date"] <= end_d)
        & (df["Borough"].isin(active_boroughs))
        & (df["Complaint Category"].isin(active_categories))
    )
    if selected_locations:
        mask = mask & (df["Location Type"].isin(selected_locations))

    filtered = df[mask].copy()

    if filtered.empty:
        st.info("No records match the selected date range and borough filters.")
        return

    # Compute KPIs
    total_requests = len(filtered)
    closed_requests = int(filtered["Is Closed"].sum())
    open_requests = int(total_requests - closed_requests)
    avg_duration = filtered["Repair Duration Hours"].dropna().mean()
    avg_duration_str = f"{avg_duration:.1f} hrs" if pd.notna(avg_duration) else "N/A"

    # Live Member 1 predicted demand for latest observed day across selected boroughs
    latest_daily = daily_df[daily_df["Borough"].isin(selected_boroughs if selected_boroughs else boroughs)]
    if not latest_daily.empty:
        latest_date = latest_daily["Date"].max()
        latest_rows = latest_daily[latest_daily["Date"] == latest_date]
        predicted_total = sum(
            predict_demand(
                row["Borough"],
                latest_date,
                row["Previous Day Count"],
                row["Previous 7-Day Avg"],
            )
            for _, row in latest_rows.iterrows()
        )
        predicted_str = f"{predicted_total:,.0f}"
        pred_sub = f"Next-day est. ({latest_date.strftime('%Y-%m-%d')})"
    else:
        predicted_str = "N/A"
        pred_sub = "No daily data"

    optimal_k = metrics["member3_clustering"]["optimal_k"]

    # KPI Row
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    with k1:
        render_kpi_card("Total Requests", f"{total_requests:,}", "NYC 311 Filtered")
    with k2:
        render_kpi_card("Closed Requests", f"{closed_requests:,}", f"{(closed_requests/total_requests)*100:.1f}% resolved")
    with k3:
        render_kpi_card("Open Requests", f"{open_requests:,}", f"{(open_requests/total_requests)*100:.1f}% active")
    with k4:
        render_kpi_card("Avg Repair Duration", avg_duration_str, "Valid closed cases")
    with k5:
        render_kpi_card("Predicted Daily Demand", predicted_str, pred_sub)
    with k6:
        render_kpi_card("Identified Clusters", str(optimal_k), "K-Means optimal k")

    st.markdown("---")

    # Row 1 Charts: Daily Trend & Complaint Category Donut
    c1, c2 = st.columns([3, 2])
    with c1:
        trend_df = filtered.groupby("Date", as_index=False).size().rename(columns={"size": "Requests"})
        fig_trend = px.line(
            trend_df,
            x="Date",
            y="Requests",
            title="Daily Service-Request Trend",
            markers=True,
            color_discrete_sequence=["#00D4FF"],
        )
        st.plotly_chart(style_plotly_fig(fig_trend), use_container_width=True)

    with c2:
        cat_df = (
            filtered["Complaint Category"]
            .value_counts()
            .reset_index()
        )
        cat_df.columns = ["Category", "Count"]
        fig_donut = px.pie(
            cat_df,
            names="Category",
            values="Count",
            hole=0.52,
            title="Complaint Category Distribution",
            color_discrete_sequence=PLOTLY_COLORS,
        )
        st.plotly_chart(style_plotly_fig(fig_donut), use_container_width=True)

    # Row 2 Charts: Borough Requests, Repair Duration Comparison, Open vs Closed
    c3, c4, c5 = st.columns(3)
    with c3:
        boro_df = filtered["Borough"].value_counts().reset_index()
        boro_df.columns = ["Borough", "Requests"]
        fig_boro = px.bar(
            boro_df,
            x="Borough",
            y="Requests",
            title="Borough-Wise Requests",
            color="Borough",
            color_discrete_sequence=PLOTLY_COLORS,
        )
        fig_boro.update_layout(showlegend=False)
        st.plotly_chart(style_plotly_fig(fig_boro), use_container_width=True)

    with c4:
        dur_df = (
            filtered.dropna(subset=["Repair Duration Hours"])
            .groupby("Borough", as_index=False)["Repair Duration Hours"]
            .mean()
            .sort_values("Repair Duration Hours", ascending=False)
        )
        fig_dur = px.bar(
            dur_df,
            x="Borough",
            y="Repair Duration Hours",
            title="Avg Repair Duration by Borough (hrs)",
            color="Repair Duration Hours",
            color_continuous_scale="Teal",
        )
        st.plotly_chart(style_plotly_fig(fig_dur), use_container_width=True)

    with c5:
        status_df = pd.DataFrame(
            {
                "Status": ["Closed", "Open"],
                "Count": [closed_requests, open_requests],
            }
        )
        fig_status = px.pie(
            status_df,
            names="Status",
            values="Count",
            title="Open vs Closed Requests",
            color="Status",
            color_discrete_map={"Closed": "#14B8A6", "Open": "#F59E0B"},
        )
        st.plotly_chart(style_plotly_fig(fig_status), use_container_width=True)

    # Row 3: Geographic Maintenance Patterns Map
    geo_df = filtered.dropna(subset=["Latitude", "Longitude"]).copy()
    if not geo_df.empty:
        sample_geo = geo_df.sample(n=min(2500, len(geo_df)), random_state=42)
        fig_map = px.scatter_map(
            sample_geo,
            lat="Latitude",
            lon="Longitude",
            color="Complaint Category",
            hover_data=["Borough", "Complaint Type", "Status"],
            zoom=9.5,
            center={"lat": 40.7128, "lon": -74.0060},
            map_style="carto-darkmatter",
            title="Geographic Maintenance Patterns (NYC Sampled Coordinates)",
            color_discrete_sequence=PLOTLY_COLORS,
        )
        st.plotly_chart(style_plotly_fig(fig_map, height=430), use_container_width=True)
    else:
        st.info("Valid Latitude/Longitude coordinates are unavailable for the current filter.")
