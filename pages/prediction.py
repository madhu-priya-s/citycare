"""Page 2: Member 1 – Maintenance Demand Prediction."""

from datetime import date

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import VALID_BOROUGHS
from src.member1_prediction import predict_demand
from src.ui_components import (
    check_artifacts_ready,
    load_daily_demand_data,
    load_metrics_cached,
    render_header,
    render_kpi_card,
    render_missing_artifacts_warning,
    style_plotly_fig,
)


def render() -> None:
    render_header("Member 1: Maintenance Demand Prediction")

    if not check_artifacts_ready():
        render_missing_artifacts_warning()
        return

    metrics = load_metrics_cached()
    m1 = metrics["member1_regression"]
    daily_df = load_daily_demand_data()

    available_boroughs = sorted(daily_df["Borough"].unique().tolist()) or VALID_BOROUGHS

    st.markdown("### Interactive Demand Forecast (Unseen Input)")
    with st.form("demand_prediction_form"):
        col1, col2 = st.columns(2)
        with col1:
            borough = st.selectbox("Select NYC Borough", options=available_boroughs)
            target_date = st.date_input("Select Target Date", value=date.today())
        with col2:
            boro_hist = daily_df[daily_df["Borough"] == borough]
            default_prev = float(boro_hist["Request Count"].iloc[-1]) if not boro_hist.empty else 50.0
            default_7d = (
                float(boro_hist["Request Count"].tail(7).mean()) if not boro_hist.empty else 48.0
            )
            prev_day_count = st.number_input(
                "Previous Day Request Count",
                min_value=0.0,
                max_value=50000.0,
                value=round(default_prev, 1),
                step=1.0,
            )
            prev_7day_avg = st.number_input(
                "Previous 7-Day Average Request Count",
                min_value=0.0,
                max_value=50000.0,
                value=round(default_7d, 1),
                step=1.0,
            )
        submitted = st.form_submit_button("Predict Maintenance Demand", type="primary")

    if submitted:
        pred_val = predict_demand(borough, target_date, prev_day_count, prev_7day_avg)
        st.success(
            f"Predicted Daily Maintenance Demand for **{borough}** on **{target_date}**: "
            f"**{pred_val:,.1f} requests** (Model: {m1['best_model']})"
        )

    st.markdown("---")
    st.markdown(f"### Test-Set Regression Performance (Best Model: **{m1['best_model']}**)")

    best_m = m1["best_metrics"]
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Test MAE", f"{best_m['mae']:.2f}", "Mean Absolute Error (requests)")
    with k2:
        render_kpi_card("Test RMSE", f"{best_m['rmse']:.2f}", "Root Mean Squared Error")
    with k3:
        render_kpi_card("Test R² Score", f"{best_m['r2']:.4f}", "Variance explained (regression)")
    with k4:
        render_kpi_card("Train / Test Split", f"{m1['train_rows']} / {m1['test_rows']}", "Chronological split")

    # Actual vs Predicted Graph
    avp = pd.DataFrame(m1["actual_vs_predicted"])
    avp["Date"] = pd.to_datetime(avp["Date"]) if "Date" in avp else pd.to_datetime(avp["dates"])
    avp_agg = avp.groupby("dates", as_index=False)[["actual", "predicted"]].sum()

    c1, c2 = st.columns(2)
    with c1:
        fig_avp = go.Figure()
        fig_avp.add_trace(
            go.Scatter(
                x=avp_agg["dates"],
                y=avp_agg["actual"],
                mode="lines+markers",
                name="Actual Daily Requests",
                line=dict(color="#00D4FF", width=2.5),
            )
        )
        fig_avp.add_trace(
            go.Scatter(
                x=avp_agg["dates"],
                y=avp_agg["predicted"],
                mode="lines+markers",
                name="Predicted Daily Requests",
                line=dict(color="#14B8A6", width=2.5, dash="dash"),
            )
        )
        fig_avp.update_layout(title="Test Set: Actual vs Predicted Daily Demand", xaxis_title="Date", yaxis_title="Requests")
        st.plotly_chart(style_plotly_fig(fig_avp), use_container_width=True)

    with c2:
        comp_rows = []
        for model_name, vals in m1["models"].items():
            comp_rows.append({"Model": model_name, "Metric": "MAE", "Value": vals["mae"]})
            comp_rows.append({"Model": model_name, "Metric": "RMSE", "Value": vals["rmse"]})
        comp_df = pd.DataFrame(comp_rows)
        fig_comp = px.bar(
            comp_df,
            x="Metric",
            y="Value",
            color="Model",
            barmode="group",
            title="Regression Model Comparison (Lower Error is Better)",
            color_discrete_sequence=["#00D4FF", "#14B8A6"],
        )
        st.plotly_chart(style_plotly_fig(fig_comp), use_container_width=True)
