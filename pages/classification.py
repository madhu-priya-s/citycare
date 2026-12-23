"""Page 3: Member 2 – Complaint Classification."""

import pandas as pd
import plotly.express as px
import streamlit as st

from src.member2_classification import predict_complaint_category
from src.ui_components import (
    PLOTLY_COLORS,
    check_artifacts_ready,
    load_metrics_cached,
    load_processed_data,
    render_header,
    render_kpi_card,
    render_missing_artifacts_warning,
    style_plotly_fig,
)


def render() -> None:
    render_header("Member 2: Complaint Classification")

    if not check_artifacts_ready():
        render_missing_artifacts_warning()
        return

    metrics = load_metrics_cached()
    m2 = metrics["member2_classification"]
    df = load_processed_data()

    boroughs = sorted(df["Borough"].dropna().unique().tolist())
    agencies = sorted(df["Agency"].dropna().unique().tolist())
    loc_types = sorted(df["Location Type"].dropna().unique().tolist())

    st.markdown("### Interactive Complaint Classifier (Structured Inputs Only)")
    st.caption(
        "Note: Free-text descriptions and `Complaint Type` are never used as inputs—only structured operational metadata."
    )

    with st.form("classification_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            borough = st.selectbox("Borough", options=boroughs)
            agency = st.selectbox("Agency", options=agencies)
        with c2:
            location_type = st.selectbox("Location Type", options=loc_types)
            day_of_week = st.selectbox(
                "Day of Week (0=Mon .. 6=Sun)",
                options=list(range(7)),
                format_func=lambda d: ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"][d],
            )
        with c3:
            month = st.slider("Month", min_value=1, max_value=12, value=6)
            day = st.slider("Day of Month", min_value=1, max_value=31, value=15)
            hour = st.slider("Hour of Day", min_value=0, max_value=23, value=12)

        submitted = st.form_submit_button("Classify Service Request", type="primary")

    if submitted:
        res = predict_complaint_category(borough, agency, location_type, day, month, day_of_week, hour)
        conf_txt = f"{res['confidence_pct']:.1f}%" if res["confidence_pct"] is not None else "N/A"
        st.success(
            f"Predicted Complaint Category: **{res['predicted_category']}** "
            f"(Confidence: **{conf_txt}** | Model: {m2['best_model']})"
        )
        if res["probabilities"]:
            prob_df = pd.DataFrame(
                [{"Category": k, "Probability (%)": v} for k, v in res["probabilities"].items()]
            )
            fig_prob = px.bar(
                prob_df,
                x="Probability (%)",
                y="Category",
                orientation="h",
                title="Class Confidence Distribution",
                color="Category",
                color_discrete_sequence=PLOTLY_COLORS,
            )
            fig_prob.update_layout(showlegend=False)
            st.plotly_chart(style_plotly_fig(fig_prob, height=280), use_container_width=True)

    if m2.get("unavailable_categories"):
        st.info(
            f"Categories not present in this dataset sample: {', '.join(m2['unavailable_categories'])}"
        )

    st.markdown("---")
    st.markdown(f"### Test-Set Classification Performance (Best Model: **{m2['best_model']}**)")

    best_m = m2["best_metrics"]
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Test Accuracy", f"{best_m['accuracy_pct']:.2f}%", "Held-out test set")
    with k2:
        render_kpi_card("Weighted Precision", f"{best_m['precision']:.4f}", "Test set")
    with k3:
        render_kpi_card("Weighted Recall", f"{best_m['recall']:.4f}", "Test set")
    with k4:
        render_kpi_card("Weighted F1-Score", f"{best_m['f1_score']:.4f}", "Selection metric")

    g1, g2 = st.columns(2)
    with g1:
        labels = best_m["labels"]
        cm = best_m["confusion_matrix"]
        fig_cm = px.imshow(
            cm,
            x=labels,
            y=labels,
            text_auto=True,
            color_continuous_scale="Teal",
            title="Confusion Matrix Heatmap (Test Set)",
            labels=dict(x="Predicted", y="Actual", color="Count"),
        )
        st.plotly_chart(style_plotly_fig(fig_cm), use_container_width=True)

    with g2:
        dist_df = pd.DataFrame(
            [{"Category": k, "Count": v} for k, v in m2["class_distribution"].items()]
        )
        fig_dist = px.bar(
            dist_df,
            x="Category",
            y="Count",
            color="Category",
            title="Dataset Class Distribution",
            color_discrete_sequence=PLOTLY_COLORS,
        )
        fig_dist.update_layout(showlegend=False)
        st.plotly_chart(style_plotly_fig(fig_dist), use_container_width=True)

    st.markdown("#### Detailed Classification Report (Test Set)")
    report_dict = best_m["classification_report"]
    report_rows = []
    for key, vals in report_dict.items():
        if isinstance(vals, dict):
            report_rows.append(
                {
                    "Class / Avg": key,
                    "Precision": round(vals.get("precision", 0.0), 4),
                    "Recall": round(vals.get("recall", 0.0), 4),
                    "F1-Score": round(vals.get("f1-score", 0.0), 4),
                    "Support": int(vals.get("support", 0)),
                }
            )
    st.dataframe(pd.DataFrame(report_rows), use_container_width=True, hide_index=True)
