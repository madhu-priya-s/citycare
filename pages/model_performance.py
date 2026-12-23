"""Page 6: Model Performance Comparison."""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.ui_components import (
    check_artifacts_ready,
    load_metrics_cached,
    render_header,
    render_missing_artifacts_warning,
    style_plotly_fig,
)


def render() -> None:
    render_header("Model Performance & Evaluation")

    if not check_artifacts_ready():
        render_missing_artifacts_warning()
        return

    metrics = load_metrics_cached()
    m1 = metrics["member1_regression"]
    m2 = metrics["member2_classification"]
    m3 = metrics["member3_clustering"]

    st.markdown("### Unified Model Comparison Table (Genuine Test-Set & Clustering Metrics)")

    summary_rows = []
    for name, vals in m1["models"].items():
        summary_rows.append(
            {
                "Component": "Member 1: Demand Prediction (Regression)",
                "Model": name,
                "Selected Best": "Yes" if name == m1["best_model"] else "No",
                "Primary Metrics": f"MAE={vals['mae']:.2f}, RMSE={vals['rmse']:.2f}, R²={vals['r2']:.4f}",
            }
        )
    for name, vals in m2["models"].items():
        summary_rows.append(
            {
                "Component": "Member 2: Complaint Classification",
                "Model": name,
                "Selected Best": "Yes" if name == m2["best_model"] else "No",
                "Primary Metrics": (
                    f"Accuracy={vals['accuracy_pct']:.2f}%, Precision={vals['precision']:.4f}, "
                    f"Recall={vals['recall']:.4f}, F1={vals['f1_score']:.4f}"
                ),
            }
        )
    summary_rows.append(
        {
            "Component": "Member 3: Maintenance Clustering",
            "Model": f"K-Means (k={m3['optimal_k']})",
            "Selected Best": "Yes",
            "Primary Metrics": f"Silhouette Score={m3['best_silhouette_score']:.4f} (unsupervised separation)",
        }
    )
    st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

    st.markdown("---")
    c1, c2 = st.columns(2)

    with c1:
        st.markdown("#### Member 1: Actual vs Predicted (Test Set)")
        avp = pd.DataFrame(m1["actual_vs_predicted"])
        avp_agg = avp.groupby("dates", as_index=False)[["actual", "predicted"]].sum()
        fig_avp = go.Figure()
        fig_avp.add_trace(
            go.Scatter(x=avp_agg["dates"], y=avp_agg["actual"], name="Actual", line=dict(color="#00D4FF"))
        )
        fig_avp.add_trace(
            go.Scatter(
                x=avp_agg["dates"],
                y=avp_agg["predicted"],
                name="Predicted",
                line=dict(color="#14B8A6", dash="dash"),
            )
        )
        fig_avp.update_layout(title=f"Best Regressor: {m1['best_model']}")
        st.plotly_chart(style_plotly_fig(fig_avp), use_container_width=True)

    with c2:
        st.markdown("#### Member 2: Confusion Matrix (Test Set)")
        best_clf = m2["best_metrics"]
        fig_cm = px.imshow(
            best_clf["confusion_matrix"],
            x=best_clf["labels"],
            y=best_clf["labels"],
            text_auto=True,
            color_continuous_scale="Teal",
            title=f"Best Classifier: {m2['best_model']}",
            labels=dict(x="Predicted", y="Actual", color="Count"),
        )
        st.plotly_chart(style_plotly_fig(fig_cm), use_container_width=True)

    st.markdown("#### Member 3: K-Means Elbow Curve")
    elbow_df = pd.DataFrame(
        [{"k": int(k), "Inertia": v} for k, v in m3["elbow_inertias"].items()]
    )
    fig_elbow = px.line(
        elbow_df,
        x="k",
        y="Inertia",
        markers=True,
        title=f"Elbow Curve (Optimal k={m3['optimal_k']}, Silhouette={m3['best_silhouette_score']:.4f})",
        color_discrete_sequence=["#00D4FF"],
    )
    st.plotly_chart(style_plotly_fig(fig_elbow, height=340), use_container_width=True)
