"""Page 7: Four-Member Team Contributions."""

import streamlit as st

from src.ui_components import (
    check_artifacts_ready,
    load_metrics_cached,
    render_header,
    render_missing_artifacts_warning,
)


def _render_member_card(
    badge: str,
    title: str,
    responsibility: str,
    features: str,
    algorithms: str,
    metrics_text: str,
    output: str,
    python_file: str,
) -> None:
    st.markdown(
        f"""
        <div class="info-card">
            <div class="member-badge">{badge}</div>
            <h3 style="margin-top: 0.2rem; color: #FFFFFF;">{title}</h3>
            <p><strong>Individual Responsibility:</strong> {responsibility}</p>
            <p><strong>Dataset Features Used:</strong> <code>{features}</code></p>
            <p><strong>Algorithms Implemented:</strong> {algorithms}</p>
            <p><strong>Evaluation Metrics:</strong> {metrics_text}</p>
            <p><strong>Output Generated:</strong> {output}</p>
            <p><strong>Relevant Python File:</strong> <code>{python_file}</code></p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render() -> None:
    render_header("Team Contributions (4-Member Architecture)")

    if not check_artifacts_ready():
        render_missing_artifacts_warning()
        return

    metrics = load_metrics_cached()
    m1 = metrics["member1_regression"]
    m2 = metrics["member2_classification"]
    m3 = metrics["member3_clustering"]

    m1_best = m1["best_metrics"]
    m2_best = m2["best_metrics"]

    c1, c2 = st.columns(2)
    with c1:
        _render_member_card(
            badge="MEMBER 1",
            title="Maintenance Demand Prediction",
            responsibility="Time-aware daily borough aggregation, lag feature engineering, regression pipeline training, and demand forecasting.",
            features="Borough, Day, Month, Day of Week, Previous Day Count, Previous 7-Day Avg",
            algorithms="Linear Regression & Random Forest Regressor (ColumnTransformer + chronological train/test split)",
            metrics_text=(
                f"Best: {m1['best_model']} | MAE={m1_best['mae']:.2f}, "
                f"RMSE={m1_best['rmse']:.2f}, R²={m1_best['r2']:.4f}"
            ),
            output="models/demand_model.pkl & daily demand forecasts",
            python_file="src/member1_prediction.py | pages/prediction.py",
        )

        _render_member_card(
            badge="MEMBER 3",
            title="Maintenance Pattern Clustering",
            responsibility="Area-level aggregation by Borough & Location Type, scaling, K-Means optimization, PCA visualization, and cluster profiling.",
            features="Total Request Count, Avg Repair Duration Hours, Open Request Count, Closed Request Pct, Complaint Category %",
            algorithms="K-Means Clustering + StandardScaler + SimpleImputer + 2D PCA",
            metrics_text=f"Optimal k={m3['optimal_k']} | Silhouette Score={m3['best_silhouette_score']:.4f}",
            output="models/clustering_model.pkl, preprocessing_objects/, reports/cluster_profiles.csv",
            python_file="src/member3_clustering.py | pages/clustering.py",
        )

    with c2:
        _render_member_card(
            badge="MEMBER 2",
            title="Complaint Classification",
            responsibility="Structured complaint categorization (Roads, Drainage, Streetlights, Waste, Other) without free-text NLP or target leakage.",
            features="Borough, Agency, Location Type, Day, Month, Day of Week, Hour",
            algorithms="Decision Tree Classifier & Random Forest Classifier (stratified split + class balancing)",
            metrics_text=(
                f"Best: {m2['best_model']} | Accuracy={m2_best['accuracy_pct']:.2f}%, "
                f"Precision={m2_best['precision']:.4f}, Recall={m2_best['recall']:.4f}, F1={m2_best['f1_score']:.4f}"
            ),
            output="models/classification_model.pkl & class probability predictions",
            python_file="src/member2_classification.py | pages/classification.py",
        )

        _render_member_card(
            badge="MEMBER 4",
            title="Dashboard Integration & Visualization",
            responsibility="End-to-end integration of all 3 ML models, unified Streamlit UI/UX, interactive Plotly analytics, CSV upload, and system testing.",
            features="All processed NYC 311 records, model artifacts, and real-time unseen user inputs",
            algorithms="Streamlit Multi-Page Orchestration, Plotly Interactive Visualizations, Unified Pipeline",
            metrics_text="Integrates Regression, Classification, and Clustering metrics live from reports/model_metrics.json",
            output="Unified CityCare Web Application (8 interactive pages)",
            python_file="app.py | src/ui_components.py | pages/overview.py | pages/model_performance.py",
        )
