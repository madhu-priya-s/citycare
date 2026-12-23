"""Member 2: Complaint Classification using Supervised ML Models."""

import json
from pathlib import Path
from typing import Any, Dict, List

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.config import (
    CLASSIFICATION_MODEL_PATH,
    COMPLAINT_CATEGORIES,
    COMPLAINT_CATEGORIES_PATH,
    RANDOM_STATE,
    ensure_directories,
)
from src.evaluation import evaluate_classification

CLF_CAT_FEATURES = ["Borough", "Agency", "Location Type"]
CLF_NUM_FEATURES = ["Day", "Month", "Day of Week", "Hour"]
CLF_FEATURES = CLF_CAT_FEATURES + CLF_NUM_FEATURES
CLF_TARGET = "Complaint Category"


def build_classification_preprocessor() -> ColumnTransformer:
    """Create ColumnTransformer for structured complaint classification features."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, CLF_NUM_FEATURES),
            ("cat", categorical_transformer, CLF_CAT_FEATURES),
        ]
    )


def train_classification_models(df: pd.DataFrame) -> Dict[str, Any]:
    """Train Decision Tree & Random Forest Classifiers on structured features only."""
    ensure_directories()

    work_df = df.dropna(subset=[CLF_TARGET]).copy()
    if work_df.empty:
        raise ValueError("No labelled records available for Complaint Classification.")

    X = work_df[CLF_FEATURES]
    y = work_df[CLF_TARGET].astype(str)

    present_categories: List[str] = [c for c in COMPLAINT_CATEGORIES if c in set(y.unique())]
    unavailable_categories: List[str] = [
        c for c in COMPLAINT_CATEGORIES if c not in present_categories
    ]
    class_distribution = {str(k): int(v) for k, v in y.value_counts().items()}

    # Use stratified split when every class has at least 2 samples
    min_class_count = int(y.value_counts().min())
    stratify_target = y if min_class_count >= 2 else None

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=stratify_target,
    )

    candidates = {
        "Decision Tree Classifier": DecisionTreeClassifier(
            max_depth=16,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "Random Forest Classifier": RandomForestClassifier(
            n_estimators=150,
            max_depth=18,
            min_samples_leaf=3,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }

    results: Dict[str, Dict[str, Any]] = {}
    trained_pipelines: Dict[str, Pipeline] = {}

    for name, estimator in candidates.items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_classification_preprocessor()),
                ("classifier", estimator),
            ]
        )
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        metrics = evaluate_classification(y_test.values, y_pred, labels=present_categories)

        results[name] = metrics
        trained_pipelines[name] = pipeline

    # Select best model by highest test weighted F1-score (tie-breaker: accuracy)
    best_model_name = max(
        results.keys(),
        key=lambda m: (results[m]["f1_score"], results[m]["accuracy"]),
    )
    best_pipeline = trained_pipelines[best_model_name]
    joblib.dump(best_pipeline, CLASSIFICATION_MODEL_PATH)

    # Save category metadata for UI reference
    with open(COMPLAINT_CATEGORIES_PATH, "w", encoding="utf-8") as f:
        json.dump(
            {
                "present_categories": present_categories,
                "unavailable_categories": unavailable_categories,
                "class_distribution": class_distribution,
            },
            f,
            indent=2,
        )

    return {
        "member": "Member 2 - Complaint Classification",
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "stratified_split": stratify_target is not None,
        "features": CLF_FEATURES,
        "present_categories": present_categories,
        "unavailable_categories": unavailable_categories,
        "class_distribution": class_distribution,
        "models": results,
        "best_model": best_model_name,
        "best_metrics": results[best_model_name],
        "model_path": str(CLASSIFICATION_MODEL_PATH),
    }


def load_classification_model(path: Path = CLASSIFICATION_MODEL_PATH) -> Pipeline:
    """Load saved Member 2 classification pipeline."""
    if not path.exists():
        raise FileNotFoundError(
            f"Classification model not found at {path}. Run 'python train_all.py' first."
        )
    return joblib.load(path)


def predict_complaint_category(
    borough: str,
    agency: str,
    location_type: str,
    day: int,
    month: int,
    day_of_week: int,
    hour: int,
    model_path: Path = CLASSIFICATION_MODEL_PATH,
) -> Dict[str, Any]:
    """Predict complaint category and class probabilities for unseen structured input."""
    model = load_classification_model(model_path)
    input_df = pd.DataFrame(
        [
            {
                "Borough": str(borough).strip().upper(),
                "Agency": str(agency).strip(),
                "Location Type": str(location_type).strip(),
                "Day": int(day),
                "Month": int(month),
                "Day of Week": int(day_of_week),
                "Hour": int(hour),
            }
        ]
    )
    pred_label = str(model.predict(input_df)[0])
    probabilities: Dict[str, float] = {}
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(input_df)[0]
        classes = [str(c) for c in model.classes_]
        probabilities = {
            cls: round(float(prob) * 100.0, 2)
            for cls, prob in sorted(zip(classes, probs), key=lambda x: -x[1])
        }

    return {
        "predicted_category": pred_label,
        "confidence_pct": probabilities.get(pred_label, None),
        "probabilities": probabilities,
    }
