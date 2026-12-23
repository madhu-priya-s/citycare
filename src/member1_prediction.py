"""Member 1: Maintenance Demand Prediction using Regression Models."""

from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, Tuple, Union

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import DEMAND_MODEL_PATH, RANDOM_STATE, ensure_directories
from src.evaluation import evaluate_regression

DEMAND_CAT_FEATURES = ["Borough"]
DEMAND_NUM_FEATURES = [
    "Day",
    "Month",
    "Day of Week",
    "Previous Day Count",
    "Previous 7-Day Avg",
]
DEMAND_FEATURES = DEMAND_CAT_FEATURES + DEMAND_NUM_FEATURES
DEMAND_TARGET = "Request Count"


def build_demand_preprocessor() -> ColumnTransformer:
    """Create ColumnTransformer for demand regression features."""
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
            ("num", numeric_transformer, DEMAND_NUM_FEATURES),
            ("cat", categorical_transformer, DEMAND_CAT_FEATURES),
        ]
    )


def time_based_split(
    daily_df: pd.DataFrame, train_ratio: float = 0.8
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split daily demand data chronologically to prevent future-data leakage."""
    df = daily_df.copy()
    df["Date"] = pd.to_datetime(df["Date"])
    unique_dates = np.sort(df["Date"].unique())

    if len(unique_dates) < 5:
        raise ValueError(
            f"Need at least 5 distinct dates for time-based split; found {len(unique_dates)}."
        )

    split_idx = max(1, min(len(unique_dates) - 1, int(len(unique_dates) * train_ratio)))
    cutoff_date = unique_dates[split_idx]

    train_df = df[df["Date"] < cutoff_date].copy()
    test_df = df[df["Date"] >= cutoff_date].copy()
    return train_df, test_df


def train_demand_models(daily_df: pd.DataFrame) -> Dict[str, Any]:
    """Train Linear Regression & Random Forest Regressor, compare on test set, save best."""
    ensure_directories()
    train_df, test_df = time_based_split(daily_df, train_ratio=0.8)

    X_train = train_df[DEMAND_FEATURES]
    y_train = train_df[DEMAND_TARGET].values
    X_test = test_df[DEMAND_FEATURES]
    y_test = test_df[DEMAND_TARGET].values

    candidates = {
        "Linear Regression": LinearRegression(),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=150,
            max_depth=12,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }

    results: Dict[str, Dict[str, Any]] = {}
    trained_pipelines: Dict[str, Pipeline] = {}
    predictions_map: Dict[str, np.ndarray] = {}

    for name, estimator in candidates.items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_demand_preprocessor()),
                ("regressor", estimator),
            ]
        )
        pipeline.fit(X_train, y_train)
        y_pred = np.clip(pipeline.predict(X_test), 0, None)
        metrics = evaluate_regression(y_test, y_pred)

        results[name] = metrics
        trained_pipelines[name] = pipeline
        predictions_map[name] = y_pred

    # Select best model by lowest test RMSE (tie-breaker: highest R2)
    best_model_name = min(
        results.keys(),
        key=lambda m: (results[m]["rmse"], -results[m]["r2"]),
    )
    best_pipeline = trained_pipelines[best_model_name]
    joblib.dump(best_pipeline, DEMAND_MODEL_PATH)

    best_preds = predictions_map[best_model_name]
    actual_vs_pred = {
        "dates": test_df["Date"].dt.strftime("%Y-%m-%d").tolist(),
        "boroughs": test_df["Borough"].tolist(),
        "actual": [float(v) for v in y_test],
        "predicted": [round(float(v), 2) for v in best_preds],
    }

    return {
        "member": "Member 1 - Maintenance Demand Prediction",
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "train_date_range": [
            str(train_df["Date"].min().date()),
            str(train_df["Date"].max().date()),
        ],
        "test_date_range": [
            str(test_df["Date"].min().date()),
            str(test_df["Date"].max().date()),
        ],
        "features": DEMAND_FEATURES,
        "models": results,
        "best_model": best_model_name,
        "best_metrics": results[best_model_name],
        "actual_vs_predicted": actual_vs_pred,
        "model_path": str(DEMAND_MODEL_PATH),
    }


def load_demand_model(path: Path = DEMAND_MODEL_PATH) -> Pipeline:
    """Load saved Member 1 regression pipeline."""
    if not path.exists():
        raise FileNotFoundError(
            f"Demand model not found at {path}. Run 'python train_all.py' first."
        )
    return joblib.load(path)


def predict_demand(
    borough: str,
    target_date: Union[date, datetime, str],
    prev_day_count: float,
    prev_7day_avg: float,
    model_path: Path = DEMAND_MODEL_PATH,
) -> float:
    """Predict maintenance request volume for an unseen borough, date, and demand history."""
    model = load_demand_model(model_path)
    dt = pd.to_datetime(target_date)
    input_df = pd.DataFrame(
        [
            {
                "Borough": str(borough).strip().upper(),
                "Day": int(dt.day),
                "Month": int(dt.month),
                "Day of Week": int(dt.dayofweek),
                "Previous Day Count": float(prev_day_count),
                "Previous 7-Day Avg": float(prev_7day_avg),
            }
        ]
    )
    pred = float(model.predict(input_df)[0])
    return max(0.0, round(pred, 2))
