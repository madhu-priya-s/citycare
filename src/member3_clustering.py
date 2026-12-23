"""Member 3: Maintenance Pattern Clustering using K-Means & PCA."""

from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.config import (
    CLUSTER_PROFILES_PATH,
    CLUSTERING_IMPUTER_PATH,
    CLUSTERING_MODEL_PATH,
    CLUSTERING_PCA_PATH,
    CLUSTERING_SCALER_PATH,
    COMPLAINT_CATEGORIES,
    RANDOM_STATE,
    ensure_directories,
)

CLUSTER_FEATURES_BASE = [
    "Total Request Count",
    "Avg Repair Duration Hours",
    "Open Request Count",
    "Closed Request Pct",
]


def build_area_profiles(df: pd.DataFrame, min_requests: int = 10) -> pd.DataFrame:
    """Aggregate maintenance metrics by Borough and Location Type."""
    work_df = df[df["Borough"] != "UNKNOWN"].copy()
    if work_df.empty:
        work_df = df.copy()

    grouped = work_df.groupby(["Borough", "Location Type"], as_index=False).agg(
        Total_Request_Count=("Complaint Category", "size"),
        Avg_Repair_Duration_Hours=("Repair Duration Hours", "mean"),
        Closed_Request_Count=("Is Closed", "sum"),
    )
    grouped = grouped.rename(
        columns={
            "Total_Request_Count": "Total Request Count",
            "Avg_Repair_Duration_Hours": "Avg Repair Duration Hours",
            "Closed_Request_Count": "Closed Request Count",
        }
    )

    # Filter out tiny noisy pairs if enough pairs remain
    filtered = grouped[grouped["Total Request Count"] >= min_requests].copy()
    if len(filtered) >= 8:
        grouped = filtered

    grouped["Open Request Count"] = (
        grouped["Total Request Count"] - grouped["Closed Request Count"]
    ).clip(lower=0)
    grouped["Closed Request Pct"] = np.where(
        grouped["Total Request Count"] > 0,
        (grouped["Closed Request Count"] / grouped["Total Request Count"]) * 100.0,
        0.0,
    )

    # Complaint category distribution (%) per Borough + Location Type
    cat_counts = (
        work_df.groupby(["Borough", "Location Type", "Complaint Category"])
        .size()
        .unstack(fill_value=0)
    )
    for cat in COMPLAINT_CATEGORIES:
        if cat not in cat_counts.columns:
            cat_counts[cat] = 0
    cat_pct = cat_counts[COMPLAINT_CATEGORIES].div(cat_counts[COMPLAINT_CATEGORIES].sum(axis=1), axis=0) * 100.0
    cat_pct = cat_pct.rename(columns={c: f"Pct {c}" for c in COMPLAINT_CATEGORIES}).reset_index()

    profiles = grouped.merge(cat_pct, on=["Borough", "Location Type"], how="left")
    profiles["Area Label"] = profiles["Borough"] + " | " + profiles["Location Type"]
    return profiles.reset_index(drop=True)


def assign_meaningful_cluster_labels(profiles: pd.DataFrame) -> Dict[int, str]:
    """Derive interpretable cluster names strictly from observed cluster centroids."""
    summary = profiles.groupby("Cluster").agg(
        mean_requests=("Total Request Count", "mean"),
        mean_duration=("Avg Repair Duration Hours", "mean"),
        mean_open=("Open Request Count", "mean"),
    )
    # Rank clusters by mean Total Request Count descending
    ranked = summary.sort_values(
        by=["mean_requests", "mean_open"], ascending=[False, False]
    ).index.tolist()

    n_clusters = len(ranked)
    labels: Dict[int, str] = {}
    if n_clusters == 2:
        tier_names = ["High Maintenance Demand", "Low Maintenance Demand"]
    elif n_clusters == 3:
        tier_names = [
            "High Maintenance Demand",
            "Moderate Maintenance Demand",
            "Low Maintenance Demand",
        ]
    else:
        tier_names = []
        for idx in range(n_clusters):
            if idx == 0:
                tier_names.append("High Maintenance Demand")
            elif idx == n_clusters - 1:
                tier_names.append("Low Maintenance Demand")
            else:
                tier_names.append(f"Moderate Maintenance Demand (Tier {idx})")

    for cluster_id, label in zip(ranked, tier_names):
        labels[int(cluster_id)] = label
    return labels


def train_clustering_model(df: pd.DataFrame) -> Dict[str, Any]:
    """Run K-Means clustering on area profiles, compute Elbow & Silhouette, save artifacts."""
    ensure_directories()
    profiles = build_area_profiles(df)
    feature_cols: List[str] = CLUSTER_FEATURES_BASE + [f"Pct {c}" for c in COMPLAINT_CATEGORIES]

    X_raw = profiles[feature_cols].copy()

    imputer = SimpleImputer(strategy="median")
    X_imputed = imputer.fit_transform(X_raw)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_imputed)

    n_samples = len(profiles)
    max_k = min(8, n_samples - 1)
    if max_k < 2:
        raise ValueError(
            f"Not enough aggregated area profiles ({n_samples}) for clustering; need at least 3."
        )

    k_candidates = list(range(2, max_k + 1))
    elbow_inertias: Dict[int, float] = {}
    silhouette_scores: Dict[int, float] = {}

    for k in k_candidates:
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        labels = km.fit_predict(X_scaled)
        elbow_inertias[k] = round(float(km.inertia_), 4)
        silhouette_scores[k] = round(float(silhouette_score(X_scaled, labels)), 4)

    optimal_k = max(k_candidates, key=lambda k: silhouette_scores[k])
    best_kmeans = KMeans(n_clusters=optimal_k, random_state=RANDOM_STATE, n_init=10)
    cluster_ids = best_kmeans.fit_predict(X_scaled)
    best_silhouette = silhouette_scores[optimal_k]

    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    pca_coords = pca.fit_transform(X_scaled)

    profiles["Cluster"] = cluster_ids
    label_map = assign_meaningful_cluster_labels(profiles)
    profiles["Cluster Label"] = profiles["Cluster"].map(label_map)
    profiles["PCA1"] = np.round(pca_coords[:, 0], 4)
    profiles["PCA2"] = np.round(pca_coords[:, 1], 4)

    # Save model and preprocessing artifacts
    joblib.dump(best_kmeans, CLUSTERING_MODEL_PATH)
    joblib.dump(imputer, CLUSTERING_IMPUTER_PATH)
    joblib.dump(scaler, CLUSTERING_SCALER_PATH)
    joblib.dump(pca, CLUSTERING_PCA_PATH)
    profiles.to_csv(CLUSTER_PROFILES_PATH, index=False)

    cluster_counts = {
        str(k): int(v) for k, v in profiles["Cluster Label"].value_counts().items()
    }

    return {
        "member": "Member 3 - Maintenance Pattern Clustering",
        "num_area_profiles": int(n_samples),
        "features": feature_cols,
        "k_candidates": k_candidates,
        "elbow_inertias": {str(k): v for k, v in elbow_inertias.items()},
        "silhouette_scores": {str(k): v for k, v in silhouette_scores.items()},
        "optimal_k": int(optimal_k),
        "best_silhouette_score": float(best_silhouette),
        "pca_explained_variance_ratio": [
            round(float(r), 4) for r in pca.explained_variance_ratio_
        ],
        "cluster_label_map": {str(k): v for k, v in label_map.items()},
        "cluster_distribution": cluster_counts,
        "model_path": str(CLUSTERING_MODEL_PATH),
        "profiles_path": str(CLUSTER_PROFILES_PATH),
    }


def load_clustering_artifacts() -> Dict[str, Any]:
    """Load saved Member 3 clustering model, preprocessors, and profiles."""
    for path in [
        CLUSTERING_MODEL_PATH,
        CLUSTERING_IMPUTER_PATH,
        CLUSTERING_SCALER_PATH,
        CLUSTERING_PCA_PATH,
        CLUSTER_PROFILES_PATH,
    ]:
        if not path.exists():
            raise FileNotFoundError(
                f"Clustering artifact missing at {path}. Run 'python train_all.py' first."
            )
    return {
        "kmeans": joblib.load(CLUSTERING_MODEL_PATH),
        "imputer": joblib.load(CLUSTERING_IMPUTER_PATH),
        "scaler": joblib.load(CLUSTERING_SCALER_PATH),
        "pca": joblib.load(CLUSTERING_PCA_PATH),
        "profiles": pd.read_csv(CLUSTER_PROFILES_PATH),
    }
