"""Data ingestion, inspection, cleaning, and feature engineering for NYC 311 data."""

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd

from src.config import (
    CANONICAL_COLUMNS,
    COLUMN_ALIASES,
    DAILY_DEMAND_CSV_PATH,
    PROCESSED_CSV_PATH,
    RAW_CSV_PATH,
    ensure_directories,
)


def standardize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Map raw column names (Socrata snake_case or Title Case) to canonical names."""
    rename_map = {}
    for col in df.columns:
        key = col.strip().lower()
        if key in COLUMN_ALIASES:
            rename_map[col] = COLUMN_ALIASES[key]
    return df.rename(columns=rename_map)


def inspect_dataset(df: pd.DataFrame) -> Dict[str, Any]:
    """Inspect columns, data types, missing values, and duplicates."""
    standardized = standardize_column_names(df)
    available_canonical = [c for c in CANONICAL_COLUMNS if c in standardized.columns]
    missing_canonical = [c for c in CANONICAL_COLUMNS if c not in standardized.columns]

    dtypes_info = {col: str(dtype) for col, dtype in standardized.dtypes.items()}
    missing_counts = {col: int(cnt) for col, cnt in standardized.isna().sum().items()}

    return {
        "row_count": int(len(standardized)),
        "column_count": int(len(standardized.columns)),
        "duplicate_count": int(standardized.duplicated().sum()),
        "available_canonical_columns": available_canonical,
        "missing_canonical_columns": missing_canonical,
        "dtypes": dtypes_info,
        "missing_counts": missing_counts,
    }


def map_complaint_category(complaint_type: Any) -> str:
    """Deterministically map structured NYC 311 Complaint Type into 5 urban categories."""
    if pd.isna(complaint_type):
        return "Other"

    text = str(complaint_type).strip().lower()

    streetlight_kw = (
        "street light",
        "streetlight",
        "traffic signal",
        "lamp",
        "lighting",
        "electric",
    )
    drainage_kw = (
        "sewer",
        "water",
        "plumbing",
        "leak",
        "flood",
        "catch basin",
        "hydrant",
        "drainage",
        "storm",
        "boiler",
    )
    road_kw = (
        "street condition",
        "highway",
        "curb",
        "sidewalk",
        "pothole",
        "road",
        "traffic",
        "pavement",
        "bridge",
        "driveway",
        "street sign",
        "blocked driveway",
        "illegal parking",
    )
    waste_kw = (
        "sanitation",
        "dirty",
        "litter",
        "garbage",
        "trash",
        "waste",
        "recycling",
        "rodent",
        "graffiti",
        "illegal dumping",
        "missed collection",
        "derelict",
        "collection",
        "unsanitary",
    )

    if any(kw in text for kw in streetlight_kw):
        return "Streetlights"
    if any(kw in text for kw in drainage_kw):
        return "Drainage"
    if any(kw in text for kw in road_kw):
        return "Roads"
    if any(kw in text for kw in waste_kw):
        return "Waste"
    return "Other"


def clean_and_engineer_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Clean NYC 311 dataset, drop identifiers, handle dates/durations, and engineer features."""
    raw_rows = len(df)
    df = standardize_column_names(df)

    # Keep only canonical structured columns (removes identifiers/free-text descriptions)
    keep_cols = [c for c in CANONICAL_COLUMNS if c in df.columns]
    df = df[keep_cols].copy()

    # Remove exact duplicate records
    before_dedup = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    duplicates_removed = before_dedup - len(df)

    # Convert Created Date and Closed Date to datetime
    if "Created Date" not in df.columns:
        raise ValueError("Required column 'Created Date' is missing from the dataset.")

    df["Created Date"] = pd.to_datetime(df["Created Date"], errors="coerce")
    df = df.dropna(subset=["Created Date"]).copy()

    if "Closed Date" in df.columns:
        df["Closed Date"] = pd.to_datetime(df["Closed Date"], errors="coerce")
        duration_hours = (df["Closed Date"] - df["Created Date"]).dt.total_seconds() / 3600.0
        invalid_negative_count = int((duration_hours < 0).sum())
        df["Repair Duration Hours"] = duration_hours.where(duration_hours >= 0, np.nan)
    else:
        invalid_negative_count = 0
        df["Closed Date"] = pd.NaT
        df["Repair Duration Hours"] = np.nan

    # Standardize categorical columns
    if "Borough" in df.columns:
        df["Borough"] = (
            df["Borough"]
            .fillna("UNKNOWN")
            .astype(str)
            .str.strip()
            .str.upper()
            .replace({"": "UNKNOWN", "UNSPECIFIED": "UNKNOWN", "NAN": "UNKNOWN"})
        )
    else:
        df["Borough"] = "UNKNOWN"

    for cat_col in ["Agency", "Location Type", "Status", "Complaint Type"]:
        if cat_col in df.columns:
            df[cat_col] = (
                df[cat_col]
                .fillna("Unknown")
                .astype(str)
                .str.strip()
                .replace({"": "Unknown", "nan": "Unknown", "None": "Unknown"})
            )
        else:
            df[cat_col] = "Unknown"

    # Numeric coordinates
    for coord in ["Latitude", "Longitude"]:
        if coord in df.columns:
            df[coord] = pd.to_numeric(df[coord], errors="coerce")
        else:
            df[coord] = np.nan

    # Temporal features
    df["Date"] = df["Created Date"].dt.floor("D")
    df["Day"] = df["Created Date"].dt.day.astype(int)
    df["Month"] = df["Created Date"].dt.month.astype(int)
    df["Day of Week"] = df["Created Date"].dt.dayofweek.astype(int)
    df["Hour"] = df["Created Date"].dt.hour.astype(int)

    # Complaint Category target for Member 2
    df["Complaint Category"] = df["Complaint Type"].apply(map_complaint_category)

    # Is Closed flag for clustering / overview
    df["Is Closed"] = (
        df["Status"].str.lower().isin(["closed", "resolved", "completed"])
        | df["Closed Date"].notna()
    ).astype(int)

    cleaning_summary = {
        "raw_rows": int(raw_rows),
        "cleaned_rows": int(len(df)),
        "duplicates_removed": int(duplicates_removed),
        "invalid_negative_durations_excluded": int(invalid_negative_count),
        "date_min": str(df["Created Date"].min()),
        "date_max": str(df["Created Date"].max()),
        "available_columns": keep_cols,
    }
    return df, cleaning_summary


def build_daily_demand_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate requests to daily borough level with lagged demand features (no leakage)."""
    valid_df = df[df["Borough"] != "UNKNOWN"].copy()
    if valid_df.empty:
        valid_df = df.copy()

    daily_counts = (
        valid_df.groupby(["Date", "Borough"], as_index=False)
        .size()
        .rename(columns={"size": "Request Count"})
    )

    # Reindex over continuous calendar dates per borough so lags reflect consecutive days
    all_dates = pd.date_range(daily_counts["Date"].min(), daily_counts["Date"].max(), freq="D")
    boroughs = sorted(daily_counts["Borough"].unique())
    full_index = pd.MultiIndex.from_product([all_dates, boroughs], names=["Date", "Borough"])

    daily_full = (
        daily_counts.set_index(["Date", "Borough"])
        .reindex(full_index, fill_value=0)
        .reset_index()
        .sort_values(["Borough", "Date"])
        .reset_index(drop=True)
    )

    # Strictly past-only lag features
    grouped = daily_full.groupby("Borough")["Request Count"]
    daily_full["Previous Day Count"] = grouped.shift(1)
    daily_full["Previous 7-Day Avg"] = grouped.transform(
        lambda s: s.shift(1).rolling(window=7, min_periods=1).mean()
    )

    daily_full["Day"] = daily_full["Date"].dt.day.astype(int)
    daily_full["Month"] = daily_full["Date"].dt.month.astype(int)
    daily_full["Day of Week"] = daily_full["Date"].dt.dayofweek.astype(int)

    # Drop first day per borough where Previous Day Count is NaN
    daily_full = daily_full.dropna(subset=["Previous Day Count", "Previous 7-Day Avg"]).reset_index(
        drop=True
    )
    return daily_full


def load_raw_data(csv_path: Optional[Path] = None) -> pd.DataFrame:
    """Load raw NYC 311 CSV from disk."""
    path = Path(csv_path) if csv_path else RAW_CSV_PATH
    if not path.exists():
        # Fallback: look for any CSV in data/raw/
        csv_files = sorted(RAW_CSV_PATH.parent.glob("*.csv"))
        if not csv_files:
            raise FileNotFoundError(
                f"No NYC 311 CSV dataset found at {path}. "
                "Run download_sample_data.py or upload a CSV in the dashboard."
            )
        path = csv_files[0]
    return pd.read_csv(path, low_memory=False)


def run_preprocessing_pipeline(
    csv_path: Optional[Path] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any], Dict[str, Any]]:
    """Run full preprocessing and save processed datasets."""
    ensure_directories()
    raw_df = load_raw_data(csv_path)
    inspection = inspect_dataset(raw_df)
    processed_df, cleaning_summary = clean_and_engineer_features(raw_df)
    daily_df = build_daily_demand_dataset(processed_df)

    processed_df.to_csv(PROCESSED_CSV_PATH, index=False)
    daily_df.to_csv(DAILY_DEMAND_CSV_PATH, index=False)

    return processed_df, daily_df, inspection, cleaning_summary
