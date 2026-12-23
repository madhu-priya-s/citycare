"""Unified CityCare ML training pipeline for all three ML components."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

from download_sample_data import download_nyc_311_sample
from src.config import DATA_PROVENANCE_PATH, RAW_CSV_PATH, RAW_DATA_DIR, ensure_directories
from src.data_preprocessing import run_preprocessing_pipeline
from src.evaluation import save_all_metrics
from src.member1_prediction import train_demand_models
from src.member2_classification import train_classification_models
from src.member3_clustering import train_clustering_model


def write_data_provenance(inspection: dict, cleaning_summary: dict) -> None:
    """Write data provenance and attribution report."""
    content = f"""# CityCare Data Provenance & Attribution

- **Source Dataset:** NYC 311 Service Requests (Official NYC Open Data)
- **Official Portal:** https://www.nyc.gov/site/311/about/311-data.page
- **API Endpoint:** https://data.cityofnewyork.us/resource/erm2-nwe9.csv
- **Geographic Scope:** New York City (5 Boroughs: Manhattan, Brooklyn, Queens, Bronx, Staten Island)
- **Last Processed (UTC):** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}

## Dataset Summary
- **Raw Records Loaded:** {cleaning_summary['raw_rows']:,}
- **Cleaned Records Retained:** {cleaning_summary['cleaned_rows']:,}
- **Duplicate Records Removed:** {cleaning_summary['duplicates_removed']:,}
- **Invalid Negative Repair Durations Excluded:** {cleaning_summary['invalid_negative_durations_excluded']:,}
- **Observed Date Range:** {cleaning_summary['date_min']} to {cleaning_summary['date_max']}
- **Available Canonical Columns:** {', '.join(cleaning_summary['available_columns'])}

## Privacy, Ethics & Limitations
- Only structured operational fields are used; free-text complaint descriptions and personal/address identifiers are excluded.
- **Geographic Attribution:** All coordinates, boroughs, agencies, and predictions reflect **New York City** municipal operations and must **not** be presented or interpreted as Indian city measurements.
- **Reporting Bias:** Historical 311 volumes reflect resident reporting behavior as well as actual infrastructure faults.
- **Decision Support:** Model outputs are statistical decision-support estimates, not guaranteed maintenance schedules or outcomes.
"""
    DATA_PROVENANCE_PATH.write_text(content, encoding="utf-8")


def run_all_training(csv_path: Path | None = None, auto_download: bool = True) -> dict:
    """Execute preprocessing and all 3 ML pipelines sequentially."""
    ensure_directories()

    if csv_path is None:
        existing_csvs = sorted(RAW_DATA_DIR.glob("*.csv"))
        if existing_csvs:
            csv_path = existing_csvs[0]
        elif auto_download:
            print("No CSV found in data/raw/. Downloading NYC 311 sample...")
            csv_path = download_nyc_311_sample(output_path=RAW_CSV_PATH)
        else:
            raise FileNotFoundError(
                f"No CSV file found in {RAW_DATA_DIR}. Place a NYC 311 CSV there or run download_sample_data.py."
            )

    print(f"[1/4] Running preprocessing on {csv_path}...")
    processed_df, daily_df, inspection, cleaning_summary = run_preprocessing_pipeline(csv_path)
    print(
        f"      Cleaned {cleaning_summary['cleaned_rows']:,} rows "
        f"({len(daily_df):,} daily borough rows)."
    )

    print("[2/4] Training Member 1 – Maintenance Demand Prediction (Regression)...")
    m1_results = train_demand_models(daily_df)
    print(
        f"      Best model: {m1_results['best_model']} | "
        f"MAE={m1_results['best_metrics']['mae']}, "
        f"RMSE={m1_results['best_metrics']['rmse']}, "
        f"R2={m1_results['best_metrics']['r2']}"
    )

    print("[3/4] Training Member 2 – Complaint Classification (Supervised)...")
    m2_results = train_classification_models(processed_df)
    print(
        f"      Best model: {m2_results['best_model']} | "
        f"Accuracy={m2_results['best_metrics']['accuracy_pct']}%, "
        f"F1={m2_results['best_metrics']['f1_score']}"
    )

    print("[4/4] Training Member 3 – Maintenance Pattern Clustering (K-Means)...")
    m3_results = train_clustering_model(processed_df)
    print(
        f"      Optimal k={m3_results['optimal_k']} | "
        f"Silhouette Score={m3_results['best_silhouette_score']}"
    )

    all_metrics = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "dataset_inspection": inspection,
        "cleaning_summary": cleaning_summary,
        "member1_regression": m1_results,
        "member2_classification": m2_results,
        "member3_clustering": m3_results,
    }
    save_all_metrics(all_metrics)
    write_data_provenance(inspection, cleaning_summary)
    print("All models trained and evaluation reports saved successfully.")
    return all_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train all CityCare ML models.")
    parser.add_argument("--csv", type=Path, default=None, help="Optional path to NYC 311 CSV.")
    parser.add_argument(
        "--no-download",
        action="store_true",
        help="Do not auto-download NYC 311 sample if data/raw is empty.",
    )
    args = parser.parse_args()
    run_all_training(csv_path=args.csv, auto_download=not args.no_download)


if __name__ == "__main__":
    main()
