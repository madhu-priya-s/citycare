"""Download a manageable, multi-month sample from the official NYC 311 Open Data API."""

import argparse
from datetime import datetime, timedelta, timezone
from io import StringIO
from pathlib import Path
import sys

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.config import RAW_CSV_PATH, ensure_directories

NYC_311_ENDPOINT = "https://data.cityofnewyork.us/resource/erm2-nwe9.csv"
SELECT_COLUMNS = (
    "created_date,closed_date,complaint_type,agency,"
    "location_type,borough,status,latitude,longitude"
)


def download_nyc_311_sample(
    output_path: Path = RAW_CSV_PATH,
    days_back: int = 90,
    window_days: int = 10,
    rows_per_window: int = 5000,
) -> Path:
    """Download a time-spread sample of NYC 311 requests without downloading the full dataset."""
    ensure_directories()
    end_dt = datetime.now(timezone.utc).replace(tzinfo=None, hour=0, minute=0, second=0, microsecond=0)
    start_dt = end_dt - timedelta(days=days_back)

    frames = []
    current_start = start_dt
    print(f"Downloading NYC 311 sample spanning {days_back} days from {NYC_311_ENDPOINT}...")

    while current_start < end_dt:
        current_end = min(current_start + timedelta(days=window_days), end_dt)
        where_clause = (
            f"created_date >= '{current_start.strftime('%Y-%m-%dT00:00:00')}' "
            f"AND created_date < '{current_end.strftime('%Y-%m-%dT00:00:00')}' "
            f"AND date_extract_mm(created_date) = 0"
        )
        params = {
            "$select": SELECT_COLUMNS,
            "$where": where_clause,
            "$limit": rows_per_window,
            "$order": "created_date ASC",
        }
        response = requests.get(NYC_311_ENDPOINT, params=params, timeout=45)
        response.raise_for_status()
        chunk = pd.read_csv(StringIO(response.text))
        if not chunk.empty:
            frames.append(chunk)
            print(
                f"  Fetched {len(chunk):,} rows for "
                f"{current_start.strftime('%Y-%m-%d')} to {current_end.strftime('%Y-%m-%d')}"
            )
        current_start = current_end

    if not frames:
        raise RuntimeError("No records returned from NYC 311 API.")

    df = pd.concat(frames, ignore_index=True)
    # Rename Socrata lowercase columns to official Title Case CSV headers
    rename_map = {
        "created_date": "Created Date",
        "closed_date": "Closed Date",
        "complaint_type": "Complaint Type",
        "agency": "Agency",
        "location_type": "Location Type",
        "borough": "Borough",
        "status": "Status",
        "latitude": "Latitude",
        "longitude": "Longitude",
    }
    df = df.rename(columns=rename_map)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Saved {len(df):,} NYC 311 records to {output_path}")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Download NYC 311 sample CSV.")
    parser.add_argument("--days-back", type=int, default=90, help="Number of past days to sample.")
    parser.add_argument("--rows-per-window", type=int, default=2500, help="Rows per 10-day window.")
    parser.add_argument("--output", type=Path, default=RAW_CSV_PATH, help="Output CSV path.")
    args = parser.parse_args()

    download_nyc_311_sample(
        output_path=args.output,
        days_back=args.days_back,
        rows_per_window=args.rows_per_window,
    )


if __name__ == "__main__":
    main()
