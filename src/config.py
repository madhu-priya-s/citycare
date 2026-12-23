"""Central configuration for CityCare project paths, columns, and constants."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

MODELS_DIR = BASE_DIR / "models"
PREPROCESSING_DIR = MODELS_DIR / "preprocessing_objects"

REPORTS_DIR = BASE_DIR / "reports"
ASSETS_DIR = BASE_DIR / "assets"
NOTEBOOKS_DIR = BASE_DIR / "notebooks"

RAW_CSV_PATH = RAW_DATA_DIR / "nyc_311_sample.csv"
PROCESSED_CSV_PATH = PROCESSED_DATA_DIR / "nyc_311_processed.csv"
DAILY_DEMAND_CSV_PATH = PROCESSED_DATA_DIR / "daily_demand.csv"

DEMAND_MODEL_PATH = MODELS_DIR / "demand_model.pkl"
CLASSIFICATION_MODEL_PATH = MODELS_DIR / "classification_model.pkl"
CLUSTERING_MODEL_PATH = MODELS_DIR / "clustering_model.pkl"

CLUSTERING_SCALER_PATH = PREPROCESSING_DIR / "clustering_scaler.pkl"
CLUSTERING_PCA_PATH = PREPROCESSING_DIR / "clustering_pca.pkl"
CLUSTERING_IMPUTER_PATH = PREPROCESSING_DIR / "clustering_imputer.pkl"
COMPLAINT_CATEGORIES_PATH = PREPROCESSING_DIR / "complaint_categories.json"

MODEL_METRICS_PATH = REPORTS_DIR / "model_metrics.json"
CLUSTER_PROFILES_PATH = REPORTS_DIR / "cluster_profiles.csv"
DATA_PROVENANCE_PATH = REPORTS_DIR / "data_provenance.md"

CANONICAL_COLUMNS = [
    "Created Date",
    "Closed Date",
    "Complaint Type",
    "Borough",
    "Agency",
    "Location Type",
    "Status",
    "Latitude",
    "Longitude",
]

COLUMN_ALIASES = {
    "created_date": "Created Date",
    "created date": "Created Date",
    "closed_date": "Closed Date",
    "closed date": "Closed Date",
    "complaint_type": "Complaint Type",
    "complaint type": "Complaint Type",
    "borough": "Borough",
    "agency": "Agency",
    "location_type": "Location Type",
    "location type": "Location Type",
    "status": "Status",
    "latitude": "Latitude",
    "longitude": "Longitude",
}

VALID_BOROUGHS = [
    "BROOKLYN",
    "QUEENS",
    "MANHATTAN",
    "BRONX",
    "STATEN ISLAND",
]

COMPLAINT_CATEGORIES = [
    "Roads",
    "Drainage",
    "Streetlights",
    "Waste",
    "Other",
]

RANDOM_STATE = 42


def ensure_directories() -> None:
    """Ensure all required project directories exist."""
    for directory in [
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        MODELS_DIR,
        PREPROCESSING_DIR,
        REPORTS_DIR,
        ASSETS_DIR,
        NOTEBOOKS_DIR,
    ]:
        directory.mkdir(parents=True, exist_ok=True)
