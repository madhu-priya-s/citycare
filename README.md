# CityCare – Smart Urban Infrastructure & Maintenance Intelligence

> **"Predict. Classify. Cluster. Build Better Cities."**

CityCare is an end-to-end Machine Learning hackathon platform built on the official **NYC 311 Service Requests** dataset. It unifies three distinct ML pipelines—demand forecasting, structured complaint classification, and geographic maintenance clustering—into a single interactive Streamlit dashboard.

---

## Problem Statement & Objectives

Municipal infrastructure teams face thousands of daily maintenance requests across roads, drainage, street lighting, and sanitation. Reactive dispatching leads to backlogs and uneven resource allocation. CityCare addresses this by:

1. **Predicting** daily borough-level maintenance demand using time-aware regression.
2. **Classifying** incoming service requests into actionable categories (`Roads`, `Drainage`, `Streetlights`, `Waste`, `Other`) using structured metadata only (no free-text NLP).
3. **Clustering** urban areas (`Borough × Location Type`) to uncover high-, moderate-, and low-demand maintenance zones.
4. **Integrating** all predictions, analytics, and evaluations into one unified smart-city dashboard.

---

## Dataset Source & Attribution

- **Dataset:** NYC 311 Service Requests (Official NYC Open Data)
- **Portal:** https://www.nyc.gov/site/311/about/311-data.page
- **API Endpoint:** `https://data.cityofnewyork.us/resource/erm2-nwe9.csv`
- **Geographic Attribution:** All records, coordinates, and predictions reflect **New York City** municipal operations and are not Indian city measurements.

---

## Architecture

```
CityCare/
├── app.py                        # Main Streamlit entry point & sidebar navigation
├── train_all.py                  # Unified pipeline runner for all 3 ML components
├── download_sample_data.py       # Fetches a manageable multi-month NYC 311 sample
├── requirements.txt              # Python dependencies
├── src/
│   ├── config.py                 # Paths, canonical columns, constants
│   ├── data_preprocessing.py     # Inspection, cleaning, duration calc, feature engineering
│   ├── member1_prediction.py     # Member 1: Daily demand regression
│   ├── member2_classification.py # Member 2: Structured complaint classification
│   ├── member3_clustering.py     # Member 3: K-Means + PCA clustering
│   ├── evaluation.py             # Test-set metrics & JSON persistence
│   └── ui_components.py          # Dark-navy smart-city CSS, KPI cards, Plotly theme
├── pages/                        # 8 integrated dashboard views
├── notebooks/                    # Individual exploratory/training notebooks
├── models/                       # Saved .pkl models and preprocessing objects
└── reports/                      # model_metrics.json, cluster_profiles.csv, data_provenance.md
```

---

## Four-Member Team Contributions

| Member | Component | Algorithms | Output |
| :--- | :--- | :--- | :--- |
| **Member 1** | Maintenance Demand Prediction | Linear Regression, Random Forest Regressor | `models/demand_model.pkl` |
| **Member 2** | Complaint Classification | Decision Tree Classifier, Random Forest Classifier | `models/classification_model.pkl` |
| **Member 3** | Maintenance Pattern Clustering | K-Means Clustering, StandardScaler, PCA | `models/clustering_model.pkl`, `reports/cluster_profiles.csv` |
| **Member 4** | Integrated CityCare Dashboard | Streamlit, Plotly, Unified Workflow & Testing | `app.py`, `pages/*.py`, `src/ui_components.py` |

---

## Technologies & ML Algorithms

- **Language:** Python 3.10+
- **ML & Data:** Scikit-learn (`ColumnTransformer`, `Pipeline`, `LinearRegression`, `RandomForestRegressor`, `DecisionTreeClassifier`, `RandomForestClassifier`, `KMeans`, `PCA`, `StandardScaler`), Pandas, NumPy, Joblib
- **UI & Visualization:** Streamlit, Plotly

---

## Setup & Execution (Windows CMD / PowerShell)

```powershell
# 1. Install dependencies
python -m pip install -r requirements.txt

# 2. (Optional) Download a 90-day NYC 311 sample CSV to data/raw/
python download_sample_data.py

# 3. Run preprocessing, train all 3 ML models, and generate reports
python train_all.py

# 4. Launch the integrated Streamlit dashboard
streamlit run app.py
```

---

## Model Evaluation Results

Evaluated on the held-out test sets from a 90-day NYC 311 sample (16,741 raw / 16,432 cleaned records):

- **Member 1 – Maintenance Demand Prediction (Chronological 80/20 Split):**
  - **Linear Regression (Best):** MAE = `9.3459`, RMSE = `13.4949`, R² = `0.4730`
  - **Random Forest Regressor:** MAE = `9.6713`, RMSE = `13.7819`, R² = `0.4503`
- **Member 2 – Complaint Classification (Stratified 80/20 Split):**
  - **Random Forest Classifier (Best):** Accuracy = `77.79%`, Precision = `0.8286`, Recall = `0.7779`, F1-Score = `0.7775`
  - **Decision Tree Classifier:** Accuracy = `74.75%`, Precision = `0.7939`, Recall = `0.7475`, F1-Score = `0.7555`
- **Member 3 – Maintenance Pattern Clustering (94 Area Profiles):**
  - **K-Means (Optimal k = 8):** Silhouette Score = `0.5155` (unsupervised cluster separation)

---

## Dashboard Screenshots

- **Overview Dashboard:** KPI cards, daily trend, complaint donut chart, borough breakdown, and NYC map.
- **Maintenance Demand Prediction:** Interactive unseen-input form + Actual vs Predicted chart.
- **Complaint Classification:** Structured prediction form + confidence bars + confusion matrix.
- **Maintenance Clustering:** Elbow curve, Silhouette comparison, and 2D PCA cluster scatter.

---

## Limitations & Future Improvements

- **Reporting Bias:** Historical 311 data reflects resident reporting behavior alongside actual infrastructure faults.
- **Geographic Scope:** Trained strictly on NYC 311 data; predictions are not transferable to other cities without local retraining.
- **Decision Support:** Forecasts are statistical estimates for planning support, not guaranteed maintenance outcomes.
- **Future Work:** Incorporate weather/holiday calendars, real-time streaming ingestion, and spatial grid clustering.
