# AI/ML-Based Intelligent Anomaly Detection System for Automatic Weather Stations

An end-to-end machine learning project that analyzes historical weather observations, identifies unusual weather patterns, compares multiple anomaly detection models, and provides explainable insights through an interactive Streamlit dashboard.

## Project Overview

This project uses historical ERA5 weather reanalysis data for Delhi, Bhopal, and Mumbai from 2021 to 2025.

It implements three unsupervised anomaly detection approaches:

- Isolation Forest
- Local Outlier Factor (LOF)
- Deep Learning Autoencoder

The system combines weather data processing, feature engineering, anomaly detection, model evaluation, explainable AI, SQLite database integration, alert history, and PDF reporting.

## Key Features

- Historical weather data collection and validation
- Data cleaning and feature engineering
- Time-series lag and rolling statistical features
- Chronological training, validation, and testing
- Three ML anomaly detection models
- Synthetic anomaly generation for controlled evaluation
- Precision, Recall, F1-score, ROC-AUC and PR-AUC evaluation
- SHAP-based explainability
- Interactive Streamlit dashboard
- SQLite database integration
- Anomaly alert history
- Downloadable CSV reports
- Automated PDF report generation
- Automated database and ML tests

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Processing | Pandas, NumPy, SciPy |
| Machine Learning | Scikit-learn |
| Deep Learning | PyTorch |
| Explainable AI | SHAP |
| Visualization | Matplotlib, Seaborn, Plotly |
| Dashboard | Streamlit |
| Database | SQLite |
| Reporting | ReportLab |
| Testing | Pytest |
| Data Source | Open-Meteo Historical Archive (ERA5) |

## Dataset

- Cities: Delhi, Bhopal, Mumbai
- Period: January 2021 – December 2025
- Frequency: Hourly
- Total historical observations: 131,472

Weather parameters include:

- Temperature
- Relative humidity
- Precipitation
- Wind speed
- Wind direction
- Surface pressure

## Machine Learning Models

### Isolation Forest

Detects unusual observations using random partitioning.

### Local Outlier Factor

Identifies observations that have substantially different local density from their neighbours.

### Autoencoder

Learns to reconstruct normal weather patterns and identifies unusual observations using reconstruction error.

## Model Evaluation

Models are evaluated using controlled synthetic anomalies and metrics including:

- Precision
- Recall
- F1-score
- Accuracy
- ROC-AUC
- PR-AUC
- Confusion matrix
- Anomaly-type recall

The synthetic evaluation is a controlled experiment and does not establish real-world sensor-fault detection accuracy.

## Project Structure

```text
intelligent-weather-anomaly-detection/
├── alerts/
│   └── generate_alerts.py
├── dashboard/
│   ├── Home.py
│   ├── styles.css
│   ├── requirements.txt
│   └── pages/
├── data/
│   └── raw/                        # Tracked combined CSV & quality report
├── database/
│   ├── bootstrap.py
│   ├── db_manager.py
│   └── import_predictions.py
├── notebooks/
│   ├── 04_model_comparison.ipynb
│   └── 05_synthetic_anomaly_evaluation.ipynb
├── reports/
│   ├── evaluation/                 # Tracked evaluation & SHAP CSVs/plots
│   ├── model_outputs/              # Tracked dashboard_test_predictions.csv
│   ├── generated/                  # Tracked weather_anomaly_report.pdf
│   └── generate_pdf_report.py
├── src/
│   ├── data/
│   ├── features/
│   └── models/
├── tests/
│   ├── test_database.py
│   └── test_models.py
├── pytest.ini
├── requirements.txt
└── README.md
```

Note: Local directories such as `data/processed/`, `data/synthetic/`, `models/`, and `database/weather_anomaly.db` are excluded from Git (see `.gitignore`) and are created locally when running the ML pipeline or initializing the database. Evaluation and SHAP logic currently live in `notebooks/05_synthetic_anomaly_evaluation.ipynb` rather than standalone `src/` modules.

## Installation and Setup

**Supported Python version:** Python 3.13 (tested with Python 3.13.9). `requirements.txt` pins exact package versions verified in the Python 3.13 environment.

### 1. Clone the Repository

```bash
git clone https://github.com/Animeshjain11/intelligent-weather-anomaly-detection.git
cd intelligent-weather-anomaly-detection
```

### 2. Create a Virtual Environment

```bash
python3 -m venv venv
```

### 3. Activate the Environment

For macOS/Linux:

```bash
source venv/bin/activate
```

For Windows:

```bash
venv\Scripts\activate
```

### 4. Install Dependencies

For the full ML pipeline, tests, and dashboard:

```bash
pip install -r requirements.txt
```

For dashboard-only execution (using the tracked prediction dataset):

```bash
pip install -r dashboard/requirements.txt
```

Note: PyTorch installation may require platform-specific configuration.

## Running the Dashboard (Fresh Clone Quickstart)

A fresh clone includes the tracked raw dataset (`data/raw/all_cities_weather_2021_2025.csv`), combined dashboard predictions (`reports/model_outputs/dashboard_test_predictions.csv`), and evaluation/SHAP outputs (`reports/evaluation/`), so you can launch the dashboard directly without retraining models:

```bash
streamlit run dashboard/Home.py
```

The Streamlit application provides the following pages:

1. AI/ML Weather Intelligence Platform
2. Anomaly Detection
3. Explainable AI
4. Alert History
5. Reports

Opening the database-backed pages (`Alert History` or `Reports`) automatically initializes `database/weather_anomaly.db`, imports `reports/model_outputs/dashboard_test_predictions.csv`, and generates alert records.

## Reproducing the Full ML Pipeline

Because processed splits (`data/processed/`), trained model artifacts (`models/`), and per-model split CSVs are excluded from Git, run the scripts below in order from the project root to regenerate them locally:

1. **(Optional) Download fresh raw weather data** — skip this step to use the tracked `data/raw/all_cities_weather_2021_2025.csv`:
   ```bash
   python src/data/download_weather_data.py
   ```
2. **Validate raw weather data:**
   ```bash
   python src/data/validate_weather_data.py
   ```
3. **Run feature engineering:**
   ```bash
   python src/features/feature_engineering.py
   ```
4. **Split dataset chronologically (train/validation/test):**
   ```bash
   python src/data/split_dataset.py
   ```
5. **Train the three anomaly detection models:**
   ```bash
   python src/models/train_isolation_forest.py
   python src/models/train_lof.py
   python src/models/train_autoencoder.py
   ```
6. **Generate combined dashboard predictions:**
   ```bash
   python src/models/predict_anomalies.py --overwrite
   ```
   (`--overwrite` is required when replacing the existing tracked `reports/model_outputs/dashboard_test_predictions.csv`.)

### Optional Synthetic Evaluation and Notebooks

To generate the processed synthetic anomaly test dataset used for controlled evaluation:

```bash
python src/data/generate_synthetic_anomalies.py
python src/features/process_synthetic_anomalies.py
```

The comparison and synthetic evaluation workflows live in `notebooks/04_model_comparison.ipynb` and `notebooks/05_synthetic_anomaly_evaluation.ipynb`. Running those notebooks requires installing Jupyter (`jupyter` / `ipykernel`, not listed in `requirements.txt`) in addition to having the generated split CSVs, trained model artifacts, and `data/synthetic/synthetic_anomaly_test_processed.csv`. Note also that Autoencoder training selects `mps`, `cuda`, or `cpu` automatically, so exact floating-point reconstruction errors and thresholds can vary slightly across hardware backends.

### Database Import, Alerts, and PDF Report CLI

If you want to initialize the database and generate the PDF report from the command line instead of through the dashboard:

```bash
python database/import_predictions.py
python alerts/generate_alerts.py
python reports/generate_pdf_report.py
```

Prerequisites for `reports/generate_pdf_report.py`: `database/weather_anomaly.db` must already be populated (via `import_predictions.py` + `generate_alerts.py` or the dashboard), and `reports/evaluation/global_shap_importance.csv` and `reports/evaluation/global_shap_feature_importance.png` must exist.

## Running Automated Tests

The test suite is separated into isolated database tests and model integration tests that require local trained artifacts:

- **Lightweight database tests (safe on a fresh clone without trained models or processed data):**
  ```bash
  python -m pytest tests/ -m "not requires_artifacts" -v
  ```
- **Full test suite (requires `data/processed/splits/test.csv` and trained artifacts in `models/`):**
  ```bash
  python -m pytest tests/ -v
  ```

### Current Testing Results

| Test Category | Scope | Passed |
|---|---|---:|
| Database Tests (`tests/test_database.py`) | Isolated temporary SQLite DB | 9 |
| ML Model Tests (`tests/test_models.py`) | Requires trained models & `test.csv` (`requires_artifacts`) | 6 |
| Total | | 15 |

All 15 currently implemented automated tests passed successfully in the tested environment.

## Important Limitations

1. The historical dataset uses ERA5 reanalysis data, not direct measurements from physical Automatic Weather Station sensors.
2. Detected anomalies represent unusual weather observations or model outliers, not confirmed sensor faults.
3. Synthetic anomalies are used for controlled model evaluation and do not replace independently labelled real-world sensor faults.
4. The current dashboard uses historical data and stored model predictions; it is not yet a live AWS monitoring deployment.
5. Synthetic evaluation metrics should not be interpreted as real-world operational accuracy.

## Future Improvements

- Integrate real station-level AWS observations.
- Develop live or scheduled weather data ingestion.
- Add sensor-specific fault classification.
- Improve alert severity and event grouping.
- Deploy the application on a cloud platform.
- Add model drift and data quality monitoring.
- Improve anomaly detection using additional deep learning approaches.

## Project Objective

To develop an end-to-end, explainable anomaly detection platform demonstrating data engineering, machine learning, deep learning, model evaluation, database management, and interactive analytics.

---

**Academic Project | AI, Machine Learning and Data Analytics**
## Database Initialization

The dashboard automatically initializes its SQLite database, imports stored model predictions, and generates alert records when database-backed pages are opened.

The local database is created at:

`database/weather_anomaly.db`

The database file is excluded from Git because it can be recreated from the included prediction dataset.

## Dashboard Dependencies

For dashboard-only installation:

`pip install -r dashboard/requirements.txt`

## Free Online Deployment (Streamlit Community Cloud)

1. Push this project to a GitHub repository.
2. Visit https://share.streamlit.io/
3. Sign in using GitHub and authorize repository access.
4. Select Create app.
5. Select the project repository and main branch.
6. Set the application file path to `dashboard/Home.py`.
7. In Advanced settings, configure the Python version and dependency file path as needed. Use `dashboard/requirements.txt` for dashboard dependencies.
8. Click Deploy.

Note: The deployed application uses a local SQLite database. Cloud filesystem storage may not be permanent, so database records should be treated as demo data and can be regenerated from the included prediction CSV.
