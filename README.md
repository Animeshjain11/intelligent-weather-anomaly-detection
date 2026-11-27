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
├── dashboard/
│   ├── app.py
│   └── pages/
├── data/
│   ├── raw/
│   ├── processed/
│   ├── synthetic/
│   └── labels/
├── database/
├── models/
├── notebooks/
├── reports/
│   ├── evaluation/
│   ├── model_outputs/
│   └── generated/
├── src/
│   ├── data/
│   ├── features/
│   ├── models/
│   ├── evaluation/
│   └── explainability/
├── tests/
├── requirements.txt
└── README.md
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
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
venvScriptsactivate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

Note: PyTorch installation may require platform-specific configuration.

## Running the Application

Run the following command from the project root directory:

```bash
streamlit run dashboard/app.py
```

The Streamlit application provides the following pages:

1. Weather Monitoring
2. Anomaly Detection
3. Explainable AI
4. Alert History
5. Reports

## Running Automated Tests

Execute the following command:

```bash
python -m pytest tests/ -v
```

### Current Testing Results

| Test Category | Passed |
|---|---:|
| Database Tests | 8 |
| ML Model Tests | 6 |
| Total | 14 |

All 14 currently implemented automated tests passed successfully.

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
6. Set the application file path to `dashboard/app.py`.
7. In Advanced settings, configure the Python version and dependency file path as needed. Use `dashboard/requirements.txt` for dashboard dependencies.
8. Click Deploy.

Note: The deployed application uses a local SQLite database. Cloud filesystem storage may not be permanent, so database records should be treated as demo data and can be regenerated from the included prediction CSV.
