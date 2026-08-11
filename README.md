# Predictive Maintenance for Industrial Equipment
### Using Time Series Sensor Data — NASA CMAPSS Turbofan Engine Dataset

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.3%2B-orange)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0%2B-green)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

---

## Project Overview

This project develops a machine learning pipeline to predict **Remaining Useful Life (RUL)**
of jet engines using multivariate time-series sensor data from the
[NASA CMAPSS Turbofan Engine Dataset](https://www.nasa.gov/content/prognostics-center-of-excellence-data-set-repository).

Unplanned equipment failures in industrial settings lead to costly downtime and safety risks.
Predictive maintenance anticipates failures before they occur, enabling proactive scheduling
that reduces maintenance costs and extends equipment lifespan.

---

## Solution Approach

The pipeline follows a modular architecture:

```
Data Ingestion → Preprocessing → Feature Engineering → Model Training → Evaluation → Inference
```

1. **Data Ingestion** — Load and parse all 4 CMAPSS subsets; compute RUL labels
2. **Preprocessing** — Drop constant sensors, normalize features, handle noise
3. **Feature Engineering** — Rolling statistics, lag features, rate of change per sensor
4. **Model Training** — XGBoost, Random Forest, Gradient Boosting with hyperparameter tuning
5. **Evaluation** — RMSE, MAE, R² using time-series-aware cross-validation
6. **Inference** — Predict RUL on new/unseen sensor sequences

---

## Dataset

**NASA C-MAPSS (Commercial Modular Aero-Propulsion System Simulation)**

| Subset | Train Engines | Test Engines | Conditions | Fault Modes |
|--------|--------------|-------------|-----------|-------------|
| FD001  | 100          | 100         | 1         | 1           |
| FD002  | 260          | 259         | 6         | 1           |
| FD003  | 100          | 100         | 1         | 2           |
| FD004  | 248          | 249         | 6         | 2           |

Place all dataset files in the `CMAPSSData/` directory.

---

## Project Structure

```
Predictive-Maintenance/
├── CMAPSSData/               # Raw NASA CMAPSS dataset files
│   ├── train_FD001.txt ... train_FD004.txt
│   ├── test_FD001.txt  ... test_FD004.txt
│   └── RUL_FD001.txt   ... RUL_FD004.txt
├── data/
│   └── processed/            # Ingested & feature-engineered CSV files
├── notebooks/
│   ├── 01_EDA.ipynb          # Exploratory Data Analysis
│   └── 02_Model_Evaluation.ipynb
├── src/
│   ├── data_ingestion.py     # Load & parse raw dataset
│   ├── preprocessing.py      # Normalization, sensor selection
│   ├── feature_engineering.py# Rolling stats, lag features
│   ├── train.py              # Model training & hyperparameter tuning
│   ├── evaluate.py           # Metrics & evaluation
│   └── inference.py          # RUL prediction on new data
├── models/                   # Saved trained model files
├── reports/
│   ├── figures/              # Plots and visualizations
│   ├── eda_report.md
│   └── technical_report.md
├── config/
│   └── config.py             # Centralized configuration
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Setup & Installation

### Prerequisites
- Python 3.9 or higher
- pip

### 1. Clone the Repository
```bash
git clone https://github.com/<your-username>/Predictive-Maintenance.git
cd Predictive-Maintenance
```

### 2. Create a Virtual Environment (Recommended)
```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Download Dataset
Place the NASA CMAPSS dataset files in the `CMAPSSData/` folder:
- `train_FD001.txt` through `train_FD004.txt`
- `test_FD001.txt` through `test_FD004.txt`
- `RUL_FD001.txt` through `RUL_FD004.txt`

Download from: [Kaggle — NASA CMAPS](https://www.kaggle.com/datasets/behrad3d/nasa-cmaps)

---

## Usage

### Step 1 — Data Ingestion
```bash
python src/data_ingestion.py
```
Loads all subsets, computes RUL labels, and saves processed files to `data/processed/`.

### Step 2 — Preprocessing
```bash
python src/preprocessing.py
```

### Step 3 — Feature Engineering
```bash
python src/feature_engineering.py
```

### Step 4 — Model Training
```bash
python src/train.py
```

### Step 5 — Evaluation
```bash
python src/evaluate.py
```

### Step 6 — Inference
```bash
python src/inference.py
```

### Run Jupyter Notebooks
```bash
jupyter notebook notebooks/
```

---

## Evaluation Metrics

| Metric | Description |
|--------|-------------|
| **RMSE** | Root Mean Squared Error — primary metric |
| **MAE** | Mean Absolute Error — robust to outliers |
| **R²** | Coefficient of Determination |

---

## Dependencies

| Library | Version | Purpose |
|---------|---------|---------|
| pandas | ≥2.0 | Data manipulation |
| numpy | ≥1.24 | Numerical operations |
| scikit-learn | ≥1.3 | ML models & preprocessing |
| xgboost | ≥2.0 | Gradient boosting |
| matplotlib / seaborn | ≥3.7 / ≥0.12 | Visualization |
| shap | ≥0.42 | Model interpretability |
| joblib | ≥1.3 | Model persistence |

---

## Reference

A. Saxena, K. Goebel, D. Simon, and N. Eklund,
*"Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation"*,
Proceedings of the 1st International Conference on Prognostics and Health Management (PHM08),
Denver CO, Oct 2008.

---

## License
MIT License — see [LICENSE](LICENSE) for details.
