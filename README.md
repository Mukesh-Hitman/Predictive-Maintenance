# 🛠️ Predictive Maintenance for Industrial Equipment
### NASA C-MAPSS Turbofan Engine Dataset — End-to-End ML Pipeline

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Mukesh-Hitman/Predictive-Maintenance/blob/main/Predictive_Maintenance_Pipeline.ipynb)
![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.3%2B-orange)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0%2B-green)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

---

## 📌 Project Overview

This project develops a complete machine learning pipeline to predict the **Remaining Useful Life (RUL)** of jet engines using multivariate time-series sensor data from the [NASA C-MAPSS Turbofan Engine Dataset](https://www.nasa.gov/content/prognostics-center-of-excellence-data-set-repository).

Unplanned equipment failures in industrial settings lead to costly downtime and safety risks. This pipeline anticipates failures **before they occur**, enabling proactive maintenance scheduling that reduces costs and extends equipment lifespan.

---

## 🏆 Model Results (FD001 Test Set)

| Model | Test RMSE | Test MAE | R² | Training Time |
|---|---|---|---|---|
| 🥇 **Gradient Boosting (Hist)** | **15.30** | **11.34** | **0.864** | ~2.5 min |
| 🥈 XGBoost (hist) | 15.56 | 11.21 | 0.860 | ~4 min |
| 🥉 Random Forest | 15.91 | 11.52 | 0.853 | ~10 sec |

> All models trained on FD001 (100 engines, 20,631 rows, 325 engineered features).  
> Evaluated with engine-aware 5-fold TimeSeriesSplit cross-validation (no data leakage).

---

## 🔁 Pipeline Architecture

```
Raw Sensor Data (NASA C-MAPSS)
        │
        ▼
┌─────────────────────┐
│  Phase 1: Ingestion │  → Compute RUL labels, validate, save processed CSVs
└─────────────────────┘
        │
        ▼
┌──────────────────────────┐
│  Phase 2: Preprocessing  │  → Drop constant sensors, MinMaxScale per subset
└──────────────────────────┘
        │
        ▼
┌──────────────────────────────┐
│  Phase 3: Feature Engineering│  → 325 temporal features (rolling, lag, EMA)
└──────────────────────────────┘
        │
        ▼
┌──────────────────────────┐
│  Phase 4: Model Training │  → XGBoost · Random Forest · HistGradientBoosting
└──────────────────────────┘
        │
        ▼
┌──────────────────────┐
│  Phase 5: Evaluation │  → RMSE, MAE, R², 5 publication-quality plots
└──────────────────────┘
        │
        ▼
┌────────────────────────────────────────┐
│  Phase 6: Inference                    │
│  ├── Batch: rank all engines by urgency│
│  └── Streaming: live per-cycle RUL     │
└────────────────────────────────────────┘
```

---

## 📂 Project Structure

```
Predictive-Maintenance/
├── CMAPSSData/                        # Raw NASA C-MAPSS dataset files
│   ├── train_FD001.txt ... train_FD004.txt
│   ├── test_FD001.txt  ... test_FD004.txt
│   └── RUL_FD001.txt   ... RUL_FD004.txt
│
├── data/
│   └── processed/                     # Ingested & feature-engineered CSVs
│
├── src/
│   ├── data_ingestion.py              # Phase 1 — Parse raw files, compute RUL
│   ├── preprocessing.py               # Phase 2 — Sensor selection, MinMaxScale
│   ├── feature_engineering.py         # Phase 3 — 325 temporal features
│   ├── train.py                       # Phase 4 — Train all 3 models (single file)
│   ├── evaluate.py                    # Phase 5 — Metrics, plots, reports
│   ├── inference.py                   # Phase 6 — Batch & streaming inference
│   └── generate_technical_report.py   # Optional — Markdown technical report
│
├── config/
│   └── config.py                      # Centralized project configuration
│
├── models/                            # Saved .pkl model files
│   ├── xgb_FD001.pkl
│   ├── rf_FD001.pkl
│   ├── gb_FD001.pkl
│   └── scaler_FD001.pkl
│
├── reports/
│   ├── figures/                       # 16 evaluation & EDA plots
│   ├── evaluation_report.md
│   ├── training_results.txt
│   └── technical_report.md
│
├── Predictive_Maintenance_Pipeline.ipynb  # Google Colab-ready notebook
├── run_pipeline.py                        # One-command full pipeline runner
├── requirements.txt
├── .gitignore
└── README.md
```

---

## ⚙️ Feature Engineering

325 temporal features are computed per sensor reading:

| Feature Family | Windows / Spans | Count |
|---|---|---|
| Rolling Mean | 5, 10, 20, 30 cycles | 56 |
| Rolling Std | 5, 10, 20, 30 cycles | 56 |
| Rolling Min / Max | 5, 10, 20, 30 cycles | 112 |
| Exponential Moving Average | 10, 20 spans | 28 |
| Lag Features | 1, 2 cycles | 28 |
| Rate of Change (diff) | 1 cycle | 14 |
| Cumulative Mean | — | 14 |
| **Total** | | **325** |

---

## 🚀 Setup & Installation

### Prerequisites
- Python 3.9 or higher

### 1. Clone the Repository
```bash
git clone https://github.com/Mukesh-Hitman/Predictive-Maintenance.git
cd Predictive-Maintenance
```

### 2. Create a Virtual Environment (Recommended)
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Download Dataset
Place the NASA C-MAPSS dataset files in the `CMAPSSData/` folder:
- `train_FD001.txt` through `train_FD004.txt`
- `test_FD001.txt` through `test_FD004.txt`
- `RUL_FD001.txt` through `RUL_FD004.txt`

Download from: [Kaggle — NASA CMAPS](https://www.kaggle.com/datasets/behrad3d/nasa-cmaps)

---

## ▶️ Usage

### Option A — Run Full Pipeline (Recommended)
```bash
python run_pipeline.py
```
Runs all 6 phases in sequence automatically.

```bash
# Resume from a specific phase
python run_pipeline.py --from 4

# Run only one specific phase
python run_pipeline.py --phase 5
```

### Option B — Run Each Phase Individually

**Phase 1 — Data Ingestion**
```bash
python src/data_ingestion.py
```

**Phase 2 — Preprocessing**
```bash
python src/preprocessing.py
```

**Phase 3 — Feature Engineering**
```bash
python src/feature_engineering.py
```

**Phase 4 — Model Training**
```bash
# Train all 3 models
python src/train.py

# Train a specific model only
TRAIN_MODELS=xgb python src/train.py    # XGBoost only
TRAIN_MODELS=rf  python src/train.py    # Random Forest only
TRAIN_MODELS=gb  python src/train.py    # Gradient Boosting only
```

**Phase 5 — Evaluation**
```bash
python src/evaluate.py
```

**Phase 6 — Inference**
```bash
# Batch: rank all test engines by maintenance urgency
python src/inference.py --subset FD001 --model xgb

# Streaming: simulate live cycle-by-cycle RUL for one engine
python src/inference.py --stream --engine_id 34 --delay 0
```

---

## 🔴 Health Stage Classification

Predicted RUL values are mapped to actionable maintenance decisions:

| Predicted RUL | Stage | Action |
|---|---|---|
| 0 – 25 cycles | 🔴 **CRITICAL** | Inspect immediately — failure imminent |
| 26 – 50 cycles | 🟠 **DEGRADED** | Schedule maintenance within 1 week |
| 51 – 90 cycles | 🟡 **MODERATE** | Monitor closely — plan maintenance |
| 91+ cycles | 🟢 **HEALTHY** | Continue normal monitoring |

---

## 📓 Google Colab Notebook

Run the entire pipeline in your browser without any local setup:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Mukesh-Hitman/Predictive-Maintenance/blob/main/Predictive_Maintenance_Pipeline.ipynb)

The notebook covers all 6 phases with:
- Inline data previews and DataFrames
- Live matplotlib plots
- Real-time metrics tables
- Streaming inference demo

---

## 📊 Evaluation Metrics

| Metric | Description |
|---|---|
| **RMSE** | Root Mean Squared Error — primary metric (cycles) |
| **MAE** | Mean Absolute Error — robust to outliers |
| **R²** | Coefficient of Determination (1.0 = perfect) |

Cross-validation uses **engine-aware TimeSeriesSplit** — engines are never split mid-sequence, preventing any data leakage between training and validation folds.

---

## 📦 Dependencies

| Library | Purpose |
|---|---|
| `pandas` | Data manipulation |
| `numpy` | Numerical operations |
| `scikit-learn` | ML models (RF, HistGradientBoosting), preprocessing, CV |
| `xgboost` | XGBoost regressor (`tree_method=hist`) |
| `matplotlib` / `seaborn` | Visualization |
| `joblib` | Model persistence |
| `reportlab` / `Pillow` | PDF report generation |

---

## 📖 Reference

A. Saxena, K. Goebel, D. Simon, and N. Eklund,
*"Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation"*,
Proceedings of the 1st International Conference on Prognostics and Health Management (PHM08),
Denver CO, Oct 2008.

---

## 📄 License
MIT License — see [LICENSE](LICENSE) for details.
