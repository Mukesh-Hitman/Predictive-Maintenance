"""
build_notebook.py
------------------
Programmatically builds a Google Colab compatible Jupyter Notebook (Predictive_Maintenance_Pipeline.ipynb)
with git clone and %cd commands at the start, followed by step-by-step command-line execution cells.
"""

import json
import os

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
NOTEBOOK_PATH = os.path.join(ROOT_DIR, "Predictive_Maintenance_Pipeline.ipynb")


def make_md_cell(source_lines):
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in source_lines]
    }


def make_code_cell(source_lines):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in source_lines]
    }


cells = []

# ── Title & Intro ─────────────────────────────────────────────────────────────
cells.append(make_md_cell([
    "# 🚀 Predictive Maintenance for Industrial Equipment (Google Colab Notebook)",
    "### Using Time Series Sensor Data — NASA C-MAPSS Turbofan Engine Dataset",
    "",
    "[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/)",
    "",
    "This notebook is formatted specifically for **Google Colab**. It clones the project repository, sets the working directory, and executes all 6 pipeline phases step-by-step.",
    "",
    "---",
    "### 📌 Pipeline Overview",
    "1. **Phase 1 — Data Ingestion**: Load raw NASA files, compute RUL with piecewise cap (125 cycles).",
    "2. **Phase 2 — Preprocessing & EDA**: Remove 7 near-zero variance sensors, apply MinMaxScaler, generate EDA plots.",
    "3. **Phase 3 — Feature Engineering**: Extract 325 temporal features (rolling stats, EMA, lag, rate-of-change, cumulative mean).",
    "4. **Phase 4 — Model Training**: Train XGBoost, Random Forest, and Gradient Boosting with engine-aware TimeSeriesSplit CV.",
    "5. **Phase 5 — Model Evaluation**: Generate scatter plots, residual analysis, feature importances, and health stage errors.",
    "6. **Phase 6 — Batch & Streaming Inference**: Rank engine health, generate maintenance schedule CSV, run streaming live simulation.",
    "7. **Documentation**: Generate complete markdown technical report and professional PDF guide.",
]))

# ── Step 0: Google Colab Setup (Git Clone & CD) ────────────────────────────────
cells.append(make_md_cell([
    "## 📦 Step 0: Google Colab Setup (Clone Repository & Set Directory)",
    "Clone the project repository directly into Google Colab environment and change working directory.",
]))

cells.append(make_code_cell([
    "# 1. Clone the GitHub repository",
    "!git clone https://github.com/Mukesh-Hitman/Predictive-Maintenance.git"
]))

cells.append(make_code_cell([
    "# 2. Change working directory into the project folder",
    "%cd Predictive-Maintenance"
]))

cells.append(make_code_cell([
    "# 3. Install project dependencies",
    "!pip install -r requirements.txt"
]))

# ── Step 1: Phase 1 — Data Ingestion ──────────────────────────────────────────
cells.append(make_md_cell([
    "## 📥 Step 1: Phase 1 — Data Ingestion",
    "Parses all 4 raw NASA C-MAPSS subsets (`FD001` through `FD004`).",
    "- Calculates training **Remaining Useful Life (RUL)** with a piecewise cap at **125 cycles**.",
    "- Attaches ground-truth test labels provided by NASA.",
]))

cells.append(make_code_cell([
    "!python src/data_ingestion.py"
]))

cells.append(make_code_cell([
    "# Display sample ingested data",
    "import pandas as pd",
    "train_fd001 = pd.read_csv('data/processed/train_FD001.csv')",
    "print('Train FD001 Shape:', train_fd001.shape)",
    "train_fd001.head()"
]))

# ── Step 2: Phase 2 — Preprocessing & EDA ─────────────────────────────────────
cells.append(make_md_cell([
    "## 🧹 Step 2: Phase 2 — Preprocessing & EDA",
    "- Identifies and drops 7 near-zero variance sensors (`sensor_1, 5, 6, 10, 16, 18, 19`).",
    "- Fits `MinMaxScaler` on training data only (prevents test data leakage).",
    "- Generates 8 publication-quality EDA figures in `reports/figures/`.",
]))

cells.append(make_code_cell([
    "!python src/preprocessing.py"
]))

cells.append(make_code_cell([
    "# Display generated EDA figures summary",
    "import glob",
    "eda_plots = glob.glob('reports/figures/0*.png')",
    "print(f'Generated {len(eda_plots)} EDA plots:')",
    "for p in sorted(eda_plots):",
    "    print(' -', p)"
]))

# ── Step 3: Phase 3 — Feature Engineering ─────────────────────────────────────
cells.append(make_md_cell([
    "## ⚙️ Step 3: Phase 3 — Feature Engineering",
    "Generates **325 temporal features** per sample:",
    "- **Rolling Window Statistics**: Mean, Std, Min, Max (Windows: 5, 10, 20, 30 cycles)",
    "- **Exponential Moving Average (EMA)**: Spans 10 and 20 cycles",
    "- **Lag Features**: 1-cycle and 2-cycle lookback",
    "- **Rate of Change**: Cycle-over-cycle first difference",
    "- **Cumulative Mean**: Long-range trajectory drift",
]))

cells.append(make_code_cell([
    "!python src/feature_engineering.py"
]))

cells.append(make_code_cell([
    "# Display sample engineered features",
    "feat_df = pd.read_csv('data/processed/train_FD001_features.csv')",
    "print('Feature Matrix Shape:', feat_df.shape)",
    "print('Sample Feature Columns:', list(feat_df.columns[:15]))"
]))

# ── Step 4: Phase 4 — Model Training ──────────────────────────────────────────
cells.append(make_md_cell([
    "## 🚀 Step 4: Phase 4 — Model Training",
    "Trains 3 regression models with **engine-aware TimeSeriesSplit 5-fold cross-validation**:",
    "1. **XGBoost Regressor** (Gradient-boosted trees)",
    "2. **Random Forest Regressor** (Optimized parallel ensemble)",
    "3. **Gradient Boosting Regressor** (Scikit-learn baseline)",
]))

cells.append(make_code_cell([
    "# Train XGBoost model",
    "!python src/train.py"
]))

cells.append(make_code_cell([
    "# Train Random Forest & Gradient Boosting models",
    "!python src/train_rf_gb.py"
]))

cells.append(make_code_cell([
    "# Display Training Results Summary",
    "with open('reports/training_results.txt', 'r', encoding='utf-8') as f:",
    "    print(f.read())"
]))

# ── Step 5: Phase 5 — Model Evaluation ────────────────────────────────────────
cells.append(make_md_cell([
    "## 📊 Step 5: Phase 5 — Model Evaluation & Visualizations",
    "Evaluates models on hold-out test set and generates 5 evaluation plots:",
    "- `12_predictions_vs_actual.png`: Prediction vs true RUL scatter",
    "- `13_residual_analysis.png`: Residual distributions",
    "- `14_feature_importance_xgb.png`: Top 25 XGBoost feature importances",
    "- `15_health_stage_errors.png`: Error breakdown across health stages",
    "- `16_model_comparison.png`: Model performance comparison",
]))

cells.append(make_code_cell([
    "!python src/evaluate.py"
]))

cells.append(make_code_cell([
    "# Display Evaluation Visualizations in Colab Notebook",
    "from IPython.display import Image, display",
    "display(Image(filename='reports/figures/12_predictions_vs_actual.png'))",
    "display(Image(filename='reports/figures/16_model_comparison.png'))"
]))

# ── Step 6: Phase 6 — Batch & Streaming Inference ────────────────────────────
cells.append(make_md_cell([
    "## 🎯 Step 6: Phase 6 — Batch & Streaming Inference",
    "Translates raw RUL predictions into actionable maintenance decisions:",
    "- 🔴 **CRITICAL (0–25 cycles)**: Inspect immediately",
    "- 🟠 **DEGRADED (26–50 cycles)**: Schedule maintenance within 1 week",
    "- 🟡 **MODERATE (51–90 cycles)**: Monitor closely",
    "- 🟢 **HEALTHY (91+ cycles)**: Continue normal monitoring",
]))

cells.append(make_code_cell([
    "# Run Batch Inference — Rank 100 test engines by urgency",
    "!python src/inference.py --subset FD001 --model xgb"
]))

cells.append(make_code_cell([
    "# Display top 10 most critical engines requiring immediate action",
    "preds = pd.read_csv('reports/rul_predictions_FD001_xgb.csv')",
    "preds.head(10)"
]))

cells.append(make_md_cell([
    "### 📡 Live Streaming Simulation Demo",
    "Simulates real-time sensor stream for Engine 34 (most critical engine) cycle-by-cycle:",
]))

cells.append(make_code_cell([
    "!python src/inference.py --stream --engine_id 34 --delay 0"
]))

# ── Step 7: Technical Report & PDF Documentation ──────────────────────────────
cells.append(make_md_cell([
    "## 📄 Step 7: Technical Report & PDF Documentation Generation",
    "Generates technical reports and step-by-step PDF documentation.",
]))

cells.append(make_code_cell([
    "# Generate Markdown Technical Report",
    "!python src/generate_technical_report.py",
    "",
    "# Generate PDF Documentation Guide",
    "!python create_documentation.py"
]))

# ── Step 8: Complete One-Command Runner Alternative ───────────────────────────
cells.append(make_md_cell([
    "## 🔄 Alternative: End-to-End One-Command Pipeline Runner",
    "You can also run the entire pipeline from start to finish using the master runner script:",
]))

cells.append(make_code_cell([
    "# Run all 6 phases automatically end-to-end",
    "!python run_pipeline.py"
]))


notebook_json = {
    "cells": cells,
    "metadata": {
        "colab": {
            "name": "Predictive_Maintenance_Pipeline.ipynb",
            "provenance": []
        },
        "language_info": {
            "name": "python",
            "version": "3.10"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 2
}

with open(NOTEBOOK_PATH, "w", encoding="utf-8") as f:
    json.dump(notebook_json, f, indent=2)

print("Jupyter Notebook for Google Colab successfully created!")
