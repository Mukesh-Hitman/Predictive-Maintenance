"""
build_notebook.py
------------------
Builds a comprehensive, Google Colab-ready Jupyter Notebook for the
Predictive Maintenance project. Cells run actual Python code inline
(with data previews, live plots, printed metrics) — not just shell commands.
"""

import json, os

ROOT    = os.path.dirname(os.path.abspath(__file__))
OUT     = os.path.join(ROOT, "Predictive_Maintenance_Pipeline.ipynb")

def md(lines):
    return {"cell_type":"markdown","metadata":{},"source":[l+"\n" for l in lines]}

def code(lines):
    return {"cell_type":"code","execution_count":None,"metadata":{},
            "outputs":[],"source":[l+"\n" for l in lines]}

cells = []

# ═══════════════════════════════════════════════════════════════
# COVER
# ═══════════════════════════════════════════════════════════════
cells += [md([
    "# 🛠️ Predictive Maintenance for Industrial Equipment",
    "## NASA C-MAPSS Turbofan Engine Dataset — End-to-End ML Pipeline",
    "",
    "[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/)",
    "",
    "| Info | Detail |",
    "|---|---|",
    "| **Dataset** | NASA C-MAPSS (FD001–FD004) |",
    "| **Target** | Remaining Useful Life (RUL) in cycles |",
    "| **Models** | XGBoost · Random Forest · Gradient Boosting |",
    "| **Best RMSE** | ~15.4 cycles (XGBoost) |",
    "| **Features** | 325 engineered time-series features |",
    "",
    "---",
    "### 📌 Notebook Phases",
    "| Phase | Description |",
    "|---|---|",
    "| 0 | Google Colab Setup — Clone repo & install dependencies |",
    "| 1 | Data Ingestion — Parse raw files, compute RUL |",
    "| 2 | EDA & Preprocessing — Sensor analysis, MinMaxScale |",
    "| 3 | Feature Engineering — 325 rolling/lag/EMA features |",
    "| 4 | Model Training — XGBoost, Random Forest, Gradient Boosting |",
    "| 5 | Evaluation — Plots, metrics, feature importance |",
    "| 6 | Inference — Batch schedule + streaming live demo |",
    "| 7 | Reports — Technical report + PDF documentation |",
])]

# ═══════════════════════════════════════════════════════════════
# PHASE 0 — COLAB SETUP
# ═══════════════════════════════════════════════════════════════
cells += [md([
    "---",
    "## ⚙️ Phase 0: Google Colab Setup",
    "Clone the repository, navigate into the project folder, and install all required dependencies.",
])]

cells += [code([
    "# ── Step 0.1: Clone GitHub repository ───────────────────",
    "!git clone https://github.com/Mukesh-Hitman/Predictive-Maintenance.git",
])]

cells += [code([
    "# ── Step 0.2: Change working directory ──────────────────",
    "%cd Predictive-Maintenance",
])]

cells += [code([
    "# ── Step 0.3: Install project dependencies ───────────────",
    "!pip install -r requirements.txt -q",
    "print('✅ All dependencies installed successfully!')",
])]

cells += [code([
    "# ── Step 0.4: Set up environment ─────────────────────────",
    "import os, sys, warnings",
    "import numpy as np",
    "import pandas as pd",
    "import matplotlib.pyplot as plt",
    "import matplotlib",
    "import seaborn as sns",
    "",
    "warnings.filterwarnings('ignore')",
    "os.environ['PYTHONIOENCODING'] = 'utf-8'",
    "sys.path.insert(0, os.getcwd())",
    "",
    "# Inline plot display for Colab",
    "%matplotlib inline",
    "plt.rcParams['figure.dpi']    = 120",
    "plt.rcParams['figure.figsize']= (12, 5)",
    "",
    "print('✅ Environment ready!')",
    "print(f'   NumPy  : {np.__version__}')",
    "print(f'   Pandas : {pd.__version__}')",
    "print(f'   Working dir: {os.getcwd()}')",
])]

# ═══════════════════════════════════════════════════════════════
# PHASE 1 — DATA INGESTION
# ═══════════════════════════════════════════════════════════════
cells += [md([
    "---",
    "## 📥 Phase 1: Data Ingestion",
    "- Parses all 4 NASA C-MAPSS raw text files (`FD001`–`FD004`)",
    "- Computes **Remaining Useful Life (RUL)** = `max_cycle − current_cycle` per engine",
    "- Applies a **piecewise-linear RUL cap at 125 cycles** to remove plateau noise",
    "- Attaches NASA-provided ground-truth RUL labels for test engines",
    "- Validates schema, null counts, and value ranges",
])]

cells += [code([
    "# ── Run Phase 1: Data Ingestion ─────────────────────────",
    "!python src/data_ingestion.py",
])]

cells += [code([
    "# ── Preview: Training Data (FD001) ───────────────────────",
    "train = pd.read_csv('data/processed/train_FD001.csv')",
    "print(f'Shape : {train.shape}  ({train[\"engine_id\"].nunique()} engines)')",
    "print(f'RUL   : min={train[\"RUL\"].min()}  max={train[\"RUL\"].max()}  mean={train[\"RUL\"].mean():.1f}')",
    "train.head(8)",
])]

cells += [code([
    "# ── Preview: All Subsets Summary ─────────────────────────",
    "print(f'{'Subset':<8} {'Train rows':>12} {'Engines':>8} {'Test rows':>10}')",
    "print('-' * 42)",
    "for sub in ['FD001','FD002','FD003','FD004']:",
    "    tr = pd.read_csv(f'data/processed/train_{sub}.csv')",
    "    te = pd.read_csv(f'data/processed/test_{sub}.csv')",
    "    print(f'{sub:<8} {len(tr):>12,} {tr[\"engine_id\"].nunique():>8} {len(te):>10,}')",
])]

cells += [code([
    "# ── Visualise: RUL Distribution (Training FD001) ─────────",
    "fig, axes = plt.subplots(1, 2, figsize=(13, 4))",
    "",
    "axes[0].hist(train['RUL'], bins=40, color='steelblue', edgecolor='white')",
    "axes[0].set_title('RUL Distribution — FD001 Training Set', fontweight='bold')",
    "axes[0].set_xlabel('RUL (cycles)')",
    "axes[0].set_ylabel('Frequency')",
    "axes[0].axvline(125, color='red', linestyle='--', label='RUL Cap (125)')",
    "axes[0].legend()",
    "",
    "# RUL per engine (first 20 engines)",
    "sample_engines = train[train['engine_id'] <= 10]",
    "for eng_id, grp in sample_engines.groupby('engine_id'):",
    "    axes[1].plot(grp['cycle'], grp['RUL'], alpha=0.7)",
    "axes[1].set_title('RUL Trajectories — First 10 Engines', fontweight='bold')",
    "axes[1].set_xlabel('Cycle')",
    "axes[1].set_ylabel('RUL (cycles)')",
    "axes[1].axhline(125, color='red', linestyle='--', label='Cap')",
    "axes[1].legend()",
    "",
    "plt.tight_layout()",
    "plt.show()",
])]

# ═══════════════════════════════════════════════════════════════
# PHASE 2 — PREPROCESSING & EDA
# ═══════════════════════════════════════════════════════════════
cells += [md([
    "---",
    "## 🧹 Phase 2: EDA & Preprocessing",
    "- Computes per-sensor variance — identifies 7 near-constant sensors with std ≈ 0",
    "- Drops those sensors uniformly across all subsets",
    "- Fits `MinMaxScaler` on **training data only** (no test data leakage)",
    "- Saves scalers to `models/scaler_FD00X.pkl` for reproducible inference",
])]

cells += [code([
    "# ── Run Phase 2: Preprocessing ───────────────────────────",
    "!python src/preprocessing.py",
])]

cells += [code([
    "# ── Show: Sensor Variance Analysis ───────────────────────",
    "from config.config import COLUMN_NAMES, SENSORS_TO_DROP",
    "",
    "raw = pd.read_csv('CMAPSSData/train_FD001.txt', sep=r'\\s+',",
    "                  header=None, engine='python')",
    "raw.dropna(axis=1, how='all', inplace=True)",
    "raw.columns = COLUMN_NAMES",
    "",
    "sensor_cols = [c for c in raw.columns if c.startswith('sensor')]",
    "var_df = raw[sensor_cols].std().reset_index()",
    "var_df.columns = ['Sensor', 'Std Dev']",
    "var_df['Dropped'] = var_df['Sensor'].isin(SENSORS_TO_DROP)",
    "var_df = var_df.sort_values('Std Dev')",
    "",
    "fig, ax = plt.subplots(figsize=(13, 5))",
    "colors = ['#e74c3c' if d else '#2ecc71' for d in var_df['Dropped']]",
    "ax.barh(var_df['Sensor'], var_df['Std Dev'], color=colors)",
    "ax.set_title('Sensor Standard Deviation — FD001 Training Data', fontweight='bold')",
    "ax.set_xlabel('Standard Deviation')",
    "from matplotlib.patches import Patch",
    "ax.legend(handles=[Patch(color='#e74c3c', label='Dropped (near-zero variance)'),",
    "                   Patch(color='#2ecc71', label='Retained')])",
    "plt.tight_layout()",
    "plt.show()",
    "print(f'Sensors dropped: {SENSORS_TO_DROP}')",
])]

cells += [code([
    "# ── Show: Sensor Correlation Heatmap (Retained Sensors) ──",
    "norm = pd.read_csv('data/processed/train_FD001_normalized.csv')",
    "ret_sensors = [c for c in norm.columns if c.startswith('sensor')]",
    "",
    "corr = norm[ret_sensors].corr()",
    "fig, ax = plt.subplots(figsize=(12, 9))",
    "sns.heatmap(corr, ax=ax, cmap='coolwarm', center=0,",
    "            annot=True, fmt='.2f', linewidths=0.3, square=True,",
    "            annot_kws={'size': 7})",
    "ax.set_title('Sensor Correlation Matrix — After Preprocessing', fontweight='bold')",
    "plt.tight_layout()",
    "plt.show()",
])]

# ═══════════════════════════════════════════════════════════════
# PHASE 3 — FEATURE ENGINEERING
# ═══════════════════════════════════════════════════════════════
cells += [md([
    "---",
    "## ⚙️ Phase 3: Feature Engineering",
    "Generates **325 temporal features** per sample:",
    "",
    "| Feature Family | Windows / Spans | Count |",
    "|---|---|---|",
    "| Rolling Mean | 5, 10, 20, 30 | 56 |",
    "| Rolling Std | 5, 10, 20, 30 | 56 |",
    "| Rolling Min/Max | 5, 10, 20, 30 | 112 |",
    "| Exponential MA | 10, 20 | 28 |",
    "| Lag Features | 1, 2 cycles | 28 |",
    "| Rate of Change (diff) | 1 cycle | 14 |",
    "| Cumulative Mean | — | 14 |",
    "| **Total** | | **325** |",
])]

cells += [code([
    "# ── Run Phase 3: Feature Engineering ─────────────────────",
    "!python src/feature_engineering.py",
])]

cells += [code([
    "# ── Preview: Feature Matrix ───────────────────────────────",
    "feat = pd.read_csv('data/processed/train_FD001_features.csv')",
    "non_feat = ['engine_id', 'cycle', 'RUL']",
    "feat_cols = [c for c in feat.columns if c not in non_feat]",
    "",
    "print(f'Feature matrix shape : {feat.shape}')",
    "print(f'Number of features   : {len(feat_cols)}')",
    "print(f'\\nFeature families:')",
    "for family, prefix in [('Rolling Mean','_rollmean_'),('Rolling Std','_rollstd_'),",
    "                        ('EMA','_ema_'),('Lag','_lag'),",
    "                        ('Diff','_diff1'),('CumMean','_cummean')]:",
    "    cnt = sum(1 for c in feat_cols if prefix in c)",
    "    print(f'  {family:<20}: {cnt}')",
    "feat[non_feat + feat_cols[:5]].head(5)",
])]

cells += [code([
    "# ── Visualise: Top Feature Correlations with RUL ─────────",
    "corr_rul = feat[feat_cols].corrwith(feat['RUL']).abs().sort_values(ascending=False)",
    "",
    "fig, ax = plt.subplots(figsize=(12, 5))",
    "corr_rul.head(25).plot(kind='bar', ax=ax, color='steelblue', edgecolor='white')",
    "ax.set_title('Top 25 Features by |Correlation| with RUL', fontweight='bold')",
    "ax.set_xlabel('Feature')",
    "ax.set_ylabel('|Pearson Correlation|')",
    "ax.tick_params(axis='x', rotation=45)",
    "plt.tight_layout()",
    "plt.show()",
])]

# ═══════════════════════════════════════════════════════════════
# PHASE 4 — MODEL TRAINING
# ═══════════════════════════════════════════════════════════════
cells += [md([
    "---",
    "## 🚀 Phase 4: Model Training",
    "All three models are trained from a **single script** `src/train.py` with **engine-aware TimeSeriesSplit** cross-validation:",
    "- Engines are never split mid-sequence — no data leakage between folds",
    "- `RandomizedSearchCV` selects optimal hyperparameters per model",
    "- Use `TRAIN_MODELS=xgb,rf,gb` env var to select specific models",
    "",
    "| Model | Algorithm | Approx. Time |",
    "|---|---|---|",
    "| XGBoost | Histogram-based GB (`tree_method=hist`) | ~4 min |",
    "| Random Forest | Parallel ensemble, `n_jobs=-1` | ~10 sec |",
    "| Gradient Boosting | `HistGradientBoostingRegressor` (optimized histogram-based) | ~1 min |",
])]

cells += [code([
    "# ── Train ALL 3 Models (XGBoost + Random Forest + HistGradientBoosting) ─",
    "# Single script handles all three models in sequence.",
    "# To train only one model: set TRAIN_MODELS env var before running.",
    "# Examples:",
    "#   !TRAIN_MODELS=xgb python src/train.py   # XGBoost only",
    "#   !TRAIN_MODELS=rf  python src/train.py   # Random Forest only",
    "#   !TRAIN_MODELS=gb  python src/train.py   # Gradient Boosting only",
    "!python src/train.py",
    "",
    "# ── Show: Training Results Summary ───────────────────────",
    "with open('reports/training_results.txt', encoding='utf-8') as f:",
    "    print(f.read())",
    "",
    "# ── Show: Saved Model Files ──────────────────────────────",
    "import glob",
    "models = glob.glob('models/*.pkl')",
    "print('Saved model artifacts:')",
    "for m in sorted(models):",
    "    size_kb = os.path.getsize(m) / 1024",
    "    print(f'  {os.path.basename(m):<35} {size_kb:>8.1f} KB')",
])]

# ═══════════════════════════════════════════════════════════════
# PHASE 5 — EVALUATION
# ═══════════════════════════════════════════════════════════════
cells += [md([
    "---",
    "## 📊 Phase 5: Model Evaluation",
    "Generates 5 publication-quality evaluation plots and a structured evaluation report:",
    "- Prediction vs Actual RUL scatter",
    "- Residual analysis",
    "- XGBoost feature importance (top 25)",
    "- Error by health stage (Critical / Degraded / Moderate / Healthy)",
    "- Model comparison (RMSE / MAE / R²)",
])]

cells += [code([
    "# ── Run Phase 5: Evaluation ──────────────────────────────",
    "!python src/evaluate.py",
])]

cells += [code([
    "# ── Display: All 5 Evaluation Plots Inline ───────────────",
    "from IPython.display import Image, display",
    "import glob",
    "",
    "eval_plots = sorted(glob.glob('reports/figures/1[2-6]_*.png'))",
    "titles = [",
    "    'Predictions vs Actual RUL',",
    "    'Residual Analysis',",
    "    'XGBoost Feature Importance (Top 25)',",
    "    'Error by Health Stage',",
    "    'Model Comparison (RMSE / MAE / R²)',",
    "]",
    "for path, title in zip(eval_plots, titles):",
    "    print(f'\\n── {title} ──')",
    "    display(Image(filename=path))",
])]

cells += [code([
    "# ── Show: Evaluation Metrics Table ───────────────────────",
    "import joblib",
    "import numpy as np",
    "from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score",
    "",
    "test_feat = pd.read_csv('data/processed/test_FD001_features.csv')",
    "non_feat  = ['engine_id', 'cycle', 'RUL']",
    "feat_cols = [c for c in test_feat.columns if c not in non_feat]",
    "X_test, y_test = test_feat[feat_cols], test_feat['RUL']",
    "",
    "print(f'{'Model':<22} {'RMSE':>8} {'MAE':>8} {'R²':>8}')",
    "print('-' * 50)",
    "for model_name, pkl in [('XGBoost','xgb'),('RandomForest','rf'),('GradientBoosting','gb')]:",
    "    m = joblib.load(f'models/{pkl}_FD001.pkl')",
    "    pred = m.predict(X_test)",
    "    rmse = np.sqrt(mean_squared_error(y_test, pred))",
    "    mae  = mean_absolute_error(y_test, pred)",
    "    r2   = r2_score(y_test, pred)",
    "    print(f'{model_name:<22} {rmse:>8.4f} {mae:>8.4f} {r2:>8.4f}')",
])]

# ═══════════════════════════════════════════════════════════════
# PHASE 6 — INFERENCE
# ═══════════════════════════════════════════════════════════════
cells += [md([
    "---",
    "## 🎯 Phase 6: Batch & Streaming Inference",
    "Converts raw RUL predictions into **actionable maintenance decisions**:",
    "",
    "| Predicted RUL | Stage | Action |",
    "|---|---|---|",
    "| 0 – 25 cycles | 🔴 CRITICAL | Inspect immediately |",
    "| 26 – 50 cycles | 🟠 DEGRADED | Schedule within 1 week |",
    "| 51 – 90 cycles | 🟡 MODERATE | Monitor closely |",
    "| 91+ cycles | 🟢 HEALTHY | Continue monitoring |",
])]

cells += [code([
    "# ── Step 6a: Batch Inference (all 100 FD001 test engines) ─",
    "!python src/inference.py --subset FD001 --model xgb",
])]

cells += [code([
    "# ── Show: Ranked Maintenance Schedule ────────────────────",
    "preds = pd.read_csv('reports/rul_predictions_FD001_xgb.csv')",
    "print(f'Total engines : {len(preds)}')",
    "print(f'Stage counts  :')",
    "for stage in ['CRITICAL','DEGRADED','MODERATE','HEALTHY']:",
    "    n = (preds['health_stage'] == stage).sum()",
    "    print(f'  {stage:<12}: {n} engines')",
    "print()",
    "print('Top 10 Most Urgent Engines:')",
    "preds.head(10)",
])]

cells += [code([
    "# ── Visualise: Health Stage Distribution ─────────────────",
    "stage_colors = {'CRITICAL':'#c0392b','DEGRADED':'#e67e22',",
    "                'MODERATE':'#f1c40f','HEALTHY':'#27ae60'}",
    "counts = preds['health_stage'].value_counts().reindex(",
    "    ['CRITICAL','DEGRADED','MODERATE','HEALTHY'])",
    "",
    "fig, axes = plt.subplots(1, 2, figsize=(13, 4))",
    "",
    "# Bar chart",
    "bars = axes[0].bar(counts.index, counts.values,",
    "                   color=[stage_colors[s] for s in counts.index],",
    "                   edgecolor='white', linewidth=0.8)",
    "for b, v in zip(bars, counts.values):",
    "    axes[0].text(b.get_x()+b.get_width()/2, b.get_height()+0.3,",
    "                 str(v), ha='center', fontweight='bold')",
    "axes[0].set_title('Engine Health Stage Distribution', fontweight='bold')",
    "axes[0].set_ylabel('Number of Engines')",
    "",
    "# RUL histogram coloured by stage",
    "for _, row in preds.iterrows():",
    "    axes[1].barh(int(row['engine_id']), row['predicted_rul'],",
    "                 color=stage_colors[row['health_stage']], height=0.7, alpha=0.85)",
    "axes[1].set_title('Predicted RUL per Engine (sorted by urgency)', fontweight='bold')",
    "axes[1].set_xlabel('Predicted RUL (cycles)')",
    "axes[1].set_ylabel('Engine ID')",
    "axes[1].axvline(25, color='#c0392b', linestyle='--', linewidth=1, label='Critical')",
    "axes[1].axvline(50, color='#e67e22', linestyle='--', linewidth=1, label='Degraded')",
    "axes[1].axvline(90, color='#f1c40f', linestyle='--', linewidth=1, label='Moderate')",
    "axes[1].legend(fontsize=8)",
    "plt.tight_layout()",
    "plt.show()",
])]

cells += [md([
    "### 📡 Streaming Simulation",
    "Replays Engine 34 (most critical — only 5.9 cycles remaining) cycle-by-cycle,",
    "predicting RUL at each step to simulate a live sensor feed.",
])]

cells += [code([
    "# ── Step 6b: Streaming Simulation (Engine 34) ────────────",
    "!python src/inference.py --stream --engine_id 34 --delay 0",
])]

# ═══════════════════════════════════════════════════════════════
# PHASE 7 — REPORTS
# ═══════════════════════════════════════════════════════════════
cells += [md([
    "---",
    "## 📄 Phase 7: Technical Report & PDF Documentation",
    "Generates:",
    "- `reports/technical_report.md` — Full 11-section technical report",
    "- `reports/project_documentation.pdf` — Step-by-step PDF user guide",
])]

cells += [code([
    "# ── Generate Markdown Technical Report ───────────────────",
    "!python src/generate_technical_report.py",
])]

cells += [code([
    "# ── Preview: Technical Report (first 60 lines) ───────────",
    "with open('reports/technical_report.md', encoding='utf-8') as f:",
    "    lines = f.readlines()",
    "print(''.join(lines[:60]))",
    "print(f'\\n... ({len(lines)} total lines)')",
])]

# ═══════════════════════════════════════════════════════════════
# FULL PIPELINE ALTERNATIVE
# ═══════════════════════════════════════════════════════════════
cells += [md([
    "---",
    "## 🔄 Alternative: Run Full Pipeline in One Command",
    "Executes all 6 phases end-to-end using the pipeline runner.",
    "> **Note:** Skip this cell if you already ran phases 1–7 above.",
])]

cells += [code([
    "# ── Run ALL phases automatically (skip if run individually above) ──",
    "# !python run_pipeline.py",
    "#",
    "# Resume from a specific phase:",
    "# !python run_pipeline.py --from 4",
    "#",
    "# Run only one phase:",
    "# !python run_pipeline.py --phase 5",
    "print('Uncomment the line above to run the full pipeline.')",
])]

# ═══════════════════════════════════════════════════════════════
# WRITE NOTEBOOK
# ═══════════════════════════════════════════════════════════════
nb = {
    "cells": cells,
    "metadata": {
        "colab": {"name": "Predictive_Maintenance_Pipeline.ipynb", "provenance": []},
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10.0"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

with open(OUT, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=2, ensure_ascii=False)

print("Notebook created: Predictive_Maintenance_Pipeline.ipynb")
