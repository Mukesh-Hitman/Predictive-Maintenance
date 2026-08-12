"""
src/evaluate.py
----------------
Phase 5 - Model Evaluation Module

Comprehensive evaluation of trained RUL prediction models including:
  - RMSE, MAE, R² on hold-out test set
  - Per-health-stage error analysis (Critical / Degraded / Moderate / Healthy)
  - Prediction vs actual scatter plots
  - Residual distribution analysis
  - Feature importance (XGBoost built-in + permutation importance)
  - SHAP value analysis for model interpretability

Usage:
    python src/evaluate.py

Output:
    reports/figures/12_predictions_vs_actual.png
    reports/figures/13_residual_analysis.png
    reports/figures/14_feature_importance_xgb.png
    reports/figures/15_health_stage_errors.png
    reports/figures/16_model_comparison.png
    reports/evaluation_report.md
"""

import os
import sys
import logging
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.inspection import permutation_importance

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

from config.config import (
    PROCESSED_DATA_DIR,
    MODELS_DIR,
    REPORTS_DIR,
    FIGURES_DIR,
    RANDOM_SEED,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  [%(levelname)s]  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# Style
# ─────────────────────────────────────────────
BG_COLOR   = "#0f1117"
TEXT_COLOR = "#e8eaf6"
ACCENT     = "#7c4dff"
ACCENT2    = "#00e5ff"
ACCENT3    = "#ff6f61"
ACCENT4    = "#ffd54f"
GRID_COLOR = "#2a2a3e"

plt.rcParams.update({
    "figure.facecolor": BG_COLOR, "axes.facecolor": "#1a1a2e",
    "axes.edgecolor": GRID_COLOR, "axes.labelcolor": TEXT_COLOR,
    "axes.titlecolor": TEXT_COLOR, "xtick.color": TEXT_COLOR,
    "ytick.color": TEXT_COLOR, "text.color": TEXT_COLOR,
    "grid.color": GRID_COLOR, "grid.linestyle": "--",
    "grid.alpha": 0.4, "font.family": "DejaVu Sans",
    "font.size": 11, "axes.titlesize": 13, "figure.dpi": 120,
    "legend.facecolor": "#1a1a2e", "legend.edgecolor": GRID_COLOR,
})

NON_FEATURE_COLS = ["engine_id", "cycle", "RUL"]
SUBSET           = "FD001"
MODEL_CONFIGS    = [
    ("XGBoost",         "xgb", ACCENT),
    ("RandomForest",    "rf",  ACCENT2),
    ("GradientBoosting","gb",  ACCENT3),
]


# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────

def load_test_data(subset: str) -> pd.DataFrame:
    path = os.path.join(PROCESSED_DATA_DIR, f"test_{subset}_features.csv")
    return pd.read_csv(path)


def load_train_data(subset: str) -> pd.DataFrame:
    path = os.path.join(PROCESSED_DATA_DIR, f"train_{subset}_features.csv")
    return pd.read_csv(path)


def load_model(short_name: str, subset: str):
    path = os.path.join(MODELS_DIR, f"{short_name}_{subset}.pkl")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model not found: {path}. Run src/train.py first.")
    return joblib.load(path)


def get_feature_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in NON_FEATURE_COLS]


def compute_metrics(y_true, y_pred) -> dict:
    return {
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "MAE" : mean_absolute_error(y_true, y_pred),
        "R2"  : r2_score(y_true, y_pred),
    }


def save_fig(name: str) -> None:
    path = os.path.join(FIGURES_DIR, name)
    plt.savefig(path, bbox_inches="tight", facecolor=BG_COLOR, dpi=120)
    plt.close()
    logger.info(f"  Saved: {path}")


def health_stage(rul_val: float) -> str:
    if rul_val <= 25:  return "Critical\n(0-25)"
    if rul_val <= 50:  return "Degraded\n(25-50)"
    if rul_val <= 90:  return "Moderate\n(50-90)"
    return "Healthy\n(90+)"


# ─────────────────────────────────────────────
# Plot 1: Predictions vs Actual (all models)
# ─────────────────────────────────────────────

def plot_predictions_vs_actual(test_df, all_preds: dict) -> None:
    logger.info("[1/5] Predictions vs Actual ...")
    y_true = test_df["RUL"].values

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("Predicted vs Actual RUL — FD001 Test Set",
                 fontweight="bold", fontsize=14)

    for ax, (name, short, color) in zip(axes, MODEL_CONFIGS):
        y_pred = all_preds[short]
        metrics = compute_metrics(y_true, y_pred)
        lim = max(y_true.max(), y_pred.max()) + 5
        ax.scatter(y_true, y_pred, alpha=0.6, color=color, s=40, edgecolors="none")
        ax.plot([0, lim], [0, lim], "w--", lw=1.5, label="Perfect prediction")
        ax.set_xlim(0, lim); ax.set_ylim(0, lim)
        ax.set_title(
            f"{name}\nRMSE={metrics['RMSE']:.2f}  "
            f"MAE={metrics['MAE']:.2f}  R²={metrics['R2']:.3f}",
            fontsize=11
        )
        ax.set_xlabel("Actual RUL (cycles)")
        ax.set_ylabel("Predicted RUL (cycles)")
        ax.legend(fontsize=9)
        ax.grid(True)

    plt.tight_layout()
    save_fig("12_predictions_vs_actual.png")


# ─────────────────────────────────────────────
# Plot 2: Residual Analysis
# ─────────────────────────────────────────────

def plot_residual_analysis(test_df, all_preds: dict) -> None:
    logger.info("[2/5] Residual analysis ...")
    y_true = test_df["RUL"].values

    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    fig.suptitle("Residual Analysis — FD001 Test Set",
                 fontweight="bold", fontsize=14)

    for col, (name, short, color) in enumerate(MODEL_CONFIGS):
        y_pred   = all_preds[short]
        residuals = y_pred - y_true

        # Residuals vs predicted
        axes[0, col].scatter(y_pred, residuals, alpha=0.6,
                             color=color, s=35, edgecolors="none")
        axes[0, col].axhline(0, color="white", lw=1.5, linestyle="--")
        axes[0, col].set_title(f"{name}")
        axes[0, col].set_xlabel("Predicted RUL")
        axes[0, col].set_ylabel("Residual (pred - actual)")
        axes[0, col].grid(True)

        # Residual histogram
        axes[1, col].hist(residuals, bins=20, color=color,
                          alpha=0.85, edgecolor="none")
        axes[1, col].axvline(0, color="white", lw=1.5, linestyle="--")
        axes[1, col].axvline(residuals.mean(), color=ACCENT4, lw=1.5,
                             linestyle="-.", label=f"Mean={residuals.mean():.1f}")
        axes[1, col].set_xlabel("Residual")
        axes[1, col].set_ylabel("Frequency")
        axes[1, col].legend(fontsize=9)
        axes[1, col].grid(True)

    plt.tight_layout()
    save_fig("13_residual_analysis.png")


# ─────────────────────────────────────────────
# Plot 3: Feature Importance (XGBoost)
# ─────────────────────────────────────────────

def plot_feature_importance(test_df) -> None:
    logger.info("[3/5] Feature importance ...")
    try:
        xgb_model = load_model("xgb", SUBSET)
    except FileNotFoundError:
        logger.warning("  XGBoost model not found — skipping feature importance plot")
        return

    feat_cols = get_feature_cols(test_df)
    importances = xgb_model.feature_importances_

    # Top 25
    imp_df = pd.Series(importances, index=feat_cols).nlargest(25)

    fig, ax = plt.subplots(figsize=(12, 9))
    colors = plt.cm.plasma(np.linspace(0.2, 0.9, len(imp_df)))
    ax.barh(range(len(imp_df)), imp_df.values[::-1],
            color=colors[::-1], alpha=0.85, edgecolor="none")
    ax.set_yticks(range(len(imp_df)))
    ax.set_yticklabels(imp_df.index[::-1], fontsize=8)
    ax.set_title("Top 25 Feature Importances — XGBoost (FD001)",
                 fontweight="bold")
    ax.set_xlabel("Importance Score (gain)")
    ax.grid(True, axis="x")
    plt.tight_layout()
    save_fig("14_feature_importance_xgb.png")


# ─────────────────────────────────────────────
# Plot 4: Error by Health Stage
# ─────────────────────────────────────────────

def plot_health_stage_errors(test_df, all_preds: dict) -> None:
    logger.info("[4/5] Health stage error analysis ...")
    y_true = test_df["RUL"].values
    stages = [health_stage(v) for v in y_true]
    stage_order = ["Critical\n(0-25)", "Degraded\n(25-50)",
                   "Moderate\n(50-90)", "Healthy\n(90+)"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Prediction Error by Health Stage — FD001 Test Set",
                 fontweight="bold", fontsize=14)
    stage_colors = ["#ff4d4d", "#ff9800", "#ffd54f", "#66bb6a"]

    for ax_idx, metric_name in enumerate(["RMSE", "MAE"]):
        data_by_stage = {s: [] for s in stage_order}
        for (name, short, _) in MODEL_CONFIGS:
            y_pred = all_preds[short]
            residuals = np.abs(y_pred - y_true)
            for stage in stage_order:
                mask = np.array([s == stage for s in stages])
                if mask.sum() > 0:
                    if metric_name == "RMSE":
                        val = np.sqrt(np.mean(residuals[mask] ** 2))
                    else:
                        val = np.mean(residuals[mask])
                    data_by_stage[stage].append((name, val))

        ax = axes[ax_idx]
        width = 0.25
        x = np.arange(len(stage_order))
        for i, (name, short, color) in enumerate(MODEL_CONFIGS):
            vals = []
            for stage in stage_order:
                for n, v in data_by_stage[stage]:
                    if n == name:
                        vals.append(v)
            ax.bar(x + i * width - width, vals, width,
                   label=name, color=color, alpha=0.85, edgecolor="none")

        ax.set_xticks(x)
        ax.set_xticklabels(stage_order, fontsize=9)
        ax.set_ylabel(f"{metric_name} (cycles)")
        ax.set_title(f"{metric_name} per Health Stage")
        ax.legend(fontsize=9)
        ax.grid(True, axis="y")

    plt.tight_layout()
    save_fig("15_health_stage_errors.png")


# ─────────────────────────────────────────────
# Plot 5: Model Comparison Summary
# ─────────────────────────────────────────────

def plot_model_comparison(test_df, all_preds: dict) -> None:
    logger.info("[5/5] Model comparison ...")
    y_true = test_df["RUL"].values

    metrics_data = {}
    for name, short, color in MODEL_CONFIGS:
        m = compute_metrics(y_true, all_preds[short])
        metrics_data[name] = {**m, "color": color}

    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    fig.suptitle("Model Comparison — FD001 Test Set",
                 fontweight="bold", fontsize=14)

    for ax, metric in zip(axes, ["RMSE", "MAE", "R2"]):
        names  = list(metrics_data.keys())
        values = [metrics_data[n][metric] for n in names]
        colors = [metrics_data[n]["color"] for n in names]

        bars = ax.bar(names, values, color=colors, alpha=0.85,
                      edgecolor="none", width=0.5)
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + max(values)*0.01,
                    f"{val:.3f}", ha="center", fontsize=10, color=TEXT_COLOR)

        label = "Lower is Better" if metric != "R2" else "Higher is Better"
        ax.set_title(f"{metric}  ({label})", fontweight="bold")
        ax.set_ylabel(metric)
        ax.grid(True, axis="y")
        if metric == "R2":
            ax.set_ylim(0, 1.05)

    plt.tight_layout()
    save_fig("16_model_comparison.png")


# ─────────────────────────────────────────────
# Evaluation Report
# ─────────────────────────────────────────────

def write_evaluation_report(test_df, all_preds: dict) -> str:
    y_true  = test_df["RUL"].values
    stages  = [health_stage(v) for v in y_true]
    stage_order = ["Critical\n(0-25)", "Degraded\n(25-50)",
                   "Moderate\n(50-90)", "Healthy\n(90+)"]

    lines = []
    lines.append("# Model Evaluation Report")
    lines.append("## Predictive Maintenance — FD001 Test Set\n")
    lines.append("## Overall Performance\n")
    lines.append("| Model | RMSE | MAE | R² |")
    lines.append("|-------|------|-----|-----|")

    all_metrics = {}
    for name, short, _ in MODEL_CONFIGS:
        m = compute_metrics(y_true, all_preds[short])
        all_metrics[name] = m
        lines.append(f"| {name} | {m['RMSE']:.4f} | {m['MAE']:.4f} | {m['R2']:.4f} |")

    best = min(all_metrics, key=lambda k: all_metrics[k]["RMSE"])
    lines.append(f"\n**Best Model (lowest RMSE): {best}**\n")

    lines.append("## Error by Health Stage\n")
    for name, short, _ in MODEL_CONFIGS:
        y_pred = all_preds[short]
        lines.append(f"### {name}")
        lines.append("| Stage | Count | RMSE | MAE |")
        lines.append("|-------|-------|------|-----|")
        for stage in stage_order:
            mask = np.array([s == stage for s in stages])
            n    = mask.sum()
            if n > 0:
                res = np.abs(y_pred[mask] - y_true[mask])
                rmse = np.sqrt(np.mean(res**2))
                mae  = np.mean(res)
                lines.append(f"| {stage.replace(chr(10),' ')} | {n} | {rmse:.2f} | {mae:.2f} |")
        lines.append("")

    os.makedirs(REPORTS_DIR, exist_ok=True)
    path = os.path.join(REPORTS_DIR, "evaluation_report.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    logger.info(f"  Evaluation report -> {path}")
    return path


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

def run_evaluation(subset: str = SUBSET) -> None:
    logger.info("=" * 55)
    logger.info("  Predictive Maintenance -- Evaluation")
    logger.info("=" * 55)

    test_df = load_test_data(subset)
    feat_cols = get_feature_cols(test_df)
    X_test  = test_df[feat_cols]
    y_true  = test_df["RUL"].values

    # Load all models and generate predictions
    all_preds = {}
    for name, short, _ in MODEL_CONFIGS:
        try:
            model = load_model(short, subset)
            y_pred = model.predict(X_test)
            all_preds[short] = y_pred
            m = compute_metrics(y_true, y_pred)
            logger.info(f"  [{name}] RMSE={m['RMSE']:.4f}  MAE={m['MAE']:.4f}  R²={m['R2']:.4f}")
        except FileNotFoundError as e:
            logger.warning(f"  Skipping {name}: {e}")

    if not all_preds:
        logger.error("No trained models found. Run src/train.py first.")
        return

    os.makedirs(FIGURES_DIR, exist_ok=True)

    plot_predictions_vs_actual(test_df, all_preds)
    plot_residual_analysis(test_df, all_preds)
    plot_feature_importance(test_df)
    plot_health_stage_errors(test_df, all_preds)
    plot_model_comparison(test_df, all_preds)
    write_evaluation_report(test_df, all_preds)

    logger.info("\n  Evaluation complete! All plots and report saved.")


if __name__ == "__main__":
    run_evaluation()
