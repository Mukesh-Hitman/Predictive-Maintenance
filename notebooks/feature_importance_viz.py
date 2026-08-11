"""
notebooks/feature_importance_viz.py
-------------------------------------
Phase 3 - Feature Analysis Visualization

Generates plots showing:
  1. Feature correlation with RUL (top-N features)
  2. Feature group contribution breakdown (bar chart)
  3. Rolling mean degradation curves for top sensors
  4. Feature count summary across all subsets

Usage:
    python notebooks/feature_importance_viz.py
"""

import os
import sys
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

from config.config import PROCESSED_DATA_DIR, FIGURES_DIR

# ─────────────────────────────────────────────
# Style (matches EDA style)
# ─────────────────────────────────────────────
BG_COLOR   = "#0f1117"
TEXT_COLOR = "#e8eaf6"
ACCENT     = "#7c4dff"
ACCENT2    = "#00e5ff"
GRID_COLOR = "#2a2a3e"

plt.rcParams.update({
    "figure.facecolor": BG_COLOR, "axes.facecolor": "#1a1a2e",
    "axes.edgecolor": GRID_COLOR, "axes.labelcolor": TEXT_COLOR,
    "axes.titlecolor": TEXT_COLOR, "xtick.color": TEXT_COLOR,
    "ytick.color": TEXT_COLOR, "text.color": TEXT_COLOR,
    "grid.color": GRID_COLOR, "grid.linestyle": "--",
    "grid.alpha": 0.4, "font.family": "DejaVu Sans",
    "font.size": 10, "axes.titlesize": 13, "figure.dpi": 120,
    "legend.facecolor": "#1a1a2e", "legend.edgecolor": GRID_COLOR,
})

os.makedirs(FIGURES_DIR, exist_ok=True)

NON_FEAT = ["engine_id", "cycle", "RUL",
            "op_setting_1", "op_setting_2", "op_setting_3"]


def save_fig(name):
    path = os.path.join(FIGURES_DIR, name)
    plt.savefig(path, bbox_inches="tight", facecolor=BG_COLOR, dpi=120)
    plt.close()
    print(f"  Saved: {path}")


# ─────────────────────────────────────────────
# Plot 1: Top 30 Features by Correlation with RUL
# ─────────────────────────────────────────────
def plot_top_feature_correlations():
    print("[1/3] Top feature correlations with RUL ...")
    df = pd.read_csv(os.path.join(PROCESSED_DATA_DIR, "train_FD001_features.csv"))
    feat_cols = [c for c in df.columns if c not in NON_FEAT]

    corr = df[feat_cols + ["RUL"]].corr()["RUL"].drop("RUL")
    top30 = corr.abs().nlargest(30)
    top30_vals = corr[top30.index]

    colors = [ACCENT if v < 0 else ACCENT2 for v in top30_vals.values]

    fig, ax = plt.subplots(figsize=(12, 10))
    bars = ax.barh(range(len(top30_vals)), top30_vals.values[::-1],
                   color=colors[::-1], alpha=0.85, edgecolor="none")
    ax.set_yticks(range(len(top30_vals)))
    ax.set_yticklabels(top30_vals.index[::-1], fontsize=8)
    ax.axvline(0, color="white", lw=1.0, alpha=0.5)
    ax.set_title("Top 30 Features by |Correlation| with RUL — FD001\n"
                 "(Purple = negative corr,  Cyan = positive corr)",
                 fontweight="bold")
    ax.set_xlabel("Pearson Correlation with RUL")
    ax.grid(True, axis="x")
    plt.tight_layout()
    save_fig("09_top_feature_correlations.png")


# ─────────────────────────────────────────────
# Plot 2: Feature Group Contribution Breakdown
# ─────────────────────────────────────────────
def plot_feature_group_breakdown():
    print("[2/3] Feature group breakdown ...")
    df = pd.read_csv(os.path.join(PROCESSED_DATA_DIR, "train_FD001_features.csv"))
    feat_cols = [c for c in df.columns if c not in NON_FEAT]

    groups = {
        "Original\nSensors"  : [c for c in feat_cols if not any(
                                    t in c for t in ["roll","ema","lag","diff","cummean"])],
        "Rolling\nMean"      : [c for c in feat_cols if "_rollmean_" in c],
        "Rolling\nStd"       : [c for c in feat_cols if "_rollstd_"  in c],
        "Rolling\nMin"       : [c for c in feat_cols if "_rollmin_"  in c],
        "Rolling\nMax"       : [c for c in feat_cols if "_rollmax_"  in c],
        "EMA"                : [c for c in feat_cols if "_ema_"      in c],
        "Lag\nFeatures"      : [c for c in feat_cols if "_lag"       in c],
        "Rate of\nChange"    : [c for c in feat_cols if "_diff1"     in c],
        "Cumulative\nMean"   : [c for c in feat_cols if "_cummean"   in c],
    }

    labels = list(groups.keys())
    counts = [len(v) for v in groups.values()]
    colors = plt.cm.plasma(np.linspace(0.15, 0.9, len(labels)))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(f"Feature Engineering — {sum(counts)} Total Features (FD001)",
                 fontweight="bold", fontsize=14)

    # Bar chart
    bars = ax1.bar(labels, counts, color=colors, alpha=0.85, edgecolor="none")
    for bar, count in zip(bars, counts):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                 str(count), ha="center", fontsize=10, color=TEXT_COLOR)
    ax1.set_ylabel("Number of Features")
    ax1.set_title("Feature Count by Group")
    ax1.grid(True, axis="y")

    # Pie chart
    wedges, texts, autotexts = ax2.pie(
        counts, labels=labels, colors=colors,
        autopct="%1.1f%%", startangle=90,
        textprops={"color": TEXT_COLOR, "fontsize": 8},
        wedgeprops={"edgecolor": BG_COLOR, "linewidth": 1.5}
    )
    for at in autotexts:
        at.set_fontsize(8)
        at.set_color("white")
    ax2.set_title("Feature Group Distribution")
    ax2.set_facecolor(BG_COLOR)

    plt.tight_layout()
    save_fig("10_feature_group_breakdown.png")


# ─────────────────────────────────────────────
# Plot 3: Rolling Mean Smoothing Demonstration
# ─────────────────────────────────────────────
def plot_rolling_smoothing():
    print("[3/3] Rolling smoothing demonstration ...")
    df_raw = pd.read_csv(os.path.join(PROCESSED_DATA_DIR, "train_FD001_normalized.csv"))
    df_feat = pd.read_csv(os.path.join(PROCESSED_DATA_DIR, "train_FD001_features.csv"))

    # Pick one engine and the most correlated sensor
    engine_id = 1
    raw_eng  = df_raw[df_raw["engine_id"] == engine_id].sort_values("cycle")
    feat_eng = df_feat[df_feat["engine_id"] == engine_id].sort_values("cycle")
    sensor = "sensor_11"

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle(f"Rolling Feature Smoothing — Engine {engine_id}, {sensor} (FD001)",
                 fontweight="bold", fontsize=14)

    windows = [5, 10, 20, 30]
    colors  = [ACCENT, ACCENT2, "#ff6f61", "#ffd54f"]

    for ax, w, color in zip(axes.flat, windows, colors):
        ax.plot(raw_eng["cycle"], raw_eng[sensor],
                color="white", alpha=0.3, lw=1.0, label="Raw")
        col_name = f"{sensor}_rollmean_{w}"
        if col_name in feat_eng.columns:
            ax.plot(feat_eng["cycle"], feat_eng[col_name],
                    color=color, lw=2.0, label=f"Roll mean w={w}")
        ax.set_title(f"Window = {w} cycles", fontweight="bold")
        ax.set_xlabel("Cycle")
        ax.set_ylabel("Normalized Value")
        ax.legend(fontsize=9)
        ax.grid(True)

    plt.tight_layout()
    save_fig("11_rolling_smoothing.png")


def run_feature_viz():
    print("=" * 55)
    print("  Feature Engineering Visualization")
    print("=" * 55)
    plot_top_feature_correlations()
    plot_feature_group_breakdown()
    plot_rolling_smoothing()
    print("\n  Feature visualization complete!")


if __name__ == "__main__":
    run_feature_viz()
