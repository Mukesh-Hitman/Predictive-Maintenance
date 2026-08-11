"""
notebooks/eda_analysis.py
--------------------------
Phase 2 - Exploratory Data Analysis Script

Generates all EDA plots and saves them to reports/figures/.
Run this script to reproduce all EDA visualizations.

Usage:
    python notebooks/eda_analysis.py

Output:
    reports/figures/01_rul_distribution.png
    reports/figures/02_sensor_variance.png
    reports/figures/03_sensor_correlation.png
    reports/figures/04_sensor_degradation.png
    reports/figures/05_rul_by_engine.png
    reports/figures/06_operating_conditions.png
    reports/figures/07_sensor_boxplots.png
    reports/figures/08_cycle_length_distribution.png
"""

import os
import sys
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # Non-interactive backend — saves to file
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

from config.config import PROCESSED_DATA_DIR, FIGURES_DIR, SENSORS_TO_DROP

# ─────────────────────────────────────────────
# Plot Style
# ─────────────────────────────────────────────
PALETTE   = "viridis"
BG_COLOR  = "#0f1117"
TEXT_COLOR = "#e8eaf6"
ACCENT    = "#7c4dff"
ACCENT2   = "#00e5ff"
GRID_COLOR = "#2a2a3e"

plt.rcParams.update({
    "figure.facecolor"  : BG_COLOR,
    "axes.facecolor"    : "#1a1a2e",
    "axes.edgecolor"    : GRID_COLOR,
    "axes.labelcolor"   : TEXT_COLOR,
    "axes.titlecolor"   : TEXT_COLOR,
    "xtick.color"       : TEXT_COLOR,
    "ytick.color"       : TEXT_COLOR,
    "text.color"        : TEXT_COLOR,
    "grid.color"        : GRID_COLOR,
    "grid.linestyle"    : "--",
    "grid.alpha"        : 0.4,
    "font.family"       : "DejaVu Sans",
    "font.size"         : 11,
    "axes.titlesize"    : 14,
    "axes.labelsize"    : 12,
    "legend.facecolor"  : "#1a1a2e",
    "legend.edgecolor"  : GRID_COLOR,
    "legend.fontsize"   : 10,
    "figure.dpi"        : 120,
})

os.makedirs(FIGURES_DIR, exist_ok=True)


# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────

def load_train(subset: str) -> pd.DataFrame:
    path = os.path.join(PROCESSED_DATA_DIR, f"train_{subset}.csv")
    return pd.read_csv(path)


def save_fig(name: str) -> None:
    path = os.path.join(FIGURES_DIR, name)
    plt.savefig(path, bbox_inches="tight", facecolor=BG_COLOR, dpi=120)
    plt.close()
    print(f"  Saved: {path}")


def get_sensor_cols(df: pd.DataFrame, drop: bool = True) -> list[str]:
    cols = [c for c in df.columns if c.startswith("sensor_")]
    if drop:
        cols = [c for c in cols if c not in SENSORS_TO_DROP]
    return cols


# ─────────────────────────────────────────────
# Plot 1: RUL Distribution across all subsets
# ─────────────────────────────────────────────

def plot_rul_distribution():
    print("\n[1/8] RUL Distribution ...")
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle("RUL Distribution Across All CMAPSS Subsets", fontsize=16,
                 color=TEXT_COLOR, fontweight="bold", y=1.01)

    subsets = ["FD001", "FD002", "FD003", "FD004"]
    colors  = [ACCENT, ACCENT2, "#ff6f61", "#ffd54f"]

    for ax, subset, color in zip(axes.flat, subsets, colors):
        df = load_train(subset)
        ax.hist(df["RUL"], bins=40, color=color, alpha=0.85, edgecolor="none")
        ax.axvline(df["RUL"].mean(), color="white", linestyle="--", lw=1.5,
                   label=f"Mean = {df['RUL'].mean():.1f}")
        ax.set_title(subset, fontweight="bold")
        ax.set_xlabel("Remaining Useful Life (cycles)")
        ax.set_ylabel("Frequency")
        ax.legend()
        ax.grid(True)

    plt.tight_layout()
    save_fig("01_rul_distribution.png")


# ─────────────────────────────────────────────
# Plot 2: Sensor Variance Bar Chart (FD001)
# ─────────────────────────────────────────────

def plot_sensor_variance():
    print("[2/8] Sensor Variance ...")
    df = load_train("FD001")
    sensor_cols = [c for c in df.columns if c.startswith("sensor_")]
    stds = df[sensor_cols].std().sort_values()

    fig, ax = plt.subplots(figsize=(14, 6))
    bars = ax.barh(
        stds.index, stds.values,
        color=[("#ff4d4d" if c in SENSORS_TO_DROP else ACCENT) for c in stds.index],
        alpha=0.85, edgecolor="none"
    )
    ax.axvline(1e-3, color="white", linestyle="--", lw=1.5,
               label="Drop threshold (std = 0.001)")
    ax.set_title("Sensor Standard Deviation — FD001\n(Red = Dropped, Purple = Kept)",
                 fontweight="bold")
    ax.set_xlabel("Standard Deviation")
    ax.set_ylabel("Sensor")
    ax.legend()
    ax.grid(True, axis="x")
    plt.tight_layout()
    save_fig("02_sensor_variance.png")


# ─────────────────────────────────────────────
# Plot 3: Sensor Correlation Heatmap (FD001)
# ─────────────────────────────────────────────

def plot_correlation_heatmap():
    print("[3/8] Sensor Correlation Heatmap ...")
    df = load_train("FD001")
    sensor_cols = get_sensor_cols(df, drop=True)

    corr = df[sensor_cols + ["RUL"]].corr()

    fig, ax = plt.subplots(figsize=(14, 11))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(
        corr, mask=mask, ax=ax,
        cmap="coolwarm", center=0, vmin=-1, vmax=1,
        annot=True, fmt=".2f", annot_kws={"size": 7},
        linewidths=0.3, linecolor=GRID_COLOR,
        cbar_kws={"shrink": 0.75}
    )
    ax.set_title("Sensor Correlation Matrix (FD001) — Including RUL",
                 fontweight="bold", pad=15)
    plt.tight_layout()
    save_fig("03_sensor_correlation.png")


# ─────────────────────────────────────────────
# Plot 4: Sensor Degradation Trends (FD001)
# ─────────────────────────────────────────────

def plot_sensor_degradation():
    print("[4/8] Sensor Degradation Trends ...")
    df = load_train("FD001")
    sensor_cols = get_sensor_cols(df, drop=True)

    # Pick sensors with highest absolute correlation with RUL
    corr_with_rul = df[sensor_cols].corrwith(df["RUL"]).abs().sort_values(ascending=False)
    top_sensors   = corr_with_rul.head(6).index.tolist()

    # Sample 5 random engines for clarity
    np.random.seed(42)
    sample_engines = np.random.choice(df["engine_id"].unique(), size=5, replace=False)

    fig, axes = plt.subplots(3, 2, figsize=(14, 12))
    fig.suptitle("Top 6 Sensors — Degradation Trends Over Operational Cycles\n"
                 "(5 sample engines, FD001)", fontsize=14, fontweight="bold")

    colors = plt.cm.plasma(np.linspace(0.2, 0.9, len(sample_engines)))

    for ax, sensor in zip(axes.flat, top_sensors):
        for eng, color in zip(sample_engines, colors):
            eng_df = df[df["engine_id"] == eng].sort_values("cycle")
            ax.plot(eng_df["cycle"], eng_df[sensor],
                    color=color, alpha=0.75, linewidth=1.2,
                    label=f"Engine {eng}")
        corr_val = df[sensor].corr(df["RUL"])
        ax.set_title(f"{sensor}  (corr w/ RUL = {corr_val:.3f})", fontweight="bold")
        ax.set_xlabel("Cycle")
        ax.set_ylabel("Sensor Value")
        ax.grid(True)

    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5,
               bbox_to_anchor=(0.5, -0.02))
    plt.tight_layout()
    save_fig("04_sensor_degradation.png")


# ─────────────────────────────────────────────
# Plot 5: Engine Lifetime Distribution (FD001)
# ─────────────────────────────────────────────

def plot_engine_lifetimes():
    print("[5/8] Engine Lifetime Distribution ...")
    df = load_train("FD001")
    lifetimes = df.groupby("engine_id")["cycle"].max().sort_values()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Engine Lifetime Distribution — FD001", fontsize=14,
                 fontweight="bold")

    # Histogram
    axes[0].hist(lifetimes, bins=20, color=ACCENT, alpha=0.85, edgecolor="none")
    axes[0].axvline(lifetimes.mean(), color="white", linestyle="--", lw=1.5,
                    label=f"Mean = {lifetimes.mean():.0f} cycles")
    axes[0].set_title("Engine Lifetime Histogram")
    axes[0].set_xlabel("Max Cycles (lifetime)")
    axes[0].set_ylabel("Number of Engines")
    axes[0].legend()
    axes[0].grid(True)

    # Bar chart of individual engine lifetimes
    axes[1].bar(lifetimes.index, lifetimes.values,
                color=plt.cm.plasma(lifetimes.values / lifetimes.max()),
                alpha=0.85, width=0.8)
    axes[1].set_title("Individual Engine Lifetimes (sorted)")
    axes[1].set_xlabel("Engine ID")
    axes[1].set_ylabel("Lifetime (cycles)")
    axes[1].grid(True, axis="y")

    plt.tight_layout()
    save_fig("05_rul_by_engine.png")


# ─────────────────────────────────────────────
# Plot 6: Operating Conditions (FD002 — 6 conds)
# ─────────────────────────────────────────────

def plot_operating_conditions():
    print("[6/8] Operating Conditions ...")
    df = load_train("FD002")

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Operating Settings Distribution — FD002 (6 Conditions)",
                 fontsize=14, fontweight="bold")

    for ax, col, color in zip(axes,
                               ["op_setting_1", "op_setting_2", "op_setting_3"],
                               [ACCENT, ACCENT2, "#ffd54f"]):
        ax.hist(df[col], bins=30, color=color, alpha=0.85, edgecolor="none")
        ax.set_title(col.replace("_", " ").title())
        ax.set_xlabel("Value")
        ax.set_ylabel("Frequency")
        ax.grid(True)

    plt.tight_layout()
    save_fig("06_operating_conditions.png")


# ─────────────────────────────────────────────
# Plot 7: Sensor Boxplots by RUL bucket (FD001)
# ─────────────────────────────────────────────

def plot_sensor_boxplots():
    print("[7/8] Sensor Boxplots by RUL Bucket ...")
    df = load_train("FD001")
    sensor_cols = get_sensor_cols(df, drop=True)

    # Bucket RUL into 4 health stages
    df["health_stage"] = pd.cut(
        df["RUL"],
        bins=[0, 25, 50, 90, 125],
        labels=["Critical\n(0-25)", "Degraded\n(25-50)",
                "Moderate\n(50-90)", "Healthy\n(90-125)"]
    )

    # Pick top 4 most-correlated sensors for space
    top4 = df[sensor_cols].corrwith(df["RUL"]).abs().nlargest(4).index.tolist()

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle("Sensor Distribution by Health Stage — FD001",
                 fontsize=14, fontweight="bold")
    palette = ["#ff4d4d", "#ff9800", "#ffd54f", "#66bb6a"]

    for ax, sensor in zip(axes.flat, top4):
        data_clean = df.dropna(subset=["health_stage"])
        groups = [data_clean[data_clean["health_stage"] == s][sensor].dropna()
                  for s in data_clean["health_stage"].cat.categories]
        bp = ax.boxplot(groups, patch_artist=True,
                        medianprops={"color": "white", "linewidth": 2})
        for patch, color in zip(bp["boxes"], palette):
            patch.set_facecolor(color)
            patch.set_alpha(0.75)
        ax.set_title(sensor, fontweight="bold")
        ax.set_xticklabels(data_clean["health_stage"].cat.categories)
        ax.set_ylabel("Sensor Value")
        ax.grid(True, axis="y")

    plt.tight_layout()
    save_fig("07_sensor_boxplots.png")


# ─────────────────────────────────────────────
# Plot 8: Data Summary Table Heatmap
# ─────────────────────────────────────────────

def plot_dataset_overview():
    print("[8/8] Dataset Overview Summary ...")
    summary_data = {
        "Subset"         : ["FD001", "FD002", "FD003", "FD004"],
        "Train Engines"  : [100, 260, 100, 248],
        "Test Engines"   : [100, 259, 100, 249],
        "Train Rows"     : [20631, 53759, 24720, 61249],
        "Conditions"     : [1, 6, 1, 6],
        "Fault Modes"    : [1, 1, 2, 2],
    }
    summary_df = pd.DataFrame(summary_data).set_index("Subset")

    fig, (ax_table, ax_bar) = plt.subplots(1, 2, figsize=(14, 5),
                                            gridspec_kw={"width_ratios": [1, 1.5]})
    fig.suptitle("CMAPSS Dataset Overview", fontsize=14, fontweight="bold")

    # Heatmap of normalized values
    normed = (summary_df - summary_df.min()) / (summary_df.max() - summary_df.min() + 1e-9)
    sns.heatmap(normed.T, ax=ax_table, cmap="YlOrRd", annot=summary_df.T.values,
                fmt="g", linewidths=0.5, linecolor=GRID_COLOR,
                cbar=False, annot_kws={"size": 11, "color": "black"})
    ax_table.set_title("Summary Table (values annotated)", fontweight="bold")
    ax_table.set_xticklabels(summary_df.index, fontsize=12)

    # Training rows bar chart
    colors = [ACCENT, ACCENT2, "#ff6f61", "#ffd54f"]
    ax_bar.bar(summary_df.index, summary_df["Train Rows"], color=colors,
               alpha=0.85, edgecolor="none")
    for i, (subset, row) in enumerate(summary_df.iterrows()):
        ax_bar.text(i, row["Train Rows"] + 500, f"{row['Train Rows']:,}",
                    ha="center", fontsize=11, color=TEXT_COLOR)
    ax_bar.set_title("Training Samples per Subset", fontweight="bold")
    ax_bar.set_ylabel("Number of Rows")
    ax_bar.grid(True, axis="y")

    plt.tight_layout()
    save_fig("08_cycle_length_distribution.png")


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

def run_eda():
    print("=" * 55)
    print("  Predictive Maintenance -- EDA Analysis")
    print("=" * 55)
    print(f"  Figures will be saved to: {FIGURES_DIR}\n")

    plot_rul_distribution()
    plot_sensor_variance()
    plot_correlation_heatmap()
    plot_sensor_degradation()
    plot_engine_lifetimes()
    plot_operating_conditions()
    plot_sensor_boxplots()
    plot_dataset_overview()

    print("\n  EDA complete! All figures saved.")
    print(f"  Location: {FIGURES_DIR}")


if __name__ == "__main__":
    run_eda()
