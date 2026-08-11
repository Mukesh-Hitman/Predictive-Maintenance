"""
config/config.py
-----------------
Centralized configuration for the Predictive Maintenance pipeline.
All paths, hyperparameters, and constants are defined here to ensure
reproducibility and easy modification across modules.
"""

import os

# ─────────────────────────────────────────────
# Reproducibility
# ─────────────────────────────────────────────
RANDOM_SEED = 42

# ─────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────
# Root of the repository (one level up from config/)
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Raw dataset directory
RAW_DATA_DIR = os.path.join(ROOT_DIR, "CMAPSSData")

# Processed / feature-engineered data
PROCESSED_DATA_DIR = os.path.join(ROOT_DIR, "data", "processed")

# Trained model output directory
MODELS_DIR = os.path.join(ROOT_DIR, "models")

# Reports and figures
REPORTS_DIR = os.path.join(ROOT_DIR, "reports")
FIGURES_DIR = os.path.join(REPORTS_DIR, "figures")

# ─────────────────────────────────────────────
# Dataset Subsets
# ─────────────────────────────────────────────
SUBSETS = ["FD001", "FD002", "FD003", "FD004"]

# ─────────────────────────────────────────────
# Column Definitions (26 columns in raw files)
# ─────────────────────────────────────────────
COLUMN_NAMES = (
    ["engine_id", "cycle"]
    + ["op_setting_1", "op_setting_2", "op_setting_3"]
    + [f"sensor_{i}" for i in range(1, 22)]   # sensor_1 … sensor_21
)

# ─────────────────────────────────────────────
# Sensors to DROP (near-zero or constant variance in most subsets)
# These sensors carry no useful signal and add noise.
# ─────────────────────────────────────────────
SENSORS_TO_DROP = [
    "sensor_1",   # constant across all cycles
    "sensor_5",   # constant
    "sensor_6",   # constant
    "sensor_10",  # constant
    "sensor_16",  # constant
    "sensor_18",  # constant
    "sensor_19",  # constant
]

# ─────────────────────────────────────────────
# RUL Configuration
# ─────────────────────────────────────────────
# Piecewise-linear RUL cap: engines far from failure are all treated
# as equally "healthy", reducing noise in early-life predictions.
RUL_CAP = 125  # cycles — standard value from literature

# ─────────────────────────────────────────────
# Feature Engineering
# ─────────────────────────────────────────────
# Rolling window sizes (in cycles) for statistical features
ROLLING_WINDOWS = [5, 10, 20, 30]

# ─────────────────────────────────────────────
# Model Training
# ─────────────────────────────────────────────
# Time Series Cross-Validation splits
N_CV_SPLITS = 5

# Test size fraction for hold-out split
TEST_SIZE = 0.2
