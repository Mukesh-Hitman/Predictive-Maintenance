"""
src/preprocessing.py
---------------------
Phase 2 - Preprocessing Module

Responsibilities:
  * Identify and drop constant / near-zero variance sensors
  * Normalize sensor readings using MinMaxScaler (per subset)
  * Persist fitted scalers to disk for reproducible inference
  * Save normalized DataFrames to data/processed/

Usage:
    python src/preprocessing.py

Output:
    data/processed/train_FD001_normalized.csv ... FD004
    data/processed/test_FD001_normalized.csv  ... FD004
    models/scaler_FD001.pkl                   ... FD004
"""

import os
import sys
import logging

import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import MinMaxScaler

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

from config.config import (
    PROCESSED_DATA_DIR,
    MODELS_DIR,
    SUBSETS,
    SENSORS_TO_DROP,
    RANDOM_SEED,
)

# ─────────────────────────────────────────────
# Logging
# ─────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  [%(levelname)s]  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# Columns that are never sensor readings (never normalized)
NON_SENSOR_COLS = ["engine_id", "cycle", "op_setting_1", "op_setting_2",
                   "op_setting_3", "RUL"]


# ─────────────────────────────────────────────
# Core Functions
# ─────────────────────────────────────────────

def load_processed(subset: str, split: str) -> pd.DataFrame:
    """
    Load a previously ingested (Phase 1) CSV file.

    Parameters
    ----------
    subset : str   e.g. 'FD001'
    split  : str   'train' or 'test'

    Returns
    -------
    pd.DataFrame
    """
    filepath = os.path.join(PROCESSED_DATA_DIR, f"{split}_{subset}.csv")
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"Processed file not found: {filepath}\n"
            "Run src/data_ingestion.py first."
        )
    df = pd.read_csv(filepath)
    logger.info(f"  Loaded {split}_{subset}.csv — shape: {df.shape}")
    return df


def identify_low_variance_sensors(
    train_df: pd.DataFrame,
    std_threshold: float = 1e-3,
) -> list[str]:
    """
    Identify sensor columns with near-zero standard deviation.

    Sensors with std <= std_threshold carry essentially no signal and
    should be dropped before model training.

    Parameters
    ----------
    train_df       : pd.DataFrame  Training DataFrame with 'RUL' column.
    std_threshold  : float         Sensors with std <= this value are flagged.

    Returns
    -------
    list[str]  Names of low-variance sensor columns.
    """
    sensor_cols = [
        c for c in train_df.columns
        if c.startswith("sensor_")
    ]
    stds = train_df[sensor_cols].std()
    low_var = stds[stds <= std_threshold].index.tolist()

    if low_var:
        logger.info(f"  Low-variance sensors (std <= {std_threshold}): {low_var}")
    else:
        logger.info("  No additional low-variance sensors found beyond config defaults.")

    return low_var


def drop_sensors(
    df: pd.DataFrame,
    sensors_to_drop: list[str],
) -> pd.DataFrame:
    """
    Drop specified sensor columns from the DataFrame.

    Only drops columns that actually exist; logs a warning for any missing ones.

    Parameters
    ----------
    df              : pd.DataFrame
    sensors_to_drop : list[str]

    Returns
    -------
    pd.DataFrame  DataFrame with sensor columns removed.
    """
    existing = [c for c in sensors_to_drop if c in df.columns]
    missing  = [c for c in sensors_to_drop if c not in df.columns]

    if missing:
        logger.warning(f"  Columns not found (skipped): {missing}")

    df = df.drop(columns=existing)
    logger.info(f"  Dropped {len(existing)} sensor(s): {existing}")
    logger.info(f"  Remaining columns: {df.shape[1]}")
    return df


def fit_scaler(
    train_df: pd.DataFrame,
    feature_cols: list[str],
) -> MinMaxScaler:
    """
    Fit a MinMaxScaler on training data sensor columns.

    Fitting on train only (never test) prevents data leakage.

    Parameters
    ----------
    train_df     : pd.DataFrame
    feature_cols : list[str]   Columns to scale.

    Returns
    -------
    MinMaxScaler  Fitted scaler instance.
    """
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaler.fit(train_df[feature_cols])
    logger.info(f"  Scaler fitted on {len(feature_cols)} feature columns.")
    return scaler


def apply_scaler(
    df: pd.DataFrame,
    scaler: MinMaxScaler,
    feature_cols: list[str],
) -> pd.DataFrame:
    """
    Apply a fitted MinMaxScaler to specified columns.

    Parameters
    ----------
    df           : pd.DataFrame
    scaler       : MinMaxScaler  Already fitted scaler.
    feature_cols : list[str]

    Returns
    -------
    pd.DataFrame  DataFrame with normalized feature columns.
    """
    df = df.copy()
    df[feature_cols] = scaler.transform(df[feature_cols])
    return df


def save_scaler(scaler: MinMaxScaler, subset: str) -> str:
    """
    Persist a fitted scaler to disk using joblib.

    Parameters
    ----------
    scaler : MinMaxScaler
    subset : str   e.g. 'FD001'

    Returns
    -------
    str  Path to saved scaler file.
    """
    os.makedirs(MODELS_DIR, exist_ok=True)
    path = os.path.join(MODELS_DIR, f"scaler_{subset}.pkl")
    joblib.dump(scaler, path)
    logger.info(f"  Scaler saved -> {path}")
    return path


def load_scaler(subset: str) -> MinMaxScaler:
    """
    Load a previously fitted scaler from disk.

    Parameters
    ----------
    subset : str   e.g. 'FD001'

    Returns
    -------
    MinMaxScaler
    """
    path = os.path.join(MODELS_DIR, f"scaler_{subset}.pkl")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Scaler not found: {path}\n"
            "Run src/preprocessing.py first."
        )
    return joblib.load(path)


def save_normalized(df: pd.DataFrame, filename: str) -> str:
    """
    Save a normalized DataFrame to the processed directory.

    Parameters
    ----------
    df       : pd.DataFrame
    filename : str   e.g. 'train_FD001_normalized.csv'

    Returns
    -------
    str  Full output path.
    """
    os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
    path = os.path.join(PROCESSED_DATA_DIR, filename)
    df.to_csv(path, index=False)
    logger.info(f"  Saved -> {path}")
    return path


def get_sensor_variance_report(train_df: pd.DataFrame) -> pd.DataFrame:
    """
    Build a variance report for all sensor columns.

    Returns
    -------
    pd.DataFrame  Sorted by std ascending, with mean/std/min/max columns.
    """
    sensor_cols = [c for c in train_df.columns if c.startswith("sensor_")]
    stats = train_df[sensor_cols].agg(["mean", "std", "min", "max"]).T
    stats.index.name = "sensor"
    stats = stats.sort_values("std")
    return stats


# ─────────────────────────────────────────────
# Main Pipeline
# ─────────────────────────────────────────────

def preprocess_subset(subset: str) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """
    Full preprocessing pipeline for one CMAPSS subset.

    Steps:
      1. Load Phase 1 processed train/test CSVs
      2. Identify and drop low-variance sensors (config + auto-detected)
      3. Fit MinMaxScaler on train features
      4. Apply scaler to both train and test
      5. Persist scaler to models/
      6. Save normalized CSVs

    Parameters
    ----------
    subset : str   e.g. 'FD001'

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame, list[str]]
        (normalized_train, normalized_test, kept_feature_cols)
    """
    logger.info(f"\n{'='*55}")
    logger.info(f"  Preprocessing subset: {subset}")
    logger.info(f"{'='*55}")

    # ── Step 1: Load ───────────────────────────────────
    logger.info("Step 1: Loading processed data ...")
    train_df = load_processed(subset, "train")
    test_df  = load_processed(subset, "test")

    # ── Step 2: Sensor Variance Report ─────────────────
    logger.info("Step 2: Analysing sensor variance ...")
    variance_report = get_sensor_variance_report(train_df)
    logger.info(f"\n{variance_report.to_string()}\n")

    # Auto-detect additional low-variance sensors
    auto_drop = identify_low_variance_sensors(train_df, std_threshold=1e-3)

    # Combine config-specified and auto-detected sensors to drop
    all_drop = list(set(SENSORS_TO_DROP + auto_drop))

    # ── Step 3: Drop Sensors ───────────────────────────
    logger.info("Step 3: Dropping low-variance sensors ...")
    train_df = drop_sensors(train_df, all_drop)
    test_df  = drop_sensors(test_df,  all_drop)

    # ── Step 4: Determine Feature Columns ──────────────
    # Everything that is not an identifier, metadata, or target
    feature_cols = [
        c for c in train_df.columns
        if c not in NON_SENSOR_COLS
    ]
    logger.info(f"  Feature columns for scaling ({len(feature_cols)}): {feature_cols}")

    # ── Step 5: Fit Scaler on Train ────────────────────
    logger.info("Step 4: Fitting MinMaxScaler on training features ...")
    scaler = fit_scaler(train_df, feature_cols)

    # ── Step 6: Apply Scaler ───────────────────────────
    logger.info("Step 5: Applying scaler to train and test ...")
    train_norm = apply_scaler(train_df, scaler, feature_cols)
    test_norm  = apply_scaler(test_df,  scaler, feature_cols)

    # ── Step 7: Persist Scaler ─────────────────────────
    logger.info("Step 6: Saving fitted scaler ...")
    save_scaler(scaler, subset)

    # ── Step 8: Save Normalized CSVs ──────────────────
    logger.info("Step 7: Saving normalized datasets ...")
    save_normalized(train_norm, f"train_{subset}_normalized.csv")
    save_normalized(test_norm,  f"test_{subset}_normalized.csv")

    # ── Summary ────────────────────────────────────────
    sep = "-" * 55
    print(f"\n{sep}")
    print(f"  [{subset}] Preprocessing Complete")
    print(f"  Sensors kept  : {len(feature_cols)}")
    print(f"  Sensors dropped: {len(all_drop)}  -> {all_drop}")
    print(f"  Train shape   : {train_norm.shape}")
    print(f"  Test shape    : {test_norm.shape}")
    print(sep)

    return train_norm, test_norm, feature_cols


def run_preprocessing() -> dict:
    """
    Run preprocessing for all four CMAPSS subsets.

    Returns
    -------
    dict  {subset: (train_df, test_df, feature_cols)}
    """
    logger.info("=" * 52)
    logger.info("  Predictive Maintenance -- Preprocessing")
    logger.info("=" * 52)

    results = {}
    for subset in SUBSETS:
        train_norm, test_norm, feature_cols = preprocess_subset(subset)
        results[subset] = (train_norm, test_norm, feature_cols)

    logger.info("\n  Preprocessing complete for all subsets.")
    logger.info(f"  Normalized files in: {PROCESSED_DATA_DIR}")
    logger.info(f"  Scalers saved in   : {MODELS_DIR}")
    return results


# ─────────────────────────────────────────────
# Entry Point
# ─────────────────────────────────────────────
if __name__ == "__main__":
    run_preprocessing()
