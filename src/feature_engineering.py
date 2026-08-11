"""
src/feature_engineering.py
----------------------------
Phase 3 - Feature Engineering Module

Transforms normalized sensor readings into rich temporal features that capture
equipment degradation patterns invisible in raw point-in-time readings.

Feature families generated:
  1. Rolling window statistics  — mean, std, min, max  (windows: 5, 10, 20, 30 cycles)
  2. Exponential moving average — EMA span 10 and 20 cycles
  3. Lag features              — 1-cycle and 2-cycle lookback
  4. Rate of change            — first difference (cycle-over-cycle delta)
  5. Cumulative statistics     — cumulative mean per engine (long-range trend)

Design note on test data:
  The Phase-1 test CSV stores only the LAST observed cycle per engine (with ground-truth RUL).
  Rolling features REQUIRE full time sequences. Therefore this module:
    - Loads the full raw test sequences directly from CMAPSSData/
    - Applies the Phase-2 scaler and sensor drops
    - Engineers features on the full sequence
    - Extracts the LAST row per engine (the evaluation snapshot)
    - Attaches ground-truth RUL from Phase-1 test CSV

Usage:
    python src/feature_engineering.py

Output:
    data/processed/train_FD001_features.csv ... FD004
    data/processed/test_FD001_features.csv  ... FD004
"""

import os
import sys
import logging
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import joblib

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

from config.config import (
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    MODELS_DIR,
    SUBSETS,
    COLUMN_NAMES,
    SENSORS_TO_DROP,
    ROLLING_WINDOWS,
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

NON_FEATURE_COLS = ["engine_id", "cycle", "RUL"]


# ─────────────────────────────────────────────
# Loaders
# ─────────────────────────────────────────────

def load_normalized_train(subset: str) -> pd.DataFrame:
    """Load the Phase-2 normalized training CSV."""
    path = os.path.join(PROCESSED_DATA_DIR, f"train_{subset}_normalized.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Normalized train file not found: {path}\n"
            "Run src/preprocessing.py first."
        )
    df = pd.read_csv(path)
    logger.info(f"  Loaded train_{subset}_normalized.csv — shape: {df.shape}")
    return df


def load_full_test_sequence(subset: str) -> pd.DataFrame:
    """
    Load the FULL raw test sequence (all cycles) for a given subset.

    The Phase-1 test CSV only contains the last cycle per engine.
    For rolling feature computation we need the complete history.

    Returns the raw test DataFrame with column names assigned.
    """
    path = os.path.join(RAW_DATA_DIR, f"test_{subset}.txt")
    df = pd.read_csv(path, sep=r"\s+", header=None, engine="python")
    df.dropna(axis=1, how="all", inplace=True)
    df.columns = COLUMN_NAMES
    logger.info(f"  Loaded full test_{subset}.txt — shape: {df.shape}")
    return df


def load_test_rul_labels(subset: str) -> pd.DataFrame:
    """Load Phase-1 test CSV (last cycle + RUL) to retrieve ground-truth RUL."""
    path = os.path.join(PROCESSED_DATA_DIR, f"test_{subset}.csv")
    df = pd.read_csv(path)[["engine_id", "RUL"]]
    logger.info(f"  Loaded ground-truth RUL for {subset} — {len(df)} engines")
    return df


def load_scaler(subset: str):
    """Load the Phase-2 fitted MinMaxScaler."""
    path = os.path.join(MODELS_DIR, f"scaler_{subset}.pkl")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Scaler not found: {path}\n"
            "Run src/preprocessing.py first."
        )
    return joblib.load(path)


# ─────────────────────────────────────────────
# Feature Engineering Functions
# ─────────────────────────────────────────────

def get_sensor_cols(df: pd.DataFrame) -> list[str]:
    """Return sensor column names present in df (excluding dropped sensors)."""
    return [
        c for c in df.columns
        if c.startswith("sensor_") and c not in SENSORS_TO_DROP
    ]


def add_rolling_features(
    df: pd.DataFrame,
    sensor_cols: list[str],
    windows: list[int],
) -> pd.DataFrame:
    """
    Add rolling window statistics for each sensor column.

    For each sensor and each window size, computes:
      - Rolling mean  : captures the local trend
      - Rolling std   : captures local volatility (proxy for instability)
      - Rolling min   : captures minimum reading in window
      - Rolling max   : captures maximum reading in window

    Rolling is computed within each engine group (groupby engine_id).
    NaN values at the start of each engine sequence (warm-up period) are
    filled by forward-fill then backward-fill.

    Parameters
    ----------
    df          : DataFrame sorted by (engine_id, cycle)
    sensor_cols : list of sensor column names to roll
    windows     : list of window sizes in cycles

    Returns
    -------
    pd.DataFrame with new rolling feature columns appended.
    """
    df = df.copy()
    new_cols = {}

    for w in windows:
        logger.info(f"    Computing rolling stats: window={w} ...")
        grouped = df.groupby("engine_id", group_keys=False)

        for sensor in sensor_cols:
            rolled = grouped[sensor].rolling(window=w, min_periods=1)
            new_cols[f"{sensor}_rollmean_{w}"] = rolled.mean().reset_index(level=0, drop=True)
            new_cols[f"{sensor}_rollstd_{w}"]  = rolled.std(ddof=0).reset_index(level=0, drop=True)
            new_cols[f"{sensor}_rollmin_{w}"]  = rolled.min().reset_index(level=0, drop=True)
            new_cols[f"{sensor}_rollmax_{w}"]  = rolled.max().reset_index(level=0, drop=True)

    new_df = pd.DataFrame(new_cols, index=df.index)
    df = pd.concat([df, new_df], axis=1)
    return df


def add_ema_features(
    df: pd.DataFrame,
    sensor_cols: list[str],
    spans: list[int] = None,
) -> pd.DataFrame:
    """
    Add Exponential Moving Average (EMA) features for each sensor.

    EMA gives more weight to recent observations, making it responsive
    to rapid degradation changes — important near end-of-life.

    Parameters
    ----------
    df          : DataFrame sorted by (engine_id, cycle)
    sensor_cols : list of sensor column names
    spans       : EMA span values (default: [10, 20])

    Returns
    -------
    pd.DataFrame with EMA columns appended.
    """
    if spans is None:
        spans = [10, 20]

    df = df.copy()
    new_cols = {}

    for span in spans:
        logger.info(f"    Computing EMA: span={span} ...")
        grouped = df.groupby("engine_id", group_keys=False)

        for sensor in sensor_cols:
            new_cols[f"{sensor}_ema_{span}"] = (
                grouped[sensor]
                .transform(lambda x: x.ewm(span=span, adjust=False).mean())
            )

    new_df = pd.DataFrame(new_cols, index=df.index)
    df = pd.concat([df, new_df], axis=1)
    return df


def add_lag_features(
    df: pd.DataFrame,
    sensor_cols: list[str],
    lags: list[int] = None,
) -> pd.DataFrame:
    """
    Add lag (lookback) features for each sensor.

    Lag-k gives the sensor value k cycles ago, allowing the model to
    observe recent history without requiring a sequence model.

    Parameters
    ----------
    df          : DataFrame sorted by (engine_id, cycle)
    sensor_cols : list of sensor column names
    lags        : list of lag steps (default: [1, 2])

    Returns
    -------
    pd.DataFrame with lag columns appended.
    """
    if lags is None:
        lags = [1, 2]

    df = df.copy()
    new_cols = {}

    logger.info(f"    Computing lag features: lags={lags} ...")
    for lag in lags:
        for sensor in sensor_cols:
            new_cols[f"{sensor}_lag{lag}"] = (
                df.groupby("engine_id")[sensor]
                .shift(lag)
            )

    new_df = pd.DataFrame(new_cols, index=df.index)
    df = pd.concat([df, new_df], axis=1)
    return df


def add_rate_of_change(
    df: pd.DataFrame,
    sensor_cols: list[str],
) -> pd.DataFrame:
    """
    Add first-difference (rate of change) features for each sensor.

    The cycle-over-cycle delta captures acceleration in degradation —
    a rapidly changing sensor indicates faster deterioration.

    Parameters
    ----------
    df          : DataFrame sorted by (engine_id, cycle)
    sensor_cols : list of sensor column names

    Returns
    -------
    pd.DataFrame with rate-of-change columns appended.
    """
    df = df.copy()
    new_cols = {}

    logger.info("    Computing rate-of-change (first diff) ...")
    for sensor in sensor_cols:
        new_cols[f"{sensor}_diff1"] = (
            df.groupby("engine_id")[sensor]
            .diff(1)
        )

    new_df = pd.DataFrame(new_cols, index=df.index)
    df = pd.concat([df, new_df], axis=1)
    return df


def add_cumulative_features(
    df: pd.DataFrame,
    sensor_cols: list[str],
) -> pd.DataFrame:
    """
    Add cumulative mean features for each sensor.

    The cumulative mean from cycle 1 captures the overall long-range
    trajectory of each sensor — useful for detecting slow, gradual drift.

    Parameters
    ----------
    df          : DataFrame sorted by (engine_id, cycle)
    sensor_cols : list of sensor column names

    Returns
    -------
    pd.DataFrame with cumulative mean columns appended.
    """
    df = df.copy()
    new_cols = {}

    logger.info("    Computing cumulative mean features ...")
    for sensor in sensor_cols:
        new_cols[f"{sensor}_cummean"] = (
            df.groupby("engine_id")[sensor]
            .transform("cumsum") /
            df.groupby("engine_id")["cycle"]
            .transform("cumcount").add(1)
        )

    new_df = pd.DataFrame(new_cols, index=df.index)
    df = pd.concat([df, new_df], axis=1)
    return df


def fill_nan_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fill NaN values introduced by rolling, lag, and diff operations.

    Strategy:
      - Forward fill within each engine group (carry last known value)
      - Backward fill for any remaining NaN at the very start of a sequence
      - Final fill with 0.0 for any edge cases

    Parameters
    ----------
    df : DataFrame potentially containing NaN feature columns

    Returns
    -------
    pd.DataFrame with NaN values filled.
    """
    nan_before = df.isnull().sum().sum()

    df = df.groupby("engine_id", group_keys=False).apply(
        lambda g: g.ffill().bfill()
    )
    df = df.fillna(0.0)   # Catch any remaining edge cases

    nan_after = df.isnull().sum().sum()
    logger.info(f"    NaN fill: {nan_before} -> {nan_after} missing values")
    return df


def save_features(df: pd.DataFrame, filename: str) -> str:
    """Save feature-engineered DataFrame to the processed data directory."""
    os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
    path = os.path.join(PROCESSED_DATA_DIR, filename)
    df.to_csv(path, index=False)
    logger.info(f"  Saved -> {path}")
    return path


# ─────────────────────────────────────────────
# Main Per-Subset Pipeline
# ─────────────────────────────────────────────

def engineer_features(df: pd.DataFrame, sensor_cols: list[str]) -> pd.DataFrame:
    """
    Apply the full feature engineering pipeline to a DataFrame.

    Order of operations:
      1. Sort by (engine_id, cycle) — required for correct rolling/lag
      2. Rolling window statistics (windows from config)
      3. Exponential moving averages
      4. Lag features
      5. Rate of change
      6. Cumulative mean
      7. Fill NaN values

    Parameters
    ----------
    df          : Normalized DataFrame (train or test sequence)
    sensor_cols : Sensor columns to feature-engineer

    Returns
    -------
    pd.DataFrame with all feature columns appended.
    """
    df = df.sort_values(["engine_id", "cycle"]).reset_index(drop=True)

    logger.info("  [1/5] Rolling window statistics ...")
    df = add_rolling_features(df, sensor_cols, ROLLING_WINDOWS)

    logger.info("  [2/5] Exponential moving averages ...")
    df = add_ema_features(df, sensor_cols, spans=[10, 20])

    logger.info("  [3/5] Lag features ...")
    df = add_lag_features(df, sensor_cols, lags=[1, 2])

    logger.info("  [4/5] Rate of change ...")
    df = add_rate_of_change(df, sensor_cols)

    logger.info("  [5/5] Cumulative mean ...")
    df = add_cumulative_features(df, sensor_cols)

    logger.info("  Filling NaN values ...")
    df = fill_nan_features(df)

    return df


def preprocess_full_test(subset: str) -> pd.DataFrame:
    """
    Preprocess the FULL raw test sequence for a given subset.

    Steps:
      1. Load full raw test .txt file
      2. Drop low-variance sensors (same as training)
      3. Apply the Phase-2 fitted scaler (no re-fitting)
      4. Return fully normalized full-sequence test DataFrame

    Parameters
    ----------
    subset : str   e.g. 'FD001'

    Returns
    -------
    pd.DataFrame  Normalized full test sequence (all cycles, all engines)
    """
    # Load raw test full sequence
    df = load_full_test_sequence(subset)

    # Drop same sensors as in preprocessing
    existing_drop = [c for c in SENSORS_TO_DROP if c in df.columns]
    df = df.drop(columns=existing_drop)

    # Identify sensor feature columns (same set as training)
    non_sensor = ["engine_id", "cycle",
                  "op_setting_1", "op_setting_2", "op_setting_3"]
    feature_cols = [c for c in df.columns if c not in non_sensor]

    # Apply the fitted scaler (transform only — no fit on test)
    scaler = load_scaler(subset)

    # The scaler was fitted on 14 sensor cols; align columns
    scaler_cols = scaler.feature_names_in_ if hasattr(scaler, "feature_names_in_") else feature_cols
    df[scaler_cols] = scaler.transform(df[scaler_cols])

    return df


def process_subset(subset: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Full feature engineering pipeline for one CMAPSS subset.

    Parameters
    ----------
    subset : str   e.g. 'FD001'

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        (train_features_df, test_features_df)
    """
    sep = "=" * 55
    logger.info(f"\n{sep}")
    logger.info(f"  Feature Engineering: {subset}")
    logger.info(sep)

    # ── TRAINING DATA ──────────────────────────────────
    logger.info("\n--- Training Data ---")
    train_df = load_normalized_train(subset)
    sensor_cols = get_sensor_cols(train_df)
    logger.info(f"  Sensor columns ({len(sensor_cols)}): {sensor_cols}")

    train_feat = engineer_features(train_df, sensor_cols)
    save_features(train_feat, f"train_{subset}_features.csv")

    # ── TEST DATA ──────────────────────────────────────
    logger.info("\n--- Test Data ---")
    # Load full sequence, preprocess with same scaler
    test_full = preprocess_full_test(subset)
    # Engineer features on full sequences
    test_feat_full = engineer_features(test_full, sensor_cols)

    # Extract LAST cycle per engine (evaluation snapshot)
    test_last = (
        test_feat_full.sort_values(["engine_id", "cycle"])
        .groupby("engine_id")
        .last()
        .reset_index()
    )

    # Attach ground-truth RUL from Phase-1 test CSV
    rul_labels = load_test_rul_labels(subset)
    # Sort both by engine_id to align
    test_last = test_last.sort_values("engine_id").reset_index(drop=True)
    rul_labels = rul_labels.sort_values("engine_id").reset_index(drop=True)
    test_last["RUL"] = rul_labels["RUL"].values

    save_features(test_last, f"test_{subset}_features.csv")

    # ── Summary ────────────────────────────────────────
    total_features = len(train_feat.columns) - len(NON_FEATURE_COLS)
    print(f"\n{'-'*55}")
    print(f"  [{subset}] Feature Engineering Complete")
    print(f"  Original sensors  : {len(sensor_cols)}")
    print(f"  Total features    : {total_features}")
    print(f"  Train shape       : {train_feat.shape}")
    print(f"  Test shape        : {test_last.shape}")
    print(f"{'-'*55}")

    return train_feat, test_last


# ─────────────────────────────────────────────
# Feature Summary Reporter
# ─────────────────────────────────────────────

def print_feature_groups(df: pd.DataFrame, sensor_cols: list[str]) -> None:
    """Print a breakdown of feature groups generated."""
    all_feat = [c for c in df.columns if c not in NON_FEATURE_COLS
                and not c.startswith("op_")]
    original   = [c for c in all_feat if c in sensor_cols]
    roll_mean  = [c for c in all_feat if "_rollmean_" in c]
    roll_std   = [c for c in all_feat if "_rollstd_"  in c]
    roll_min   = [c for c in all_feat if "_rollmin_"  in c]
    roll_max   = [c for c in all_feat if "_rollmax_"  in c]
    ema        = [c for c in all_feat if "_ema_"      in c]
    lag        = [c for c in all_feat if "_lag"       in c]
    diff       = [c for c in all_feat if "_diff1"     in c]
    cumm       = [c for c in all_feat if "_cummean"   in c]

    print("\n  Feature Group Breakdown:")
    print(f"    Original sensors       : {len(original)}")
    print(f"    Rolling mean           : {len(roll_mean)}  ({len(ROLLING_WINDOWS)} windows x {len(sensor_cols)} sensors)")
    print(f"    Rolling std            : {len(roll_std)}")
    print(f"    Rolling min            : {len(roll_min)}")
    print(f"    Rolling max            : {len(roll_max)}")
    print(f"    Exponential MA (EMA)   : {len(ema)}  (span 10,20 x {len(sensor_cols)} sensors)")
    print(f"    Lag features           : {len(lag)}  (lag 1,2 x {len(sensor_cols)} sensors)")
    print(f"    Rate of change (diff)  : {len(diff)}  (1 per sensor)")
    print(f"    Cumulative mean        : {len(cumm)}  (1 per sensor)")
    print(f"    {'─'*35}")
    print(f"    TOTAL FEATURES         : {len(all_feat)}")


# ─────────────────────────────────────────────
# Entry Point
# ─────────────────────────────────────────────

def run_feature_engineering() -> dict:
    """
    Run feature engineering for all four CMAPSS subsets.

    Returns
    -------
    dict  {subset: (train_features_df, test_features_df)}
    """
    logger.info("=" * 52)
    logger.info("  Predictive Maintenance -- Feature Engineering")
    logger.info("=" * 52)
    logger.info(f"  Rolling windows : {ROLLING_WINDOWS}")
    logger.info(f"  EMA spans       : [10, 20]")
    logger.info(f"  Lag steps       : [1, 2]")

    results = {}
    for subset in SUBSETS:
        train_feat, test_feat = process_subset(subset)
        results[subset] = (train_feat, test_feat)

        # Print feature breakdown for first subset only
        if subset == "FD001":
            sensor_cols = get_sensor_cols(train_feat)
            print_feature_groups(train_feat, sensor_cols)

    logger.info("\n  Feature engineering complete for all subsets.")
    logger.info(f"  Feature files in: {PROCESSED_DATA_DIR}")
    return results


if __name__ == "__main__":
    run_feature_engineering()
