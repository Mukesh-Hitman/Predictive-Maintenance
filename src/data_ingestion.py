"""
src/data_ingestion.py
----------------------
Phase 1 — Data Ingestion Module

Responsibilities:
  • Load raw NASA CMAPSS train/test files for all four subsets (FD001–FD004)
  • Assign proper column names (no headers in raw files)
  • Compute Remaining Useful Life (RUL) labels for training data
  • Load ground-truth RUL values for test data
  • Save fully labelled train and test DataFrames to data/processed/

Usage:
    python src/data_ingestion.py

Output:
    data/processed/train_FD001.csv ... train_FD004.csv
    data/processed/test_FD001.csv  ... test_FD004.csv
"""

import os
import sys
import logging

import pandas as pd
import numpy as np

# ── Allow imports from the project root regardless of where script is run ──
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

from config.config import (
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    SUBSETS,
    COLUMN_NAMES,
    RUL_CAP,
)

# ─────────────────────────────────────────────
# Logging Setup
# ─────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  [%(levelname)s]  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# Core Functions
# ─────────────────────────────────────────────

def load_raw_file(filepath: str) -> pd.DataFrame:
    """
    Load a single raw CMAPSS text file into a DataFrame.

    The files are space-separated with no header row and may contain
    trailing whitespace columns — these are dropped automatically.

    Parameters
    ----------
    filepath : str
        Absolute path to the raw .txt file.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns as defined in COLUMN_NAMES.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Raw data file not found: {filepath}")

    df = pd.read_csv(
        filepath,
        sep=r"\s+",      # one or more whitespace characters as separator
        header=None,     # no header in raw files
        engine="python",
    )

    # Drop any extra empty columns created by trailing spaces
    df.dropna(axis=1, how="all", inplace=True)

    # Assign column names — we expect exactly 26 columns
    if df.shape[1] != len(COLUMN_NAMES):
        raise ValueError(
            f"Expected {len(COLUMN_NAMES)} columns but got {df.shape[1]} "
            f"in file: {filepath}"
        )
    df.columns = COLUMN_NAMES

    logger.info(f"  Loaded '{os.path.basename(filepath)}' — shape: {df.shape}")
    return df


def compute_rul(train_df: pd.DataFrame, rul_cap: int = RUL_CAP) -> pd.DataFrame:
    """
    Compute the Remaining Useful Life (RUL) for each row in the training set.

    Strategy:
      1. Find the maximum cycle for each engine (its failure point).
      2. RUL = max_cycle - current_cycle  (linear degradation model).
      3. Apply piecewise-linear cap: RUL values above `rul_cap` are capped.
         This reflects the assumption that engines far from failure are all
         equally 'healthy', reducing early-life noise during training.

    Parameters
    ----------
    train_df : pd.DataFrame
        Raw training DataFrame with 'engine_id' and 'cycle' columns.
    rul_cap : int
        Maximum RUL value to allow (default from config).

    Returns
    -------
    pd.DataFrame
        Training DataFrame with an added 'RUL' column.
    """
    # Step 1: Maximum cycle per engine = failure point
    max_cycles = (
        train_df.groupby("engine_id")["cycle"]
        .max()
        .reset_index()
        .rename(columns={"cycle": "max_cycle"})
    )

    # Step 2: Merge and compute raw RUL
    df = train_df.merge(max_cycles, on="engine_id", how="left")
    df["RUL"] = df["max_cycle"] - df["cycle"]

    # Step 3: Piecewise-linear cap
    df["RUL"] = df["RUL"].clip(upper=rul_cap)

    # Cleanup
    df.drop(columns=["max_cycle"], inplace=True)

    logger.info(
        f"  RUL computed — min: {df['RUL'].min()}, "
        f"max: {df['RUL'].max()}, mean: {df['RUL'].mean():.2f}"
    )
    return df


def load_rul_ground_truth(filepath: str, test_df: pd.DataFrame) -> pd.DataFrame:
    """
    Load ground-truth RUL values for the test set and attach them.

    The RUL files contain one integer per line — each value corresponds
    to the last observed cycle of one engine in the test set.

    Parameters
    ----------
    filepath : str
        Path to the RUL_FD00X.txt ground-truth file.
    test_df : pd.DataFrame
        Test DataFrame — only the last observed cycle per engine is used.

    Returns
    -------
    pd.DataFrame
        Test DataFrame containing only the last cycle per engine,
        with a 'RUL' column added.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"RUL ground-truth file not found: {filepath}")

    # Each line = one RUL value for one engine (in engine_id order)
    rul_values = pd.read_csv(filepath, sep=r"\s+", header=None, engine="python")
    rul_values = rul_values.iloc[:, 0].values  # 1-D array

    # Keep only the LAST cycle per engine (the snapshot we predict from)
    last_cycles = (
        test_df.groupby("engine_id")
        .apply(lambda g: g.iloc[-1], include_groups=False)  # last row per engine
        .reset_index()
    )

    # Sanity check: number of engines must match number of RUL values
    if len(last_cycles) != len(rul_values):
        raise ValueError(
            f"Number of test engines ({len(last_cycles)}) does not match "
            f"number of RUL ground-truth values ({len(rul_values)})"
        )

    last_cycles["RUL"] = rul_values

    logger.info(
        f"  Test RUL loaded — min: {last_cycles['RUL'].min()}, "
        f"max: {last_cycles['RUL'].max()}, mean: {last_cycles['RUL'].mean():.2f}"
    )
    return last_cycles


def validate_dataframe(df: pd.DataFrame, name: str) -> None:
    """
    Run basic data quality checks on a loaded DataFrame.

    Checks performed:
      • No completely empty rows
      • No fully null columns
      • engine_id and cycle are positive integers
      • RUL (if present) is non-negative

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame to validate.
    name : str
        Descriptive name for log messages.
    """
    issues = []

    # Check for rows that are entirely null
    all_null_rows = df.isnull().all(axis=1).sum()
    if all_null_rows > 0:
        issues.append(f"{all_null_rows} completely null rows found")

    # Check for columns with any null values
    null_cols = df.columns[df.isnull().any()].tolist()
    if null_cols:
        issues.append(f"Null values in columns: {null_cols}")

    # engine_id and cycle must be positive
    if (df["engine_id"] <= 0).any():
        issues.append("engine_id contains non-positive values")
    if (df["cycle"] <= 0).any():
        issues.append("cycle contains non-positive values")

    # RUL must be non-negative if present
    if "RUL" in df.columns and (df["RUL"] < 0).any():
        issues.append("RUL contains negative values")

    if issues:
        for issue in issues:
            logger.warning(f"  [VALIDATION] {name}: {issue}")
    else:
        logger.info(f"  [VALIDATION] {name}: All checks passed ✓")


def save_processed(df: pd.DataFrame, filename: str) -> str:
    """
    Save a processed DataFrame as CSV to the processed data directory.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame to save.
    filename : str
        Output filename (e.g., 'train_FD001.csv').

    Returns
    -------
    str
        Full path to the saved file.
    """
    os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
    filepath = os.path.join(PROCESSED_DATA_DIR, filename)
    df.to_csv(filepath, index=False)
    logger.info(f"  Saved → {filepath}")
    return filepath


def print_summary(subset: str, train_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    """Print a compact summary of the ingested subset."""
    n_train_engines = train_df["engine_id"].nunique()
    n_test_engines  = test_df["engine_id"].nunique()

    sep = "-" * 55
    print(f"\n{sep}")
    print(f"  Subset : {subset}")
    print(f"  Train  : {len(train_df):>7,} rows | {n_train_engines} engines")
    print(f"  Test   : {len(test_df):>7,} rows | {n_test_engines} engines")
    print(f"  Columns: {list(train_df.columns[:5])} ... (total {len(train_df.columns)})")
    print(f"  RUL range (train): {train_df['RUL'].min()} - {train_df['RUL'].max()}")
    print(sep)


# ---------------------------------------------
# Main Pipeline
# ---------------------------------------------

def ingest_subset(subset: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Full ingestion pipeline for a single CMAPSS subset.

    Steps:
      1. Load raw train and test files
      2. Compute / load RUL labels
      3. Validate data quality
      4. Save to processed directory

    Parameters
    ----------
    subset : str
        One of 'FD001', 'FD002', 'FD003', 'FD004'.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        (train_df, test_df) — fully labelled DataFrames.
    """
    logger.info(f"\n{'='*55}")
    logger.info(f"  Processing subset: {subset}")
    logger.info(f"{'='*55}")

    # ── File Paths ─────────────────────────────────────
    train_path = os.path.join(RAW_DATA_DIR, f"train_{subset}.txt")
    test_path  = os.path.join(RAW_DATA_DIR, f"test_{subset}.txt")
    rul_path   = os.path.join(RAW_DATA_DIR, f"RUL_{subset}.txt")

    # ── Load Raw Files ─────────────────────────────────
    logger.info("Loading raw files ...")
    train_df = load_raw_file(train_path)
    test_df  = load_raw_file(test_path)

    # ── Compute / Load RUL ────────────────────────────
    logger.info("Computing RUL for training data ...")
    train_df = compute_rul(train_df, rul_cap=RUL_CAP)

    logger.info("Loading RUL ground truth for test data ...")
    test_df = load_rul_ground_truth(rul_path, test_df)

    # ── Data Quality Validation ───────────────────────
    logger.info("Running validation checks ...")
    validate_dataframe(train_df, f"train_{subset}")
    validate_dataframe(test_df,  f"test_{subset}")

    # ── Save Processed Files ──────────────────────────
    logger.info("Saving processed files ...")
    save_processed(train_df, f"train_{subset}.csv")
    save_processed(test_df,  f"test_{subset}.csv")

    # ── Print Summary ─────────────────────────────────
    print_summary(subset, train_df, test_df)

    return train_df, test_df


def run_ingestion() -> dict:
    """
    Run data ingestion for all four CMAPSS subsets.

    Returns
    -------
    dict
        {'FD001': (train_df, test_df), 'FD002': ..., ...}
    """
    logger.info("=" * 52)
    logger.info("  Predictive Maintenance -- Data Ingestion")
    logger.info("=" * 52)
    logger.info(f"Raw data directory : {RAW_DATA_DIR}")
    logger.info(f"Output directory   : {PROCESSED_DATA_DIR}")
    logger.info(f"RUL cap            : {RUL_CAP} cycles")

    results = {}
    for subset in SUBSETS:
        train_df, test_df = ingest_subset(subset)
        results[subset] = (train_df, test_df)

    logger.info("\n✅  Data ingestion complete for all subsets.")
    logger.info(f"    Processed files saved to: {PROCESSED_DATA_DIR}")
    return results


# ─────────────────────────────────────────────
# Entry Point
# ─────────────────────────────────────────────
if __name__ == "__main__":
    run_ingestion()
