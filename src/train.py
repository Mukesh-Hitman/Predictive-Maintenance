"""
src/train.py
-------------
Phase 4 - Model Training Module

Trains three regression models to predict Remaining Useful Life (RUL):
  1. XGBoost Regressor               — gradient-boosted trees (hist method, primary model)
  2. Random Forest                   — parallel ensemble of decision trees
  3. HistGradientBoostingRegressor   — histogram-based GB, 10-50x faster than classic GB

Pipeline:
  - Engine-aware TimeSeriesSplit cross-validation (no data leakage)
  - RandomizedSearchCV hyperparameter tuning per model
  - CV metrics logged per fold: RMSE, MAE, R²
  - Best models saved to models/ with joblib
  - Training summary report written to reports/

Engine-aware splitting strategy:
  Standard TimeSeriesSplit on row indices would split mid-engine,
  causing leakage. Instead we split on sorted engine IDs so that
  training always uses earlier engines and validation uses later ones.

Usage:
    python src/train.py

Output:
    models/xgb_FD001.pkl
    models/rf_FD001.pkl
    models/gb_FD001.pkl
    reports/training_results.txt
"""

import os
import sys
import time
import logging
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.model_selection import TimeSeriesSplit, RandomizedSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from xgboost import XGBRegressor

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

from config.config import (
    PROCESSED_DATA_DIR,
    MODELS_DIR,
    REPORTS_DIR,
    RANDOM_SEED,
    N_CV_SPLITS,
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

# Columns that are NOT model features
NON_FEATURE_COLS = ["engine_id", "cycle", "RUL"]

# Primary training subset (simplest — 1 condition, 1 fault mode)
PRIMARY_SUBSET = "FD001"

# Number of RandomizedSearchCV iterations per model (can be overridden per model)
N_ITER_SEARCH = 10

# Optional comma-separated model names to run, e.g. ``TRAIN_MODELS=rf,gb``.
# This lets an interrupted long-running experiment resume without retraining
# models that were already persisted.
REQUESTED_MODELS = {
    name.strip().lower()
    for name in os.environ.get("TRAIN_MODELS", "xgb,rf,gb").split(",")
    if name.strip()
}


# ─────────────────────────────────────────────
# Hyperparameter Search Spaces
# ─────────────────────────────────────────────

XGB_PARAM_DIST = {
    "n_estimators"      : [100, 200, 300],
    "max_depth"         : [3, 4, 5, 6],
    "learning_rate"     : [0.05, 0.1, 0.15, 0.2],
    "subsample"         : [0.7, 0.8, 0.9],
    "colsample_bytree"  : [0.6, 0.7, 0.8],
    "min_child_weight"  : [1, 3, 5],
    "reg_alpha"         : [0, 0.1],
    "reg_lambda"        : [1.0, 1.5],
}

RF_PARAM_DIST = {
    "n_estimators"      : [60, 100, 120],
    "max_depth"         : [10, 15, 20],
    "min_samples_split" : [5, 10],
    "min_samples_leaf"  : [2, 4, 6],
    "max_features"      : ["sqrt", "log2"],
    "max_samples"       : [0.7, 0.8],
    "bootstrap"         : [True],
}

GB_PARAM_DIST = {
    "max_iter"          : [100, 150, 200],
    "max_depth"         : [3, 4, 5],
    "learning_rate"     : [0.05, 0.1, 0.15, 0.2],
    "min_samples_leaf"  : [10, 20, 30],
    "l2_regularization" : [0.0, 0.1, 0.5],
    "max_bins"          : [64, 128],
}


# ─────────────────────────────────────────────
# Data Loading
# ─────────────────────────────────────────────

def load_features(subset: str, split: str) -> pd.DataFrame:
    """
    Load Phase-3 feature-engineered CSV.

    Parameters
    ----------
    subset : str   e.g. 'FD001'
    split  : str   'train' or 'test'
    """
    path = os.path.join(PROCESSED_DATA_DIR, f"{split}_{subset}_features.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Feature file not found: {path}\n"
            "Run src/feature_engineering.py first."
        )
    df = pd.read_csv(path)
    logger.info(f"  Loaded {split}_{subset}_features.csv — shape: {df.shape}")
    return df


def get_feature_cols(df: pd.DataFrame) -> list[str]:
    """Return model input feature columns (exclude identifiers and target)."""
    return [c for c in df.columns if c not in NON_FEATURE_COLS]


def prepare_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """
    Split DataFrame into feature matrix X and target vector y.

    Parameters
    ----------
    df : pd.DataFrame  Feature-engineered DataFrame with 'RUL' column.

    Returns
    -------
    tuple[pd.DataFrame, pd.Series]  (X, y)
    """
    feature_cols = get_feature_cols(df)
    X = df[feature_cols]
    y = df["RUL"]
    return X, y


# ─────────────────────────────────────────────
# Engine-Aware TimeSeriesSplit
# ─────────────────────────────────────────────

def engine_time_series_splits(
    df: pd.DataFrame,
    n_splits: int = N_CV_SPLITS,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Generate train/validation index splits that respect engine boundaries.

    Standard TimeSeriesSplit on rows can split an engine's sequence mid-way,
    creating leakage. This function splits on unique sorted engine IDs instead:
      - Fold k trains on engines in the first k/(k+1) fraction
      - Fold k validates on engines in the remaining 1/(k+1) fraction

    This ensures:
      * No engine appears in both train and validation
      * Temporal ordering is preserved (earlier engines train first)
      * Validation always simulates predicting on unseen machines

    Parameters
    ----------
    df       : pd.DataFrame  Must contain 'engine_id' column.
    n_splits : int

    Returns
    -------
    list of (train_indices, val_indices) tuples (row-level numpy arrays)
    """
    engines = np.sort(df["engine_id"].unique())
    tss = TimeSeriesSplit(n_splits=n_splits)

    splits = []
    for train_eng_idx, val_eng_idx in tss.split(engines):
        train_engines = engines[train_eng_idx]
        val_engines   = engines[val_eng_idx]

        train_rows = df.index[df["engine_id"].isin(train_engines)].to_numpy()
        val_rows   = df.index[df["engine_id"].isin(val_engines)].to_numpy()

        splits.append((train_rows, val_rows))

    return splits


# ─────────────────────────────────────────────
# Metrics
# ─────────────────────────────────────────────

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """
    Compute RMSE, MAE, and R² regression metrics.

    Parameters
    ----------
    y_true : array-like  Ground-truth RUL values.
    y_pred : array-like  Predicted RUL values.

    Returns
    -------
    dict  {"RMSE": float, "MAE": float, "R2": float}
    """
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae  = mean_absolute_error(y_true, y_pred)
    r2   = r2_score(y_true, y_pred)
    return {"RMSE": rmse, "MAE": mae, "R2": r2}


def log_metrics(metrics: dict, label: str = "") -> None:
    """Log metrics with optional label."""
    prefix = f"[{label}] " if label else ""
    logger.info(
        f"  {prefix}RMSE={metrics['RMSE']:.4f}  "
        f"MAE={metrics['MAE']:.4f}  R²={metrics['R2']:.4f}"
    )


# ─────────────────────────────────────────────
# Cross-Validation
# ─────────────────────────────────────────────

def cross_validate_model(
    model,
    train_df: pd.DataFrame,
    n_splits: int = N_CV_SPLITS,
    model_name: str = "",
) -> dict:
    """
    Run engine-aware time series cross-validation for a model.

    Parameters
    ----------
    model     : sklearn/xgb estimator (already tuned or default)
    train_df  : pd.DataFrame  Feature-engineered training data
    n_splits  : int
    model_name: str  For logging

    Returns
    -------
    dict  {"fold_metrics": list[dict], "mean_rmse": float, "mean_mae": float, "mean_r2": float}
    """
    splits = engine_time_series_splits(train_df, n_splits=n_splits)
    X, y   = prepare_xy(train_df)

    fold_metrics = []
    logger.info(f"  Running {n_splits}-fold engine-aware CV for {model_name} ...")

    for fold, (train_idx, val_idx) in enumerate(splits, 1):
        X_tr, y_tr = X.iloc[train_idx], y.iloc[train_idx]
        X_val, y_val = X.iloc[val_idx], y.iloc[val_idx]

        model.fit(X_tr, y_tr)
        y_pred = model.predict(X_val)
        metrics = compute_metrics(y_val.values, y_pred)
        fold_metrics.append(metrics)
        log_metrics(metrics, label=f"Fold {fold}")

    mean_rmse = np.mean([m["RMSE"] for m in fold_metrics])
    mean_mae  = np.mean([m["MAE"]  for m in fold_metrics])
    mean_r2   = np.mean([m["R2"]   for m in fold_metrics])

    logger.info(
        f"  CV Summary: mean RMSE={mean_rmse:.4f}  "
        f"MAE={mean_mae:.4f}  R²={mean_r2:.4f}"
    )

    return {
        "fold_metrics" : fold_metrics,
        "mean_rmse"    : mean_rmse,
        "mean_mae"     : mean_mae,
        "mean_r2"      : mean_r2,
    }


# ─────────────────────────────────────────────
# Hyperparameter Tuning
# ─────────────────────────────────────────────

def tune_model(
    model,
    param_dist: dict,
    train_df: pd.DataFrame,
    model_name: str = "",
    n_iter: int = N_ITER_SEARCH,
    search_n_jobs: int = -1,
) -> tuple:
    """
    RandomizedSearchCV hyperparameter tuning with engine-aware CV splits.

    Uses sklearn's RandomizedSearchCV with a custom cv splitter built
    from engine_time_series_splits to ensure no engine leakage.

    Parameters
    ----------
    model      : Base estimator
    param_dist : dict  Hyperparameter distributions
    train_df   : pd.DataFrame
    model_name : str
    n_iter     : int  Number of random parameter combinations to try
    search_n_jobs : int  Parallelism for search cross-validation

    Returns
    -------
    tuple  (best_estimator, best_params, best_score)
    """
    logger.info(f"\n  Tuning {model_name} — {n_iter} random parameter combinations ...")
    t0 = time.time()

    X, y = prepare_xy(train_df)

    # Build cv splits as list of (train_idx, val_idx) index arrays
    # RandomizedSearchCV accepts a list of (train, test) pairs
    splits = engine_time_series_splits(train_df, n_splits=N_CV_SPLITS)
    cv_splits = [(tr, val) for tr, val in splits]

    search = RandomizedSearchCV(
        estimator  = model,
        param_distributions = param_dist,
        n_iter     = n_iter,
        cv         = cv_splits,
        scoring    = "neg_root_mean_squared_error",
        n_jobs     = search_n_jobs,
        random_state = RANDOM_SEED,
        verbose    = 1,
        refit      = True,
    )

    search.fit(X, y)

    elapsed = time.time() - t0
    best_rmse = -search.best_score_

    logger.info(f"  Tuning complete in {elapsed:.1f}s")
    logger.info(f"  Best CV RMSE : {best_rmse:.4f}")
    logger.info(f"  Best params  : {search.best_params_}")

    return search.best_estimator_, search.best_params_, best_rmse


# ─────────────────────────────────────────────
# Save / Load Models
# ─────────────────────────────────────────────

def save_model(model, name: str, subset: str) -> str:
    """
    Persist a trained model to disk.

    Parameters
    ----------
    model  : Trained estimator
    name   : Model short name e.g. 'xgb', 'rf', 'gb'
    subset : e.g. 'FD001'

    Returns
    -------
    str  Path to saved file.
    """
    os.makedirs(MODELS_DIR, exist_ok=True)
    path = os.path.join(MODELS_DIR, f"{name}_{subset}.pkl")
    joblib.dump(model, path)
    logger.info(f"  Model saved -> {path}")
    return path


def load_model(name: str, subset: str):
    """Load a trained model from disk."""
    path = os.path.join(MODELS_DIR, f"{name}_{subset}.pkl")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model not found: {path}")
    return joblib.load(path)


# ─────────────────────────────────────────────
# Training Report
# ─────────────────────────────────────────────

def write_training_report(results: dict, subset: str) -> str:
    """
    Write a plain-text training results report.

    Parameters
    ----------
    results : dict  {model_name: {best_params, cv_results, test_metrics}}
    subset  : str

    Returns
    -------
    str  Path to report file.
    """
    os.makedirs(REPORTS_DIR, exist_ok=True)
    path = os.path.join(REPORTS_DIR, "training_results.txt")

    lines = []
    lines.append("=" * 60)
    lines.append("  PREDICTIVE MAINTENANCE — TRAINING RESULTS")
    lines.append(f"  Subset: {subset}  |  Random Seed: {RANDOM_SEED}")
    lines.append("=" * 60)

    for model_name, res in results.items():
        lines.append(f"\n{'─'*60}")
        lines.append(f"  MODEL: {model_name}")
        lines.append(f"{'─'*60}")

        cv = res["cv_results"]
        lines.append(f"  CV ({N_CV_SPLITS}-fold engine-aware TimeSeriesSplit):")
        lines.append(f"    Mean RMSE : {cv['mean_rmse']:.4f}")
        lines.append(f"    Mean MAE  : {cv['mean_mae']:.4f}")
        lines.append(f"    Mean R²   : {cv['mean_r2']:.4f}")

        lines.append(f"\n  Best Hyperparameters (RandomizedSearchCV):")
        for k, v in res["best_params"].items():
            lines.append(f"    {k:<25} = {v}")

        lines.append(f"\n  Hold-out Test Set Metrics (FD001):")
        tm = res["test_metrics"]
        lines.append(f"    RMSE : {tm['RMSE']:.4f}")
        lines.append(f"    MAE  : {tm['MAE']:.4f}")
        lines.append(f"    R²   : {tm['R2']:.4f}")

    lines.append(f"\n{'='*60}")
    lines.append("  BEST MODEL COMPARISON (Test RMSE, lower is better)")
    lines.append(f"{'─'*60}")
    best_name = min(results, key=lambda k: results[k]["test_metrics"]["RMSE"])
    for name, res in sorted(results.items(),
                            key=lambda x: x[1]["test_metrics"]["RMSE"]):
        marker = "  <<< BEST" if name == best_name else ""
        lines.append(
            f"  {name:<25} RMSE={res['test_metrics']['RMSE']:.4f}"
            f"  MAE={res['test_metrics']['MAE']:.4f}"
            f"  R²={res['test_metrics']['R2']:.4f}{marker}"
        )
    lines.append("=" * 60)

    report_text = "\n".join(lines)
    with open(path, "w", encoding="utf-8") as f:
        f.write(report_text)

    print("\n" + report_text)
    logger.info(f"\n  Training report saved -> {path}")
    return path


# ─────────────────────────────────────────────
# Main Training Pipeline
# ─────────────────────────────────────────────

def train_all_models(subset: str = PRIMARY_SUBSET) -> dict:
    """
    Full training pipeline for all three models on a given subset.

    Steps per model:
      1. RandomizedSearchCV to find best hyperparameters
      2. Engine-aware TimeSeriesSplit cross-validation with best model
      3. Final refit on full training set
      4. Evaluate on hold-out test set
      5. Save model to disk

    Parameters
    ----------
    subset : str  CMAPSS subset to train on (default: FD001)

    Returns
    -------
    dict  {model_name: {model, best_params, cv_results, test_metrics}}
    """
    logger.info("=" * 55)
    logger.info("  Predictive Maintenance -- Model Training")
    logger.info(f"  Subset: {subset}")
    logger.info("=" * 55)

    # ── Load Data ───────────────────────────────────────
    logger.info("\nLoading feature-engineered data ...")
    train_df = load_features(subset, "train")
    test_df  = load_features(subset, "test")

    X_train, y_train = prepare_xy(train_df)
    X_test,  y_test  = prepare_xy(test_df)

    logger.info(f"  Train: {X_train.shape}  |  Test: {X_test.shape}")
    logger.info(f"  Feature columns: {X_train.shape[1]}")

    # ── Model Definitions ────────────────────────────────
    models_config = [
        {
            "name"        : "XGBoost",
            "short"       : "xgb",
            "model"       : XGBRegressor(
                                random_state = RANDOM_SEED,
                                n_jobs       = -1,
                                verbosity    = 0,
                                tree_method  = "hist",
                            ),
            "param_dist"  : XGB_PARAM_DIST,
            "n_iter"      : 10,
            "search_n_jobs": -1,
        },
        {
            "name"       : "RandomForest",
            "short"      : "rf",
            "model"      : RandomForestRegressor(
                               random_state = RANDOM_SEED,
                               n_jobs       = -1,
                           ),
            "param_dist" : RF_PARAM_DIST,
            "n_iter"     : 10,
            "search_n_jobs": 1,
        },
        {
            "name"        : "GradientBoosting",
            "short"       : "gb",
            "model"       : HistGradientBoostingRegressor(
                                random_state  = RANDOM_SEED,
                                early_stopping = False,
                            ),
            "param_dist"  : GB_PARAM_DIST,
            "n_iter"      : 10,
            "search_n_jobs": -1,
        },
    ]

    results = {}

    for cfg in models_config:
        name  = cfg["name"]
        short = cfg["short"]
        if short not in REQUESTED_MODELS:
            logger.info(f"\n  Skipping {name} (not selected in TRAIN_MODELS).")
            continue
        logger.info(f"\n{'*'*55}")
        logger.info(f"  TRAINING: {name}")
        logger.info(f"{'*'*55}")

        # ── Step 1: Hyperparameter Tuning ──────────────
        best_model, best_params, best_cv_rmse = tune_model(
            model         = cfg["model"],
            param_dist    = cfg["param_dist"],
            train_df      = train_df,
            model_name    = name,
            n_iter        = cfg.get("n_iter", N_ITER_SEARCH),
            search_n_jobs = cfg.get("search_n_jobs", -1),
        )

        # ── Step 2: Cross-Validation with Best Model ───
        logger.info(f"\n  Re-running full CV with best {name} params ...")
        cv_results = cross_validate_model(
            model      = best_model,
            train_df   = train_df,
            n_splits   = N_CV_SPLITS,
            model_name = name,
        )

        # ── Step 3: Final Refit on Full Training Set ───
        logger.info(f"\n  Final refit on full training set ...")
        t0 = time.time()
        best_model.fit(X_train, y_train)
        logger.info(f"  Refit done in {time.time()-t0:.1f}s")

        # ── Step 4: Test Set Evaluation ────────────────
        y_pred_test = best_model.predict(X_test)
        test_metrics = compute_metrics(y_test.values, y_pred_test)
        log_metrics(test_metrics, label=f"{name} Test")

        # ── Step 5: Save Model ─────────────────────────
        save_model(best_model, short, subset)

        results[name] = {
            "model"        : best_model,
            "best_params"  : best_params,
            "cv_results"   : cv_results,
            "test_metrics" : test_metrics,
            "test_preds"   : y_pred_test,
            "test_true"    : y_test.values,
        }

    # ── Write Report ────────────────────────────────────
    write_training_report(results, subset)

    logger.info("\n  All models trained and saved.")
    return results


# ─────────────────────────────────────────────
# Entry Point
# ─────────────────────────────────────────────
if __name__ == "__main__":
    np.random.seed(RANDOM_SEED)
    train_all_models(subset=PRIMARY_SUBSET)
