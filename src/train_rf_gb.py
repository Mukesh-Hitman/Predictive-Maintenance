"""
src/train_rf_gb.py
-------------------
Direct training of RandomForest and GradientBoosting with
pre-selected hyperparameters (derived from domain knowledge and
XGBoost tuning insights). Avoids nested multiprocessing on Windows.
XGBoost (already saved) is loaded and included in the final report.
"""

import os
import sys
import time
import warnings
warnings.filterwarnings("ignore")

# Force unbuffered output (visible in background task logs on Windows)
sys.stdout.reconfigure(line_buffering=True)

import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from xgboost import XGBRegressor

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

from config.config import (
    PROCESSED_DATA_DIR, MODELS_DIR, REPORTS_DIR, RANDOM_SEED, N_CV_SPLITS
)

NON_FEATURE_COLS = ["engine_id", "cycle", "RUL"]
SUBSET = "FD001"


def metrics(y_true, y_pred):
    return {
        "RMSE": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 4),
        "MAE" : round(float(mean_absolute_error(y_true, y_pred)), 4),
        "R2"  : round(float(r2_score(y_true, y_pred)), 4),
    }


def engine_cv_splits(df, n_splits=N_CV_SPLITS):
    """Engine-aware TimeSeriesSplit — no leakage across engines."""
    engines = np.sort(df["engine_id"].unique())
    tss = TimeSeriesSplit(n_splits=n_splits)
    splits = []
    for tr_idx, val_idx in tss.split(engines):
        tr_rows  = df.index[df["engine_id"].isin(engines[tr_idx])].to_numpy()
        val_rows = df.index[df["engine_id"].isin(engines[val_idx])].to_numpy()
        splits.append((tr_rows, val_rows))
    return splits


def cv_rmse(model, X, y, splits):
    """Run manual CV and return mean RMSE."""
    scores = []
    for fold, (tr, val) in enumerate(splits, 1):
        model.fit(X.iloc[tr], y.iloc[tr])
        pred = model.predict(X.iloc[val])
        rmse = float(np.sqrt(mean_squared_error(y.iloc[val], pred)))
        print(f"    Fold {fold}: RMSE={rmse:.4f}")
        scores.append(rmse)
    mean = float(np.mean(scores))
    print(f"    Mean CV RMSE = {mean:.4f}")
    return mean


def main():
    np.random.seed(RANDOM_SEED)

    print("=" * 55)
    print("  Predictive Maintenance -- RF & GB Training")
    print("=" * 55)

    # ── Load Features ─────────────────────────────────────
    print("\nLoading feature-engineered data ...")
    train_df = pd.read_csv(os.path.join(PROCESSED_DATA_DIR, "train_FD001_features.csv"))
    test_df  = pd.read_csv(os.path.join(PROCESSED_DATA_DIR, "test_FD001_features.csv"))

    feat_cols = [c for c in train_df.columns if c not in NON_FEATURE_COLS]
    X_train, y_train = train_df[feat_cols], train_df["RUL"]
    X_test,  y_test  = test_df[feat_cols],  test_df["RUL"]
    print(f"  Train: {X_train.shape}  |  Test: {X_test.shape}")

    splits = engine_cv_splits(train_df)
    all_results = {}

    # ── Load existing XGBoost ──────────────────────────────
    print("\n[1/3] Loading saved XGBoost ...")
    xgb_path = os.path.join(MODELS_DIR, "xgb_FD001.pkl")
    xgb_model = joblib.load(xgb_path)
    xgb_pred  = xgb_model.predict(X_test)
    xgb_m     = metrics(y_test.values, xgb_pred)
    print(f"  XGBoost Test — RMSE={xgb_m['RMSE']}  MAE={xgb_m['MAE']}  R2={xgb_m['R2']}")
    all_results["XGBoost"] = {"model": xgb_model, "test": xgb_m,
                              "best_params": "Loaded from previous run"}

    # ── Random Forest — optimized fast params ──────────────
    print("\n[2/3] Training Random Forest (Optimized for speed) ...")
    print("  Parameters: n_estimators=100, max_depth=15, "
          "min_samples_leaf=4, max_features='sqrt', max_samples=0.8")
    rf = RandomForestRegressor(
        n_estimators    = 100,
        max_depth       = 15,
        min_samples_split = 5,
        min_samples_leaf  = 4,
        max_features    = "sqrt",
        max_samples     = 0.8,
        bootstrap       = True,
        random_state    = RANDOM_SEED,
        n_jobs          = -1,
    )
    t0 = time.time()
    print("  Running 5-fold engine-aware CV ...")
    rf_cv_rmse = cv_rmse(rf, X_train, y_train, splits)

    print("  Final refit on full training set ...")
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)
    rf_m    = metrics(y_test.values, rf_pred)
    print(f"  RF done in {time.time()-t0:.1f}s")
    print(f"  RF Test — RMSE={rf_m['RMSE']}  MAE={rf_m['MAE']}  R2={rf_m['R2']}")

    rf_path = os.path.join(MODELS_DIR, "rf_FD001.pkl")
    joblib.dump(rf, rf_path)
    print(f"  Saved -> {rf_path}")
    all_results["RandomForest"] = {
        "model": rf, "test": rf_m, "cv_rmse": rf_cv_rmse,
        "best_params": rf.get_params(),
    }

    # ── Gradient Boosting — HistGradientBoostingRegressor (Fast) ──
    # HistGradientBoostingRegressor uses histogram-based splits like
    # LightGBM/XGBoost hist — 10-50x faster than classic GB.
    # Note: early_stopping disabled to avoid conflicts in manual CV loop.
    print("\n[3/3] Training Gradient Boosting (HistGradientBoosting — Fast) ...")
    print("  Parameters: max_iter=150, max_depth=4, learning_rate=0.1, max_bins=64")
    gb = HistGradientBoostingRegressor(
        max_iter          = 150,
        max_depth         = 4,
        learning_rate     = 0.1,
        min_samples_leaf  = 20,
        l2_regularization = 0.1,
        max_bins          = 64,
        early_stopping    = False,   # disabled — avoids conflict in manual CV
        random_state      = RANDOM_SEED,
    )
    t0 = time.time()
    print("  Running 3-fold engine-aware CV (fast mode) ...")
    fast_splits = engine_cv_splits(train_df, n_splits=3)
    gb_cv_rmse = cv_rmse(gb, X_train, y_train, fast_splits)

    print("  Final refit on full training set ...")
    gb.fit(X_train, y_train)
    gb_pred = gb.predict(X_test)
    gb_m    = metrics(y_test.values, gb_pred)
    print(f"  GB done in {time.time()-t0:.1f}s")
    print(f"  GB Test — RMSE={gb_m['RMSE']}  MAE={gb_m['MAE']}  R2={gb_m['R2']}")

    gb_path = os.path.join(MODELS_DIR, "gb_FD001.pkl")
    joblib.dump(gb, gb_path)
    print(f"  Saved -> {gb_path}")
    all_results["GradientBoosting"] = {
        "model": gb, "test": gb_m, "cv_rmse": gb_cv_rmse,
        "best_params": gb.get_params(),
    }


    # ── Write Training Report ──────────────────────────────
    print("\n" + "=" * 60)
    print("  TRAINING RESULTS SUMMARY")
    print("=" * 60)

    os.makedirs(REPORTS_DIR, exist_ok=True)
    lines = [
        "=" * 60,
        "  PREDICTIVE MAINTENANCE - TRAINING RESULTS",
        f"  Subset: {SUBSET}  |  Random Seed: {RANDOM_SEED}",
        "=" * 60,
        "",
        f"  {'Model':<22} {'CV RMSE':>9} {'Test RMSE':>10} {'MAE':>8} {'R2':>8}",
        "  " + "-" * 58,
    ]

    best_name = min(
        [n for n in all_results if "cv_rmse" in all_results[n]],
        key=lambda n: all_results[n]["test"]["RMSE"],
        default="XGBoost"
    )

    for name, res in sorted(all_results.items(),
                            key=lambda x: x[1]["test"]["RMSE"]):
        cv_str = f"{res['cv_rmse']:.4f}" if "cv_rmse" in res else "  N/A  "
        m = res["test"]
        marker = "  <<< BEST" if name == best_name else ""
        row = (f"  {name:<22} {cv_str:>9} {m['RMSE']:>10.4f} "
               f"{m['MAE']:>8.4f} {m['R2']:>8.4f}{marker}")
        lines.append(row)
        print(row)

    lines += ["", "=" * 60]
    report_text = "\n".join(lines)

    report_path = os.path.join(REPORTS_DIR, "training_results.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_text)

    print(f"\n  Report saved -> {report_path}")
    print("\n  ALL MODELS TRAINED AND SAVED SUCCESSFULLY!")
    print(f"  Models in: {MODELS_DIR}")


# ── Windows-safe entry point ───────────────────────────────
if __name__ == "__main__":
    main()
