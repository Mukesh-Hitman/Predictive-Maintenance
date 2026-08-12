"""
src/inference.py
-----------------
Phase 6 - Inference Module

Provides two inference modes:

  1. BATCH MODE (default)
     Loads the Phase-3 test snapshots (last observed cycle per engine),
     predicts RUL for all engines at once, ranks by urgency, and saves
     a CSV maintenance schedule.

  2. STREAMING SIMULATION MODE (--stream)
     Simulates a live sensor stream for a single engine by replaying
     its full test sequence cycle-by-cycle. At each cycle it:
       - applies the same preprocessing & feature engineering steps
       - predicts RUL with the trained model
       - prints a rolling health dashboard
     This demonstrates real-time capability without needing a live
     data source.

Usage:
    # Batch — predict RUL for all test engines:
    python src/inference.py

    # With specific model and subset:
    python src/inference.py --subset FD001 --model xgb

    # Streaming simulation for engine 42:
    python src/inference.py --stream --engine_id 42

Output (batch):
    reports/rul_predictions_FD001_xgb.csv
"""

import argparse
import os
import sys
import time
import warnings
warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

from config.config import (
    MODELS_DIR, PROCESSED_DATA_DIR, RAW_DATA_DIR, REPORTS_DIR,
    COLUMN_NAMES, SENSORS_TO_DROP, ROLLING_WINDOWS, RUL_CAP
)

NON_FEATURE_COLS = ["engine_id", "cycle", "RUL"]
MODEL_NAMES = {"xgb": "XGBoost", "rf": "Random Forest", "gb": "Gradient Boosting"}


# ─────────────────────────────────────────────
# Health Stage Classifier
# ─────────────────────────────────────────────

def health_stage(predicted_rul: float) -> dict:
    """
    Convert a RUL estimate into an actionable maintenance recommendation.

    Returns
    -------
    dict  {"stage": str, "action": str, "urgency": int (1=most urgent)}
    """
    if predicted_rul <= 25:
        return {"stage": "CRITICAL",  "action": "Inspect immediately — failure imminent",
                "urgency": 1, "symbol": "🔴"}
    if predicted_rul <= 50:
        return {"stage": "DEGRADED",  "action": "Schedule maintenance within 1 week",
                "urgency": 2, "symbol": "🟠"}
    if predicted_rul <= 90:
        return {"stage": "MODERATE",  "action": "Monitor closely — plan maintenance",
                "urgency": 3, "symbol": "🟡"}
    return {"stage": "HEALTHY",   "action": "Continue normal monitoring",
            "urgency": 4, "symbol": "🟢"}


# ─────────────────────────────────────────────
# Loaders
# ─────────────────────────────────────────────

def load_feature_snapshots(subset: str) -> pd.DataFrame:
    """Load Phase-3 feature snapshot (one row per engine — last observed cycle)."""
    path = os.path.join(PROCESSED_DATA_DIR, f"test_{subset}_features.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Feature file not found: {path}\n"
            "Run src/feature_engineering.py first."
        )
    return pd.read_csv(path)


def load_trained_model(model_name: str, subset: str):
    """Load a persisted Phase-4 estimator from disk."""
    if model_name not in MODEL_NAMES:
        raise ValueError(
            f"Unknown model '{model_name}'. Choose: {', '.join(MODEL_NAMES)}"
        )
    path = os.path.join(MODELS_DIR, f"{model_name}_{subset}.pkl")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Trained model not found: {path}\n"
            "Run src/train.py or src/train_rf_gb.py first."
        )
    return joblib.load(path)


def load_scaler(subset: str):
    """Load Phase-2 fitted MinMaxScaler."""
    path = os.path.join(MODELS_DIR, f"scaler_{subset}.pkl")
    return joblib.load(path)


# ─────────────────────────────────────────────
# Batch Inference
# ─────────────────────────────────────────────

def predict_rul(feature_df: pd.DataFrame, model) -> pd.DataFrame:
    """
    Predict RUL for all engines in feature_df and add maintenance recommendations.

    Parameters
    ----------
    feature_df : pd.DataFrame  Feature-engineered snapshot (one row per engine)
    model      : Trained estimator

    Returns
    -------
    pd.DataFrame  Sorted by predicted_rul ascending (most urgent first)
    """
    feature_cols = [c for c in feature_df.columns if c not in NON_FEATURE_COLS]
    raw_preds    = model.predict(feature_df[feature_cols])
    predictions  = np.clip(raw_preds, 0, None)  # RUL cannot be negative

    result = feature_df[["engine_id", "cycle"]].copy()
    result["predicted_rul"]  = predictions.round(1)
    result["health_stage"]   = result["predicted_rul"].apply(
                                    lambda r: health_stage(r)["stage"])
    result["action"]         = result["predicted_rul"].apply(
                                    lambda r: health_stage(r)["action"])
    result["urgency_rank"]   = result["predicted_rul"].apply(
                                    lambda r: health_stage(r)["urgency"])

    return result.sort_values("predicted_rul").reset_index(drop=True)


def run_batch_inference(subset: str = "FD001", model_name: str = "xgb") -> str:
    """
    Execute batch inference on the full test set and save results to CSV.

    Parameters
    ----------
    subset     : str  CMAPSS subset
    model_name : str  'xgb', 'rf', or 'gb'

    Returns
    -------
    str  Path to saved predictions CSV
    """
    print("\n" + "=" * 60)
    print(f"  BATCH INFERENCE — {MODEL_NAMES[model_name]} on {subset}")
    print("=" * 60)

    feature_df  = load_feature_snapshots(subset)
    model       = load_trained_model(model_name, subset)
    predictions = predict_rul(feature_df, model)

    os.makedirs(REPORTS_DIR, exist_ok=True)
    output_path = os.path.join(REPORTS_DIR,
                               f"rul_predictions_{subset}_{model_name}.csv")
    predictions.to_csv(output_path, index=False)

    # ── Summary Dashboard ─────────────────────────────────
    total = len(predictions)
    stage_counts = predictions["health_stage"].value_counts()

    print(f"\n  Engines evaluated : {total}")
    print(f"\n  Health Stage Summary:")
    for stage, sym in [("CRITICAL","🔴"),("DEGRADED","🟠"),
                        ("MODERATE","🟡"),("HEALTHY","🟢")]:
        count = stage_counts.get(stage, 0)
        bar   = "#" * count
        print(f"    {sym} {stage:<10} {count:>3} engines  {bar}")

    print(f"\n  Top 10 Most Urgent Engines:")
    print(f"  {'Engine':>8} {'Last Cycle':>11} {'Pred RUL':>10} {'Stage':<12} Action")
    print("  " + "-" * 70)
    for _, row in predictions.head(10).iterrows():
        sym = health_stage(row["predicted_rul"])["symbol"]
        print(f"  {int(row['engine_id']):>8} {int(row['cycle']):>11} "
              f"{row['predicted_rul']:>10.1f} "
              f"{sym} {row['health_stage']:<10} {row['action']}")

    print(f"\n  Full results saved: reports/{os.path.basename(output_path)}")
    return output_path


# ─────────────────────────────────────────────
# Streaming Simulation Mode
# ─────────────────────────────────────────────

def _build_rolling_features(group_df: pd.DataFrame,
                             sensor_cols: list[str]) -> pd.DataFrame:
    """Apply rolling feature engineering to a single-engine sequence."""
    df = group_df.copy().sort_values("cycle").reset_index(drop=True)

    new_cols = {}
    for w in ROLLING_WINDOWS:
        for s in sensor_cols:
            rolled = df[s].rolling(w, min_periods=1)
            new_cols[f"{s}_rollmean_{w}"] = rolled.mean()
            new_cols[f"{s}_rollstd_{w}"]  = rolled.std(ddof=0)
            new_cols[f"{s}_rollmin_{w}"]  = rolled.min()
            new_cols[f"{s}_rollmax_{w}"]  = rolled.max()

    for span in [10, 20]:
        for s in sensor_cols:
            new_cols[f"{s}_ema_{span}"] = df[s].ewm(span=span, adjust=False).mean()

    for lag in [1, 2]:
        for s in sensor_cols:
            new_cols[f"{s}_lag{lag}"] = df[s].shift(lag)

    for s in sensor_cols:
        new_cols[f"{s}_diff1"]   = df[s].diff(1)
        new_cols[f"{s}_cummean"] = df[s].expanding().mean()

    feat_df = pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)
    feat_df = feat_df.ffill().bfill().fillna(0.0)
    return feat_df


def run_streaming_simulation(subset: str = "FD001",
                              model_name: str = "xgb",
                              engine_id: int = 1,
                              delay_secs: float = 0.05) -> None:
    """
    Simulate real-time RUL prediction by replaying a single engine's sensor stream.

    At each cycle the function:
      1. Appends the new sensor snapshot to the engine's history
      2. Computes rolling features on the full accumulated history
      3. Runs the model on the latest cycle's feature row
      4. Prints a live dashboard update

    Parameters
    ----------
    subset      : str
    model_name  : str
    engine_id   : int  Engine to simulate (from raw test file)
    delay_secs  : float  Sleep between cycles to simulate real-time flow
    """
    print("\n" + "=" * 60)
    print(f"  STREAMING SIMULATION — Engine {engine_id} | "
          f"{MODEL_NAMES[model_name]} | {subset}")
    print("=" * 60)

    # Load raw test data (full sequences)
    raw_path = os.path.join(RAW_DATA_DIR, f"test_{subset}.txt")
    raw_df   = pd.read_csv(raw_path, sep=r"\s+", header=None,
                            engine="python")
    raw_df.dropna(axis=1, how="all", inplace=True)
    raw_df.columns = COLUMN_NAMES

    eng_df = raw_df[raw_df["engine_id"] == engine_id].copy()
    if eng_df.empty:
        print(f"  Engine {engine_id} not found in {subset} test data.")
        return

    # Drop low-variance sensors and apply scaler
    scaler        = load_scaler(subset)
    existing_drop = [c for c in SENSORS_TO_DROP if c in eng_df.columns]
    eng_df        = eng_df.drop(columns=existing_drop)
    non_sensor    = ["engine_id", "cycle",
                     "op_setting_1", "op_setting_2", "op_setting_3"]
    sensor_cols   = [c for c in eng_df.columns if c not in non_sensor]

    scaler_cols = (scaler.feature_names_in_
                   if hasattr(scaler, "feature_names_in_") else sensor_cols)
    eng_df[scaler_cols] = scaler.transform(eng_df[scaler_cols])

    model       = load_trained_model(model_name, subset)
    history     = []
    total_cycles = len(eng_df)

    print(f"\n  Replaying {total_cycles} cycles ...")
    print(f"\n  {'Cycle':>6}  {'Pred RUL':>9}  {'Stage':>10}  Action")
    print("  " + "-" * 65)

    for _, row in eng_df.sort_values("cycle").iterrows():
        history.append(row)
        history_df  = pd.DataFrame(history)
        feat_df     = _build_rolling_features(history_df, sensor_cols)
        last_row    = feat_df.iloc[[-1]]

        # Align columns with training feature set (drop engine_id, cycle)
        feat_cols = [c for c in last_row.columns
                     if c not in NON_FEATURE_COLS]

        # Filter to only columns the model knows
        if hasattr(model, "feature_names_in_"):
            model_cols = [c for c in model.feature_names_in_
                          if c in feat_cols]
            X = last_row[model_cols]
        else:
            X = last_row[feat_cols]

        pred_rul = float(np.clip(model.predict(X)[0], 0, None))
        hs       = health_stage(pred_rul)
        cycle    = int(row["cycle"])

        # Rolling bar for RUL
        bar_len = min(int(pred_rul / 3), 40)
        bar     = "#" * bar_len

        print(f"  {cycle:>6}  {pred_rul:>9.1f}  "
              f"{hs['symbol']} {hs['stage']:<9}  {hs['action']}")

        if delay_secs > 0:
            time.sleep(delay_secs)

    print("\n  Streaming simulation complete.")
    print(f"  Final predicted RUL: {pred_rul:.1f} cycles")


# ─────────────────────────────────────────────
# Entry Point
# ─────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Predict engine Remaining Useful Life."
    )
    parser.add_argument("--subset",    default="FD001",
                        choices=["FD001", "FD002", "FD003", "FD004"])
    parser.add_argument("--model",     default="xgb",
                        choices=list(MODEL_NAMES.keys()))
    parser.add_argument("--stream",    action="store_true",
                        help="Run streaming simulation instead of batch inference")
    parser.add_argument("--engine_id", type=int, default=1,
                        help="Engine ID to simulate (streaming mode only)")
    parser.add_argument("--delay",     type=float, default=0.02,
                        help="Seconds between cycles in streaming mode")
    args = parser.parse_args()

    if args.stream:
        run_streaming_simulation(args.subset, args.model,
                                 args.engine_id, args.delay)
    else:
        run_batch_inference(args.subset, args.model)
