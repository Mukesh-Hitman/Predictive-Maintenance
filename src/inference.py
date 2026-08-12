"""Run Remaining Useful Life inference for the latest cycle of each engine.

Usage:
    python src/inference.py
    python src/inference.py --subset FD001 --model xgb

The default command uses the feature-engineered test snapshots produced in
Phase 3.  These snapshots have the same 325 input columns as the model and
are appropriate for a reproducible end-to-end demonstration.
"""

import argparse
import os
import sys

import joblib
import numpy as np
import pandas as pd

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

from config.config import MODELS_DIR, PROCESSED_DATA_DIR, REPORTS_DIR

NON_FEATURE_COLS = ["engine_id", "cycle", "RUL"]
MODEL_NAMES = {"xgb": "XGBoost", "rf": "Random Forest", "gb": "Gradient Boosting"}


def health_stage(predicted_rul: float) -> str:
    """Convert a RUL estimate to an actionable maintenance stage."""
    if predicted_rul <= 25:
        return "Critical - inspect immediately"
    if predicted_rul <= 50:
        return "Degraded - schedule maintenance"
    if predicted_rul <= 90:
        return "Moderate - monitor closely"
    return "Healthy - continue monitoring"


def load_feature_snapshots(subset: str) -> pd.DataFrame:
    """Load one latest-cycle feature row per engine from Phase 3 output."""
    path = os.path.join(PROCESSED_DATA_DIR, f"test_{subset}_features.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Feature file not found: {path}. Run feature engineering first.")
    return pd.read_csv(path)


def load_trained_model(model_name: str, subset: str):
    """Load a persisted Phase 4 estimator."""
    if model_name not in MODEL_NAMES:
        raise ValueError(f"Unknown model '{model_name}'. Choose one of: {', '.join(MODEL_NAMES)}")
    path = os.path.join(MODELS_DIR, f"{model_name}_{subset}.pkl")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Trained model not found: {path}. Complete Phase 4 first.")
    return joblib.load(path)


def predict_rul(feature_df: pd.DataFrame, model) -> pd.DataFrame:
    """Predict RUL and add an operational maintenance recommendation."""
    feature_cols = [col for col in feature_df.columns if col not in NON_FEATURE_COLS]
    predictions = np.clip(model.predict(feature_df[feature_cols]), 0, None)

    result = feature_df[["engine_id", "cycle"]].copy()
    result["predicted_rul"] = predictions.round(2)
    result["maintenance_recommendation"] = result["predicted_rul"].map(health_stage)
    return result.sort_values("predicted_rul").reset_index(drop=True)


def run_inference(subset: str = "FD001", model_name: str = "xgb") -> str:
    """Execute inference and save a CSV ranked from most to least urgent."""
    feature_df = load_feature_snapshots(subset)
    model = load_trained_model(model_name, subset)
    predictions = predict_rul(feature_df, model)

    os.makedirs(REPORTS_DIR, exist_ok=True)
    output_path = os.path.join(REPORTS_DIR, f"rul_predictions_{subset}_{model_name}.csv")
    predictions.to_csv(output_path, index=False)

    print(f"{MODEL_NAMES[model_name]} inference complete for {len(predictions)} engines.")
    # Print a relative path so Windows consoles with a legacy code page do
    # not fail on non-ASCII characters in the absolute workspace path.
    print(f"Saved predictions: reports/{os.path.basename(output_path)}")
    print("\nMost urgent maintenance candidates:")
    print(predictions.head(10).to_string(index=False))
    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict engine remaining useful life.")
    parser.add_argument("--subset", default="FD001", choices=["FD001", "FD002", "FD003", "FD004"])
    parser.add_argument("--model", default="xgb", choices=MODEL_NAMES)
    args = parser.parse_args()
    run_inference(args.subset, args.model)
