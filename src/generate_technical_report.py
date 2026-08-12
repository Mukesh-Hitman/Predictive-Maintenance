"""Create the final technical report from completed training and evaluation outputs."""

import os
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

from config.config import REPORTS_DIR, RUL_CAP


def read_required_report(filename: str) -> str:
    path = os.path.join(REPORTS_DIR, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Required report not found: {path}")
    with open(path, encoding="utf-8") as report_file:
        return report_file.read().strip()


def generate_report() -> str:
    """Write a submission-ready methodology and results report."""
    training_results = read_required_report("training_results.txt")
    evaluation_results = read_required_report("evaluation_report.md")

    report = f"""# Technical Report: Predictive Maintenance with NASA C-MAPSS

## Objective

This project predicts the Remaining Useful Life (RUL) of turbofan engines from multivariate time-series sensor data. The output supports proactive inspection and maintenance scheduling, reducing the risk of unplanned equipment downtime.

## Dataset and Target

The NASA C-MAPSS dataset contains run-to-failure engine trajectories, operational settings, and 21 sensor streams. FD001 is used for the primary modelling experiment because it has one operating condition and one fault mode. The target is RUL in cycles. Training targets are computed from each engine's final observed cycle and capped at {RUL_CAP} cycles to reduce early-life noise. Test labels are NASA-provided RUL values for the final observed cycle of each engine.

## Pipeline

1. **Ingestion:** Parse the raw whitespace-delimited data, validate schema and values, calculate training RUL, and attach test ground truth.
2. **Preprocessing:** Remove known constant sensors, fit MinMax scaling only on training sensors, and apply that scaler to test data.
3. **Feature engineering:** Generate rolling means, standard deviations, minima, maxima (windows 5, 10, 20, 30), exponential moving averages, one- and two-cycle lags, first differences, and cumulative means. This produces 325 model features.
4. **Model training:** Compare XGBoost, Random Forest, and Gradient Boosting regressors. Hyperparameters are selected using RandomizedSearchCV.
5. **Validation:** Use engine-aware TimeSeriesSplit. Engines in a validation fold are never seen during fitting, preventing sequence leakage between the train and validation sets.
6. **Inference:** Produce a ranked RUL prediction and a maintenance recommendation for each latest engine snapshot.

## Evaluation Method

Models are evaluated on the held-out FD001 test engines with RMSE, MAE, and R-squared. Error is also broken down by health stage: Critical (0-25 cycles), Degraded (25-50), Moderate (50-90), and Healthy (90+). XGBoost feature importance identifies the most influential engineered sensor signals.

## Training Results

```text
{training_results}
```

## Hold-out Evaluation Results

{evaluation_results}

## Business Implications

Predictions are converted into practical actions: engines with predicted RUL at or below 25 cycles are marked for immediate inspection; 26-50 cycles indicates scheduled maintenance; 51-90 cycles indicates closer monitoring; and values above 90 cycles remain in normal monitoring. The ranked inference file makes these recommendations directly usable by maintenance planners.

## Reproducibility

All modules use a fixed random seed (42), persisted preprocessing scalers, persisted trained models, and project-relative paths. Run the stages in order: ingestion, preprocessing, feature engineering, training, evaluation, then inference.
"""

    output_path = os.path.join(REPORTS_DIR, "technical_report.md")
    with open(output_path, "w", encoding="utf-8") as report_file:
        report_file.write(report)
    print("Saved technical report: reports/technical_report.md")
    return output_path


if __name__ == "__main__":
    generate_report()
