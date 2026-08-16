# Model Evaluation Report
## Predictive Maintenance — FD001 Test Set

## Overall Performance

| Model | RMSE | MAE | R² |
|-------|------|-----|-----|
| XGBoost | 15.3551 | 10.8930 | 0.8635 |
| RandomForest | 15.9060 | 11.6247 | 0.8535 |
| GradientBoosting | 16.4107 | 12.1752 | 0.8440 |

**Best Model (lowest RMSE): XGBoost**

## Error by Health Stage

### XGBoost
| Stage | Count | RMSE | MAE |
|-------|-------|------|-----|
| Critical (0-25) | 19 | 3.17 | 2.83 |
| Degraded (25-50) | 14 | 6.71 | 5.16 |
| Moderate (50-90) | 21 | 19.49 | 15.14 |
| Healthy (90+) | 46 | 17.92 | 14.03 |

### RandomForest
| Stage | Count | RMSE | MAE |
|-------|-------|------|-----|
| Critical (0-25) | 19 | 7.14 | 4.49 |
| Degraded (25-50) | 14 | 9.40 | 7.85 |
| Moderate (50-90) | 21 | 20.89 | 16.46 |
| Healthy (90+) | 46 | 17.40 | 13.51 |

### GradientBoosting
| Stage | Count | RMSE | MAE |
|-------|-------|------|-----|
| Critical (0-25) | 19 | 5.57 | 4.17 |
| Degraded (25-50) | 14 | 9.31 | 8.15 |
| Moderate (50-90) | 21 | 21.66 | 17.47 |
| Healthy (90+) | 46 | 18.23 | 14.29 |
