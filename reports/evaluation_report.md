# Model Evaluation Report
## Predictive Maintenance — FD001 Test Set

## Overall Performance

| Model | RMSE | MAE | R² |
|-------|------|-----|-----|
| XGBoost | 15.3618 | 10.8680 | 0.8633 |
| RandomForest | 15.7011 | 11.2976 | 0.8572 |
| GradientBoosting | 15.4878 | 11.7576 | 0.8611 |

**Best Model (lowest RMSE): XGBoost**

## Error by Health Stage

### XGBoost
| Stage | Count | RMSE | MAE |
|-------|-------|------|-----|
| Critical (0-25) | 19 | 4.93 | 3.59 |
| Degraded (25-50) | 14 | 6.80 | 5.00 |
| Moderate (50-90) | 21 | 19.54 | 15.21 |
| Healthy (90+) | 46 | 17.74 | 13.68 |

### RandomForest
| Stage | Count | RMSE | MAE |
|-------|-------|------|-----|
| Critical (0-25) | 19 | 6.56 | 4.25 |
| Degraded (25-50) | 14 | 8.92 | 7.35 |
| Moderate (50-90) | 21 | 19.08 | 14.50 |
| Healthy (90+) | 46 | 18.10 | 13.95 |

### GradientBoosting
| Stage | Count | RMSE | MAE |
|-------|-------|------|-----|
| Critical (0-25) | 19 | 4.93 | 3.58 |
| Degraded (25-50) | 14 | 9.92 | 7.62 |
| Moderate (50-90) | 21 | 17.89 | 15.01 |
| Healthy (90+) | 46 | 18.31 | 14.91 |
