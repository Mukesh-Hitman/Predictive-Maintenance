# Exploratory Data Analysis Report
## Predictive Maintenance — NASA CMAPSS Turbofan Engine Dataset

**Generated:** Phase 2 — EDA & Preprocessing  
**Dataset:** NASA CMAPSS (FD001–FD004)  
**Primary Subset for Analysis:** FD001 (1 operating condition, 1 fault mode)

---

## 1. Dataset Overview

| Subset | Train Engines | Test Engines | Train Rows | Conditions | Fault Modes |
|--------|-------------|-------------|-----------|-----------|-------------|
| FD001  | 100         | 100         | 20,631    | 1         | 1 (HPC)     |
| FD002  | 260         | 259         | 53,759    | 6         | 1 (HPC)     |
| FD003  | 100         | 100         | 24,720    | 1         | 2 (HPC+Fan) |
| FD004  | 248         | 249         | 61,249    | 6         | 2 (HPC+Fan) |

- **Total columns (raw):** 26 (engine_id, cycle, 3 op settings, 21 sensors)
- **Target variable:** RUL (Remaining Useful Life) — computed from training data
- **No missing values** detected across all subsets

---

## 2. RUL Distribution Analysis

![RUL Distribution](figures/01_rul_distribution.png)

### Key Observations
- **RUL is capped at 125 cycles** (piecewise-linear strategy) — the flat plateau on the left of each histogram confirms this
- **FD001 mean RUL:** 86.83 cycles — engines spend more time in healthy states
- **FD002 & FD004** (6 operating conditions) show similar RUL distributions despite more complex operating scenarios
- The skewed distribution (heavy mass at 125) indicates most training data comes from healthy phases — class imbalance in severity must be considered during model training

---

## 3. Sensor Variance Analysis

![Sensor Variance](figures/02_sensor_variance.png)

### Sensors Dropped (Low Variance — FD001)

| Sensor | Std Dev | Reason |
|--------|---------|--------|
| sensor_1  | ~0.000  | Completely constant |
| sensor_5  | ~0.000  | Completely constant |
| sensor_6  | 0.018   | Near-constant (FD001); high variance in FD004 but kept consistent |
| sensor_10 | 0.003   | Very low variance |
| sensor_16 | ~0.000  | Completely constant |
| sensor_18 | ~0.000  | Completely constant |
| sensor_19 | ~0.000  | Completely constant |

**7 sensors dropped across all subsets.** 14 sensors retained for modeling.

> **Note:** sensor_6 has higher variance in FD002/FD004 (multi-condition subsets) but is still dropped for consistency. The per-subset scaler handles inter-condition normalization.

### Retained Sensors (FD001 — sorted by std)
`sensor_2`, `sensor_3`, `sensor_4`, `sensor_7`, `sensor_8`, `sensor_9`,  
`sensor_11`, `sensor_12`, `sensor_13`, `sensor_14`, `sensor_15`, `sensor_17`,  
`sensor_20`, `sensor_21`

---

## 4. Sensor Correlation with RUL

![Correlation Heatmap](figures/03_sensor_correlation.png)

### Top Sensors Correlated with RUL (FD001)

| Sensor | Correlation with RUL | Direction |
|--------|---------------------|-----------|
| sensor_11 | ~0.82  | Negative (decreases as engine degrades) |
| sensor_4  | ~0.73  | Negative |
| sensor_12 | ~0.70  | Positive (increases as engine degrades) |
| sensor_9  | ~0.65  | Positive |
| sensor_14 | ~0.64  | Positive |
| sensor_7  | ~0.62  | Negative |

**Notable inter-sensor correlations:**
- `sensor_8` and `sensor_13` are nearly perfectly correlated (r ≈ 0.99) → consider dropping one in feature engineering
- `sensor_3` and `sensor_4` are highly correlated (r > 0.95)

---

## 5. Sensor Degradation Trends

![Degradation Trends](figures/04_sensor_degradation.png)

### Key Observations
- **Monotonic degradation** is visible in the top correlated sensors — values consistently drift as cycles increase
- Individual engine curves show variability due to different initial wear states (as described in the dataset documentation)
- Sensor readings show **additive Gaussian noise** — rolling statistics will be essential to smooth signals
- The degradation trend is most visible in `sensor_11` (fan speed) and `sensor_9` (pressure ratio)

---

## 6. Engine Lifetime Distribution

![Engine Lifetimes](figures/05_rul_by_engine.png)

### Key Observations
- Engine lifetimes in FD001 range from **~130 to ~360 cycles**
- The distribution is approximately **right-skewed** (most engines live 150–250 cycles)
- Variability in lifetimes is a key challenge — models must generalize across engines with different initial conditions

---

## 7. Operating Conditions (FD002)

![Operating Conditions](figures/06_operating_conditions.png)

### Key Observations
- FD002 uses **6 distinct operating conditions** — visible as 6 discrete clusters in `op_setting_1` and `op_setting_2`
- `op_setting_3` is constant at 100.0 in FD001 (one condition), but varies widely in FD002/FD004
- Operating conditions **must be accounted for** in multi-condition subsets — sensors behave differently under different flight regimes

---

## 8. Sensor Distribution by Health Stage

![Sensor Boxplots by Health Stage](figures/07_sensor_boxplots.png)

### Health Stage Definitions
| Stage    | RUL Range | Description |
|----------|-----------|-------------|
| Critical | 0–25      | Imminent failure |
| Degraded | 25–50     | Significant wear |
| Moderate | 50–90     | Noticeable degradation |
| Healthy  | 90–125    | Normal operation |

### Key Observations
- **Clear separation** between health stages in top sensors — confirms these sensors carry strong predictive signal
- Variance increases in the Critical stage — degradation becomes more unpredictable near failure
- Median values shift monotonically across health stages — supports regression-based RUL prediction

---

## 9. Preprocessing Summary

### Steps Applied

| Step | Action | Detail |
|------|--------|--------|
| 1 | Load Phase 1 CSVs | All 4 train/test subset pairs |
| 2 | Variance analysis | Compute std for all 21 sensors |
| 3 | Drop low-variance sensors | 7 sensors removed (std ≤ 0.001) |
| 4 | Fit MinMaxScaler | Fitted on training data only (no leakage) |
| 5 | Apply scaler | Applied to both train and test |
| 6 | Save scaler | Persisted to `models/scaler_FD00X.pkl` |
| 7 | Save normalized CSVs | `data/processed/*_normalized.csv` |

### Final Feature Set (Post-Preprocessing)
- **14 sensor features** (retained)
- **3 operational settings** (kept — useful for multi-condition subsets)
- **Total features:** 17 (before feature engineering)
- **Target:** RUL (0–125 cycles, capped)

---

## 10. Data Quality Report

| Check | Result |
|-------|--------|
| Missing values | None detected across all subsets |
| Duplicate rows | None detected |
| Negative engine_id / cycle | None |
| Negative RUL | None |
| Column count match | All files: 26 columns ✓ |

---

## 11. Key Insights for Modeling

1. **Start with FD001** — single operating condition simplifies model development; scale to FD004 later
2. **Feature engineering is critical** — raw sensor values are noisy; rolling statistics will significantly improve signal quality
3. **High inter-sensor correlation** — consider PCA or feature selection to reduce multicollinearity
4. **RUL cap at 125** — the piecewise-linear strategy helps the model focus on the degradation regime
5. **RUL is skewed** — RMSE is the primary metric but check prediction error distributions across health stages
6. **Time series ordering** — always use `TimeSeriesSplit` cross-validation, never shuffle data

---

*Next Phase: Feature Engineering (rolling statistics, lag features, rate of change)*
