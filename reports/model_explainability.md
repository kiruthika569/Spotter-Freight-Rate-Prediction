# Model Explainability & Prediction Walkthrough

## 1. End-to-End Prediction Workflow & Code Walkthrough

In plain English, the trained system works like a **two-step freight pricing calculator**:
1. First, a **CatBoost gradient-boosted tree ensemble** (127 oblivious decision trees of depth 6) estimates the **rate per mile (`$/mile`)** from 33 clean load, route, spatial, and calendar features.
2. Second, the system multiplies that predicted `$/mile` by the load's **`distance`** (in miles) and applies a `$1.00` safety floor to produce the final **total freight price (`$`)**.

### Step-by-Step Code Walkthrough
1. **Artifact Loading (`src/predict.py:load_artifacts`, lines 42–50)**:
   - Loads `models/preprocessor.joblib` (`FreightPreprocessor`), `models/model_full.joblib` (`FreightModelWrapper` wrapping the 127-tree `CatBoostRegressor`), `models/model_december.joblib` (identical unified model), and `models/feature_config.json`.
2. **Data Cleaning & Imputation (`src/preprocessing.py:FreightPreprocessor.transform`, lines 102–186)**:
   - **Date parsing** (line 123): Parses `date` to `datetime64` (`date_dt`).
   - **Categorical normalization** (lines 126–130): Strips whitespace and maps missing `equipment`, `pickup`, or `delivery` to `"UNKNOWN"`.
   - **Negative & missing weight handling** (lines 136–144):
     - Flags missing rows (`weight_is_missing = 1` when `weight` is `NaN`).
     - Flags sign-flipped entries (`weight_was_negative = 1` when `weight < 0`).
     - Converts negative weights via `abs(weight)` (`clean_weight = raw_weight.abs()`).
     - Imputes missing weights using training-only equipment-specific medians (`self.equipment_weight_medians`), falling back to `self.global_weight_median`.
   - **Geographic coordinate recovery** (lines 147–161): Uses existing `pickup_lat/lon` and `delivery_lat/lon` when present (e.g., `validation.csv`), or recovers them deterministically from `self.city_coords` (fitted on training data) when absent (e.g., `december_chart_inputs.csv`).
   - **Leakage exclusion** (lines 28–35, 177–184): Drops `load_id`, `quote_signal`, `posted_rate`, `rate_per_mile`, `log_posted_rate`, `predicted_rate`, and drops `market_index` / `market_index_is_missing` in `december_compatible` mode (`include_market_index=False`).
3. **Feature Engineering (`src/feature_engineering.py:build_features`, lines 92–153)**:
   - **Distance (4)**: `distance`, `log1p_distance`, `inv_distance` (`1 / max(distance, 1.0)`), `sqrt_distance` (lines 105–108).
   - **Weight (5)**: `weight`, `weight_k` (`weight / 1000`), `weight_x_distance`, `weight_was_negative`, `weight_is_missing` (lines 111–112).
   - **Geographic (12)**: `pickup_lat`, `pickup_lon`, `delivery_lat`, `delivery_lon`, `dlat`, `dlon`, `abs_dlat`, `abs_dlon`, `haversine_distance` (`haversine_miles`, lines 60–76), `circuity_ratio` (clipped to `[0.85, 3.0]`, line 128), `bearing_sin`, `bearing_cos` (lines 130–133).
   - **Temporal (9)**: `day_of_week`, `is_weekend`, `day_of_month`, `dow_sin`, `dow_cos`, `dom_sin`, `dom_cos`, `doy_sin`, `doy_cos` (lines 136–150).
   - **Categorical (3)**: `equipment`, `pickup`, `delivery` (line 15).
   - Total: **33 features** (`30` numeric + `3` categorical).
4. **How CatBoost Predicts `rate_per_mile` (`src/modeling.py:FreightModelWrapper`, lines 51–203)**:
   - During training (`_compute_target`, lines 67–70), total `posted_rate` is divided by `distance` so CatBoost learns `rate_per_mile` directly under `RMSE` loss (`learning_rate=0.05`, `depth=6`, `l2_leaf_reg=5.0`).
   - Each of the **127 symmetric (oblivious) decision trees** evaluates 6 binary splits (one per tree level) on the 33 features—including native online target statistics for categorical features `equipment`, `pickup`, and `delivery`—and adds a small residual `$/mile` adjustment to CatBoost's global training baseline (`E[RPM] ≈ $2.2153/mi`).
   - Summing the baseline plus all 127 tree leaf adjustments yields `pred_rpm`.
5. **Conversion to Total Freight Price (`src/modeling.py:_to_total_rate`, lines 72–77 & `src/predict.py:predict_rates`, lines 53–69)**:
   - Multiplies `pred_rpm * distance` and applies `np.maximum(pred, 1.0)` (`MIN_PREDICTED_RATE = 1.0`) so every predicted freight rate is finite and strictly positive.

---

## 2. Traced Individual Validation Predictions (`src/explain_model.py`)

We traced three actual records from `data/validation.csv` across short, medium (with missing weight), and long haul distances. Every calculated prediction matched `validation_predictions.csv` to machine precision (`diff <= 2.27e-13`).

### Summary Comparison
| Load ID | Route | Equipment | Distance (mi) | Raw Weight | Cleaned Weight | Pred RPM ($/mi) | Calc Rate ($) | Saved Submission ($) | Diff |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `TE-000001` | Baton Rouge → Mobile | Flatbed | 331.4 | 19,958.0 | 19,958.0 | 2.52798 | 837.7711 | 837.7711 | `0.00e+00` |
| `TE-000005` | Memphis → San Antonio | Flatbed | 800.4 | `NaN` | 31,532.5 | 2.29377 | 1,835.9360 | 1,835.9360 | `2.27e-13` |
| `TE-000003` | San Francisco → Raleigh | Dry Van | 2,846.6 | 33,435.0 | 33,435.0 | 1.85451 | 5,279.0593 | 5,279.0593 | `0.00e+00` |

### Complete Engineered Feature Values (All 33 Predictors)
| Feature | `TE-000001` (Short) | `TE-000005` (Medium, Missing Wt) | `TE-000003` (Long) |
|---|---:|---:|---:|
| `distance` | 331.4000 | 800.4000 | 2846.6000 |
| `log1p_distance` | 5.8063 | 6.6864 | 7.9542 |
| `inv_distance` | 0.003018 | 0.001249 | 0.000351 |
| `sqrt_distance` | 18.2044 | 28.2913 | 53.3535 |
| `weight` | 19,958.0 | 31,532.5 | 33,435.0 |
| `weight_k` | 19.9580 | 31.5325 | 33.4350 |
| `weight_x_distance` | 6,614.08 | 25,238.61 | 95,176.07 |
| `weight_was_negative` | 0 | 0 | 0 |
| `weight_is_missing` | 0 | 1 | 0 |
| `pickup_lat` | 30.50134 | 35.56802 | 35.19670 |
| `pickup_lon` | -92.65374 | -89.52871 | -121.69849 |
| `delivery_lat` | 31.80442 | 29.50969 | 35.37376 |
| `delivery_lon` | -88.25195 | -98.40059 | -77.47605 |
| `dlat` | 1.30308 | -6.05833 | 0.17706 |
| `dlon` | 4.40179 | -8.87188 | 44.22244 |
| `abs_dlat` | 1.30308 | 6.05833 | 0.17706 |
| `abs_dlon` | 4.40179 | 8.87188 | 44.22244 |
| `haversine_distance` | 275.3805 | 664.4978 | 2,472.7258 |
| `circuity_ratio` | 1.2034 | 1.2045 | 1.1512 |
| `bearing_sin` | 0.9451 | -0.7771 | 1.0000 |
| `bearing_cos` | 0.3269 | -0.6294 | 0.0049 |
| `day_of_week` | 5.0 | 5.0 | 5.0 |
| `is_weekend` | 1 | 1 | 1 |
| `day_of_month` | 1.0 | 1.0 | 1.0 |
| `dow_sin` | -0.9749 | -0.9749 | -0.9749 |
| `dow_cos` | -0.2225 | -0.2225 | -0.2225 |
| `dom_sin` | 0.0000 | 0.0000 | 0.0000 |
| `dom_cos` | 1.0000 | 1.0000 | 1.0000 |
| `doy_sin` | -0.8606 | -0.8606 | -0.8606 |
| `doy_cos` | 0.5093 | 0.5093 | 0.5093 |
| `equipment` | Flatbed | Flatbed | Dry Van |
| `pickup` | Baton Rouge | Memphis | San Francisco |
| `delivery` | Mobile | San Antonio | Raleigh |

*Note on `TE-000005`*: Raw `weight` was `NaN`; `FreightPreprocessor` flagged `weight_is_missing = 1` and imputed `31,532.5` lb (the training median for `Flatbed`).

---

## 3. Global Feature Importance (`reports/figures/14_global_feature_importance.png`)

Using CatBoost's `PredictionValuesChange` importance (sum = 100%):

| Rank | Feature | Importance (%) | Domain Role |
|---:|---|---:|---|
| 1 | `equipment` | 26.32% | Trailer type premium (`Dry Van < Flatbed < Reefer`) |
| 2 | `haversine_distance` | 11.92% | Great-circle haul length |
| 3 | `distance` | 11.50% | Road haul length |
| 4 | `inv_distance` | 8.55% | Captures fixed stop/pickup fee amortization (`1 / distance`) |
| 5 | `doy_cos` | 7.86% | Smooth annual seasonality wave |
| 6 | `log1p_distance` | 5.84% | Concave/log distance taper |
| 7 | `sqrt_distance` | 5.16% | Sub-linear distance scaling |
| 8 | `weight` | 4.37% | Heavier freight increases fuel/equipment wear |
| 9 | `weight_k` | 2.81% | Collinear scaled weight (splits tree load with `weight`) |
| 10 | `pickup_lat` | 2.80% | Regional origin latitude pricing pattern |
| 11 | `delivery_lat` | 2.54% | Regional destination latitude pricing pattern |
| 12 | `abs_dlon` | 1.72% | East–west corridor span |
| 13 | `delivery_lon` | 1.21% | Regional destination longitude |
| 14 | `dow_sin` | 0.93% | Mid-week vs weekend cycle |
| 15 | `doy_sin` | 0.91% | Smooth annual seasonality (sine phase) |

### Association vs Causation
- High importance shows **predictive association** learned from Jan–Oct 2025 historical quotes, not necessarily direct physical causation. For example, `haversine_distance`, `distance`, `inv_distance`, `log1p_distance`, and `sqrt_distance` are monotonic transforms of the same underlying haul length—CatBoost distributes split credit across all of them (`42.97%` combined!). Similarly, `pickup_lat` and `delivery_lon` capture regional market imbalances and typical haul lengths associated with those corridors rather than latitude itself "causing" higher rates.

---

## 4. Local Explainability with CatBoost SHAP (`reports/figures/15_individual_prediction_explanation.png`)

Using `CatBoostRegressor.get_feature_importance(pool, type="ShapValues")`:
- Every SHAP value $\phi_j$ is in **rate-per-mile (`$/mile`) units**.
- Adding the model baseline $E[\text{RPM}] = \$2.21527/\text{mi}$ plus all 33 feature SHAP values equals the exact predicted RPM (`max_diff < 1e-6`, verified `0.00` assertion failure).
- Multiplying any $\phi_j$ by `distance` converts that feature's contribution directly into **USD (`$`)** for that shipment!

| Load | Baseline RPM (`$`) | Sum of SHAP (`$/mi`) | Pred RPM (`$/mi`) | Top Positive Contributors (`$/mi` / `$`) | Top Negative Contributors (`$/mi` / `$`) |
|---|---|---:|---:|---|---|
| **`TE-000001`** (`331.4` mi) | `$2.2153` (`$734.14`) | `+0.3127` | `$2.5280` (`$837.77`) | `equipment=Flatbed` (`+0.0848` / `+$28.09`), `haversine_distance` (`+0.0699` / `+$23.17`), `distance` (`+0.0699` / `+$23.16`), `inv_distance` (`+0.0641` / `+$21.26`) | `weight=19,958` (`-0.0432` / `-$14.31`), `doy_cos` (`-0.0385` / `-$12.74`), `weight_k` (`-0.0348` / `-$11.52`) |
| **`TE-000005`** (`800.4` mi) | `$2.2153` (`$1,773.10`) | `+0.0785` | `$2.2938` (`$1,835.94`) | `equipment=Flatbed` (`+0.0768` / `+$61.50`), `delivery_lat` (`+0.0177` / `+$14.13`), `delivery_lon` (`+0.0121` / `+$9.65`), `pickup=Memphis` (`+0.0085` / `+$6.80`) | `doy_cos` (`-0.0429` / `-$34.35`), `haversine_distance` (`-0.0061` / `-$4.91`), `dow_sin` (`-0.0058` / `-$4.61`) |
| **`TE-000003`** (`2,846.6` mi) | `$2.2153` (`$6,305.98`) | `-0.3608` | `$1.8545` (`$5,279.06`) | `weight_k=33.4` (`+0.0131` / `+$37.21`), `weight` (`+0.0113` / `+$32.20`), `delivery_lat` (`+0.0094` / `+$26.83`) | `equipment=Dry Van` (`-0.0854` / `-$243.10`), `haversine_distance` (`-0.0555` / `-$157.98`), `inv_distance` (`-0.0492` / `-$140.07`), `log1p_distance` (`-0.0476` / `-$135.37`) |

---

## 5. Explaining December Predictions (`Dec 1`, `Dec 15`, `Dec 31`)

All 31 rows in `data/december_chart_inputs.csv` share fixed inputs:
`pickup = Lexington`, `delivery = Fort Wayne`, `distance = 360`, `equipment = Dry Van`, `weight = 32,000`.
- **Recovered coordinates (`city_coords.json`)**: `Lexington = (36.99152, -84.99876)`, `Fort Wayne = (41.31561, -85.36206)` (`haversine = 299.4` mi, `circuity = 1.202`).
- **Model baseline**: `$2.21527/mi` (`$797.50` at 360 miles).

| Date | Day | `dow_sin` / `dow_cos` | `doy_sin` / `doy_cos` | Pred RPM (`$/mi`) | Pred Rate (`$`) | Net Date SHAP (`$`) | Key Driver Difference |
|---|---|---:|---:|---:|---:|---:|---|
| `2025-12-01` | Mon | `0.000` / `1.000` | `-0.497` / `0.868` | 2.24809 | **809.31** | `-$32.49` | Monday (`dow_sin=0`) + start-of-month (`day_of_month=1`) |
| `2025-12-15` | Mon | `0.000` / `1.000` | `-0.276` / `0.961` | 2.25412 | **811.48** | `-$30.89` | Same Monday weekday, mid-month (`dom=15`) & slightly shifted `doy_sin/cos` |
| `2025-12-31` | Wed | `+0.975` / `-0.223` | `-0.004` / `1.000` | 2.28361 | **822.10** | `-$21.95` | **Wednesday mid-week bump** (`dow_sin=+0.975`) + `dom=31` |

- **Why predictions vary across December**: Non-date SHAP values remain virtually constant across all three dates (`equipment=Dry Van` `≈ -$36.05`, `haversine_distance` `≈ +$21.51`, `inv_distance` `≈ +$20.46`, `distance` `≈ +$19.51`). **Only the 9 date-derived features change**, driving a clean weekly cycle (`~$804–$810` on weekends/Mondays vs `~$819–$823` on Wednesdays). Because labeled development data ends October 31, these December swings reflect learned weekday/monthly/seasonal Fourier patterns—not confirmed holiday surges.

---

## 6. Sensitivity Analysis (`reports/figures/16_prediction_sensitivity.png`)

Holding `Lexington → Fort Wayne`, `360` mi, `Dry Van`, `32,000` lb, `2025-12-15` fixed and changing one input at a time:

1. **Distance *(Synthetic Sensitivity Test — route coordinates held fixed)***:
   - `100` mi → `$2.5011/mi` (`$250.11`)
   - `360` mi → `$2.2541/mi` (`$811.48`)
   - `500` mi → `$2.1757/mi` (`$1,087.87`)
   - `1,000` mi → `$2.0690/mi` (`$2,068.96`)
   - `2,000` mi → `$2.0990/mi` (`$4,197.97`)
   - *Observation*: Rate-per-mile tapers cleanly from `100` to `1,000` miles (fixed stop-cost amortization). At `2,000` miles, `pred_rpm` ticks slightly upward (`2.069 -> 2.099`) because keeping `haversine_distance` fixed at `299.4` miles forces `circuity_ratio` to hit its `3.0` clip—an expected artifact of a single-feature synthetic distance sweep on a fixed OD pair.
2. **Weight**:
   - `10,000` lb → `$2.1680/mi` (`$780.49`)
   - `20,000` lb → `$2.1689/mi` (`$780.80`)
   - `32,000` lb → `$2.2541/mi` (`$811.48`)
   - `45,000` lb → `$2.3047/mi` (`$829.68`)
   - Monotonically non-decreasing: heavier loads (`>20k lb`) command `+$30–$49` more on a 360-mile haul.
3. **Equipment**:
   - `Dry Van` → `$2.2541/mi` (`$811.48`)
   - `Flatbed` → `$2.4596/mi` (`$885.44`, `+$73.96`)
   - `Reefer` → `$2.5480/mi` (`$917.30`, `+$105.82`)
4. **Date (Week of `Dec 15`–`Dec 21, 2025`)**:
   - Mon Dec 15: `$811.48` → Tue Dec 16: `$815.43` → **Wed Dec 17: `$823.02` (peak)** → Thu Dec 18: `$819.22` → Fri Dec 19: `$815.47` → Sat Dec 20: `$813.56` → **Sun Dec 21: `$809.99` (trough)**.

---

## 7. Key Limitations & Interview-Ready Explanations

### Limitations
1. **Collinear distance/weight splits**: Global importance is split across correlated transforms (`distance`, `haversine_distance`, `inv_distance`, `log1p_distance`, `sqrt_distance`; and `weight` vs `weight_k`), so individual feature percentages should be interpreted as group effects rather than isolated causal effects.
2. **Cyclical extrapolation into Nov–Dec**: `doy_cos` / `doy_sin` wrap smoothly from Jan–Oct (`[-1, 1]`), but late-November/December holiday spikes cannot be verified without Q4 training labels.
3. **Extreme rate outliers (`~1.4%`)**: The model predicts expected market rates (`R² = 0.9970` on normal `$1–$4/mi` October loads) and intentionally does not chase unpredictable `<$1/mi` or `>$4/mi` anomalies.

### 30-Second Interview Summary
> *"Rather than predicting total dollar freight rates directly—which forces trees to spend splits rediscovering linear scaling—our unified CatBoost model predicts **rate per mile (`$/mile`)** from 33 leakage-free features and multiplies by distance. Globally, trailer equipment (`26%`), haul geometry/distance transforms (`~43%`), seasonal/weekday cycles (`~10%`), load weight (`~7%`), and regional coordinates explain virtually all normal pricing (`R² = 0.9970`, `MAE = $52.81` on October normal loads). Locally, CatBoost SHAP values let us audit any single quote down to exact dollar contributions per feature—for instance showing why short hauls amortize fixed stop fees (`+$21–$23` per distance transform), why Reefers price above Dry Vans, and why our December chart smoothly peaks every Wednesday and dips on weekends without any manual smoothing."*
