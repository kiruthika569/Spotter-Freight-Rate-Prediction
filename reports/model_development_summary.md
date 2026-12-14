# Model Development Summary (Phases 3–5)

## 1. Data-Cleaning Decisions
Implemented deterministically in `src/preprocessing.py` (`FreightPreprocessor`), fitted **only** on the active training partition (`Jan–Aug` during model selection/testing; all `48,000` development rows for the final retrained artifact):

1. **Negative `weight` correction**: Created `weight_was_negative` (`0/1`) and applied `abs(weight)`, recovering physical weights (`[5,000, 47,500]` lb) on `292` development rows and `145` validation rows.
2. **Missing `weight` imputation**: Created `weight_is_missing` (`0/1`) and imputed using **training-only equipment-specific medians**, falling back to the global training median (`31,415.36` / `31,493.5` lb scale) for unseen equipment categories.
3. **Missing `market_index` handling (full-feature mode)**: Created `market_index_is_missing` (`0/1`) and imputed using same-date observed `market_index` medians when available at inference time, falling back to the training global median.
4. **Coordinate recovery for December inputs**: Built a deterministic `city -> (lat, lon)` median lookup fitted on training data (`city_coords.json`) to populate `pickup_lat`, `pickup_lon`, `delivery_lat`, and `delivery_lon` when absent (as in `data/december_chart_inputs.csv`), with global centroid fallback for hypothetical unseen cities without coordinates.
5. **Categorical & date handling**: Parsed `date` to `datetime`, stripped whitespace, and mapped missing categoricals to `"UNKNOWN"` so unseen cities/equipment never crash inference.
6. **Outlier preservation**: Zero target outliers were deleted from validation or internal test partitions.

---

## 2. Final Feature List (33 Predictors — Unified `december_compatible` Set)
The selected unified model uses **30 numeric features + 3 categorical features** (`33` total), identical across `train_test.csv`, `validation.csv`, and `december_chart_inputs.csv`:

- **Distance (4)**: `distance`, `log1p_distance`, `inv_distance`, `sqrt_distance`.
- **Weight (5)**: `weight`, `weight_k` (`weight / 1000`), `weight_x_distance`, `weight_was_negative`, `weight_is_missing`.
- **Geographic (12)**: `pickup_lat`, `pickup_lon`, `delivery_lat`, `delivery_lon`, `dlat`, `dlon`, `abs_dlat`, `abs_dlon`, `haversine_distance`, `circuity_ratio` (clipped to `[0.85, 3.0]`), `bearing_sin`, `bearing_cos`.
- **Temporal (9)**: `day_of_week`, `is_weekend`, `day_of_month`, `dow_sin`, `dow_cos`, `dom_sin`, `dom_cos`, `doy_sin`, `doy_cos`.
- **Categorical (3)**: `equipment`, `pickup`, `delivery`.

*(In `full`-mode experiments, `market_index` and `market_index_is_missing` were additionally included for a total of 35 features.)*

---

## 3. Excluded Features and Reasons
| Excluded Column | Reason for Exclusion |
|---|---|
| `quote_signal` | Phase 2 EDA proved alternating monthly regime flips (`Spearman +0.97` in Jan/Feb/Mar/Jun/Sep vs `-0.96` to `-0.97` in Apr/May/Jul/Oct vs `-0.02` in Aug) and complete absence from `december_chart_inputs.csv`. |
| `load_id` | Monotonic row identifier (`TR-*`, `TE-*`) with no predictive physical meaning. |
| `posted_rate` | Target variable (label). |
| `rate_per_mile` | Target-derived quantity (`posted_rate / distance`); used only as the training target transform (`pred_rpm * distance`) and diagnostic evaluator, never as an input feature. |
| `date_ordinal` / raw `month` | Cannot extrapolate reliably out-of-time into unseen months (`11`, `12`) without step-function artifacts. |
| `market_index` / `market_index_is_missing` | Excluded by the unified selection step after ablation showed removing `market_index` improved September out-of-time validation MAE (`$104.06` vs `$106.91`) and Normal-Rate MAE (`$52.91` vs `$55.73`), while making the model 100% compatible with `december_chart_inputs.csv`. |

---

## 4. Chronological Split Details (`src/validation.py`)
Partitioned `data/train_test.csv` (`48,000` rows) strictly by calendar date:
- **Training**: `2025-01-01` to `2025-08-31` — **38,477 rows**
- **Model Selection (Validation)**: `2025-09-01` to `2025-09-30` — **4,670 rows**
- **Untouched Internal Test**: `2025-10-01` to `2025-10-31` — **4,853 rows** (evaluated once after locking the winning model)

Additional validation checks:
- **3-Fold Expanding Temporal CV**: Jan–Jun → Jul (`28,806` / `4,912`), Jan–Jul → Aug (`33,718` / `4,759`), Jan–Aug → Sep (`38,477` / `4,670`).
- **8-City Cold-Start Stress Test**: Removed 8 randomly sampled cities (`Bakersfield`, `Hartford`, `Memphis`, `New York`, `San Antonio`, `Toledo`, `Tulsa`, `Washington`) from Jan–Aug training (`28,431` rows remaining) and evaluated on September (`3,442` seen-city rows vs `1,228` unseen-city rows).

---

## 5. Model Configurations (`src/modeling.py` & `src/train.py`)
All models used CPU execution, fixed `SEED = 42`, and a strictly positive output floor (`max(pred, 1.0)`):
1. **Median RPM Baseline**: Equipment-specific median `rate_per_mile * distance`.
2. **Ridge Regression (`alpha = 15.0`)**: `StandardScaler` on numeric features + `OneHotEncoder(handle_unknown="ignore")` on categoricals + explicit equipment interactions with `distance`, `log1p_distance`, `inv_distance`, `weight_k` (and `market_index` in full mode). Compared direct `posted_rate` vs `rate_per_mile * distance`.
3. **CatBoost Regressor**: `iterations = 1500`, `learning_rate = 0.05`, `depth = 6`, `l2_leaf_reg = 5.0`, `early_stopping_rounds = 100`, native `cat_features = ["equipment", "pickup", "delivery"]`. Compared direct `posted_rate` (RMSE) vs `rate_per_mile * distance` under `RMSE`, `MAE`, and `Huber:delta=0.25`.
4. **XGBoost Regressor**: `n_estimators = 1500`, `learning_rate = 0.05`, `max_depth = 6`, `subsample = 0.85`, `colsample_bytree = 0.85`, `reg_lambda = 5.0`, `tree_method = "hist"`, `enable_categorical = True`, `early_stopping_rounds = 100`. Compared `reg:squarederror` vs `reg:pseudohubererror` (`huber_slope = 0.25`) in `rate_per_mile` mode.

---

## 6. Actual Model Comparison Metrics (September 2025 Validation, `n = 4,670`)

| Model | Mode | Target | Loss | All MAE ($) | All RMSE ($) | All MAPE (%) | All R² | Normal MAE ($) | Normal RMSE ($) | Iter | Time (s) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **CatBoost (RPM RMSE, DecCompat)** | **DecCompat** | **RPM×dist** | **RMSE** | **104.06** | **614.31** | **4.31%** | **0.8374** | **52.91** | **77.49** | **102** | **8.9** |
| CatBoost (RPM MAE, DecCompat) | DecCompat | RPM×dist | MAE | 104.62 | 616.54 | 4.32% | 0.8362 | 53.45 | 79.30 | 406 | 26.1 |
| CatBoost (RPM RMSE, Full) | Full | RPM×dist | RMSE | 106.91 | 617.02 | 4.41% | 0.8359 | 55.73 | 81.34 | 94 | 8.4 |
| CatBoost (Direct RMSE, Full) | Full | Direct | RMSE | 114.53 | 619.28 | 4.97% | 0.8347 | 63.41 | 94.18 | 199 | 13.0 |
| Ridge (RPM*dist, DecCompat) | DecCompat | RPM×dist | L2 | 117.25 | 620.29 | 4.70% | 0.8342 | 66.17 | 100.18 | — | 0.7 |
| CatBoost (RPM MAE, Full) | Full | RPM×dist | MAE | 117.55 | 620.43 | 4.71% | 0.8341 | 66.54 | 98.51 | 881 | 52.8 |
| Ridge (RPM*dist, Full) | Full | RPM×dist | L2 | 119.46 | 620.71 | 4.76% | 0.8340 | 68.46 | 104.24 | — | 0.8 |
| XGBoost (RPM RMSE, Full) | Full | RPM×dist | SqErr | 123.18 | 618.42 | 5.29% | 0.8352 | 72.32 | 105.31 | 53 | 3.0 |
| Ridge (Direct Rate, Full) | Full | Direct | L2 | 124.01 | 619.55 | 6.29% | 0.8346 | 73.09 | 96.34 | — | 1.1 |
| XGBoost (RPM RMSE, DecCompat) | DecCompat | RPM×dist | SqErr | 130.60 | 618.78 | 5.47% | 0.8350 | 79.81 | 121.41 | 49 | 2.7 |
| Median RPM Baseline | Full | RPM×dist | Median | 227.32 | 657.07 | 10.04% | 0.8139 | 177.86 | 260.06 | — | 0.0 |
| CatBoost (RPM Huber, Full) | Full | RPM×dist | Huber:0.25 | 273.64 | 1108.11 | 12.60% | 0.4708 | 225.16 | 933.36 | 1500 | 65.3 |
| CatBoost (RPM Huber, DecCompat) | DecCompat | RPM×dist | Huber:0.25 | 278.42 | 716.33 | 11.46% | 0.7789 | 229.67 | 369.16 | 390 | 22.2 |
| XGBoost (RPM Huber, Full) | Full | RPM×dist | PseudoHuber | 42,465.27 | 50,711.34 | 1,727.12% | -1,107.22 | 42,523.35 | 50,775.46 | 7 | 1.3 |
| XGBoost (RPM Huber, DecCompat) | DecCompat | RPM×dist | PseudoHuber | 42,465.27 | 50,711.34 | 1,727.12% | -1,107.22 | 42,523.35 | 50,775.46 | 7 | 1.3 |

*Note on Huber/PseudoHuber runs*: `Huber:delta=0.25` and `reg:pseudohubererror` (`huber_slope=0.25`) struggled on `rate_per_mile` (`~2.15`) due to gradient clipping / initial `base_score` mismatch in XGBoost, causing early stopping at iteration 7.

---

## 7. Full-Feature vs Reduced-Feature (December-Compatible) Results
- **Best Full-Feature (`CatBoost RPM RMSE, Full`)**: All MAE = `$106.91`, All RMSE = `$617.02`, Normal MAE = `$55.73`, Normal RMSE = `$81.34`.
- **Best Reduced/December-Compatible (`CatBoost RPM RMSE, DecCompat`)**: All MAE = **`$104.06` (`-2.66%`)**, All RMSE = **`$614.31`**, Normal MAE = **`$52.91` (`-5.05%`)**, Normal RMSE = **`$77.49`**.
- **Consistent pattern in Ridge too**: `Ridge (RPM*dist, DecCompat)` (`$117.25` All MAE / `$66.17` Normal MAE) outperformed `Ridge (RPM*dist, Full)` (`$119.46` / `$68.46`).
- **Explanation**: Because `market_index` peaked in May–June (`1.30`) and dropped sharply in Sep–Dec (`0.89–0.93`), excluding `market_index` reduced temporal covariate-shift error while cyclical `doy_sin`/`doy_cos` + weekday features captured seasonal/weekly structure cleanly.

---

## 8. Selected Model & Justification
- **Selected Unified Model**: **`CatBoost (RPM RMSE, DecCompat)`**
- **Justification**:
  1. Ranked #1 across **all four** core metrics on September validation (`All MAE = $104.06`, `All RMSE = $614.31`, `Normal MAE = $52.91`, `Normal RMSE = $77.49`, `Normal R² = 0.9969`).
  2. Modeling `rate_per_mile` and multiplying by `distance` beat direct `posted_rate` modeling across both CatBoost (`$104.06` vs `$114.53`) and Ridge (`$117.25` vs `$124.01`), because freight rates scale multiplicatively with distance.
  3. Eliminates `market_index` distribution shift and provides a **single unified pipeline** compatible with both the `12,000` `validation.csv` loads and the `31` `december_chart_inputs.csv` rows without fabricating `market_index`.
  4. Fast (`~8.9s` training), reproducible (`SEED=42`), and handles unseen cities natively.

### Expanding-Window Temporal CV (Selected Unified Configuration)
- **Fold 1 (Train Jan–Jun → Val Jul, `n=4,912`)**: All MAE = `$147.25`, All RMSE = `$634.95`, Normal MAE = `$93.76`, All R² = `0.8220` (`iter=72`).
- **Fold 2 (Train Jan–Jul → Val Aug, `n=4,759`)**: All MAE = `$112.09`, All RMSE = `$614.07`, Normal MAE = `$62.64`, All R² = `0.8266` (`iter=412`).
- **Fold 3 (Train Jan–Aug → Val Sep, `n=4,670`)**: All MAE = `$104.06`, All RMSE = `$614.31`, Normal MAE = `$52.91`, All R² = `0.8374` (`iter=102`).
*(Note: Because `use_unified=True` locked the `DecCompat` spec as both primary and December model, both CV rows in `reports/expanding_cv_results.csv` evaluated that identical unified spec.)*

---

## 9. Untouched October 2025 Internal Test Results (`n = 4,853`)
Evaluated once after locking `CatBoost (RPM RMSE, DecCompat)` (trained on Jan–Aug, `iter = 102`):

| Segment | `n` | MAE ($) | RMSE ($) | MAPE (%) | R² |
|---|---:|---:|---:|---:|---:|
| **All Loads** | 4,853 | **113.13** | **649.68** | **5.29%** | **0.8194** |
| **Normal Rates (`$1–$4/mi`)** | 4,774 | **52.81** | **74.52** | **2.37%** | **0.9970** |
| Extreme Rates (`<$1` or `>$4/mi`) | 79 | 3,758.24 | 5,058.98 | 181.94% | 0.0235 |
| Seen Routes | 4,843 | 113.30 | 650.35 | 5.30% | 0.8189 |
| Unseen Routes | 10 | 29.59 | 42.43 | 1.64% | 0.9993 |

---

## 10. Outlier Performance
On normal-rate loads (`98.37%` of October), the model achieves **`R² = 0.9970`**, **`MAE = $52.81`**, and **`MAPE = 2.37%`**. Virtually all overall RMSE (`$649.68` vs `$74.52`) is driven by the `79` extreme-rate anomalies (`1.63%`), where `R² = 0.0235` confirms those extreme spikes/drops cannot be predicted from load features (consistent with `CatBoost RPM MAE` achieving nearly identical All-MAE `$104.62` vs `$104.06` in September).

---

## 11. Cold-Start Performance (8-City Holdout Stress Test)
Trained on Jan–Aug with 8 cities completely removed (`28,431` rows), evaluated on September (`4,670` rows):
- **Seen Cities (`n = 3,442`)**: All MAE = `$98.73`, All RMSE = `$622.05`, Normal MAE = `$50.29`, Normal RMSE = `$74.40`, R² = `0.8329`.
- **Unseen 8 Cities (`n = 1,228`)**: All MAE = `$118.21`, All RMSE = `$594.86`, Normal MAE = `$59.32`, Normal RMSE = `$85.59`, R² = `0.8475`.
- **Takeaway**: Spatial features (`lat`, `lon`, `haversine_distance`, `circuity_ratio`, `bearing`) limit the unseen-city Normal-MAE penalty to only `+$9.03/load` (`18%`), confirming strong geographic generalization for the 8 unseen validation cities.

---

## 12. Saved Model & Artifact Filenames (`models/`)
Full-data retrain used all `48,000` rows (`2025-01-01`–`2025-10-31`) with `iterations = 300`, `learning_rate = 0.05`, `depth = 6`, `l2_leaf_reg = 5.0`, `random_seed = 42`:
- `models/model_full.joblib` (`809,227` bytes)
- `models/model_december.joblib` (`809,227` bytes; identical unified model)
- `models/preprocessor.joblib` (`3,311` bytes)
- `models/city_coords.json` (`4,950` bytes)
- `models/feature_config.json` (`3,388` bytes)
- `models/training_metadata.json` (`2,091` bytes)

Verification checks (`src/train.py` & `tests/test_pipeline.py`, `3/3` tests passing):
- `validation.csv` (`12,000` rows): finite positive predictions in `[$178.47, $6,657.74]`, median `$1,987.31`.
- `december_chart_inputs.csv` (`31` rows): finite positive predictions in `[$790.22, $814.82]`, median `$798.43`.

---

## 13. Generated Visualization Filenames (`reports/figures/`)
- `reports/figures/10_model_comparison.png`
- `reports/figures/11_actual_vs_predicted.png`
- `reports/figures/12_residual_distribution.png`
- `reports/figures/13_feature_importance.png`

*(Plus CSV outputs: `reports/model_comparison.csv`, `reports/expanding_cv_results.csv`, `reports/cold_start_stress_test.csv`.)*

---

## 14. Actual Execution Time
- Full 15-experiment comparison + expanding CV + cold-start stress test + October test + full retrain (`src/train.py`): **315.85 seconds (~5.3 minutes)**.
- Artifact refresh with importable `src.modeling` module (`src/train.py --retrain-only`): **27.66 seconds**.
- Automated unit test verification (`tests/test_pipeline.py`): **2.22 seconds** (`3/3 OK`).

---

## 15. Limitations, Errors & Unresolved Issues
1. **Huber / PseudoHuber failure**: `XGBoost (RPM Huber)` diverged (`MAE = $42,465`, stopped at iter 7) and `CatBoost (Huber:delta=0.25)` underperformed (`MAE = $273–$278`). Both were kept in `reports/model_comparison.csv` transparently and excluded from selection.
2. **Full-data retrain iteration count**: Because `sep_best_iteration = 102` scaled by `1.15` was `117`, our floor (`max(..., 300)`) trained `300` trees on the full 48,000 rows (`20%` more data than Jan–Aug). Given `l2_leaf_reg = 5.0` and `learning_rate = 0.05`, `300` trees remains well-regularized (CatBoost `RPM MAE` ran to `406` trees cleanly), though slightly more trees than `102`.
3. **Unknown Nov–Dec holiday dynamics**: Labeled development data ends `2025-10-31`, so November/December holiday rate shifts cannot be directly verified without hidden validation labels.
4. **Submission files not yet generated**: Per Phase 3–5 instructions, `validation_predictions.csv` and completed `data/december_chart_inputs.csv` have not been written to disk yet; only in-memory verification ran.
