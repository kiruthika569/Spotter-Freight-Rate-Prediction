# Final Prediction & Scoring Summary

## 1. Selected Model & Final Training Configuration
- **Selected Unified Model**: `CatBoost (RPM RMSE, DecCompat)` (`src/modeling.py` / `models/model_full.joblib` & `models/model_december.joblib`).
- **Predictors**: **33 features** (`30` numeric + `3` categorical: `equipment`, `pickup`, `delivery`), excluding `quote_signal`, `market_index`, `market_index_is_missing`, `load_id`, `posted_rate`, and `rate_per_mile`.
- **Target Formulation**: Predicts `rate_per_mile` (`posted_rate / distance`) under `RMSE` loss, then multiplies by `distance` to obtain total `posted_rate` in USD with a positive floor (`max(pred, 1.0)`).
- **Hyperparameters**: `iterations = 127`, `learning_rate = 0.05`, `depth = 6`, `l2_leaf_reg = 5.0`, `random_seed = 42`, trained on all `48,000` labeled development rows (`2025-01-01` to `2025-10-31`).

---

## 2. Iteration-Count Decision (Pre-October Evidence)
During Phase 5, an initial `max(..., 300)` floor raised full-data retraining from `102` iterations to `300`. Reviewing strictly **pre-October** validation evidence (`reports/expanding_cv_results.csv`):
- Fold 1 (`Jan–Jun → Jul`, `28,806` train rows): `best_iter = 72`
- Fold 2 (`Jan–Jul → Aug`, `33,718` train rows): `best_iter = 412`
- Fold 3 (`Jan–Aug → Sep`, `38,477` train rows — primary selection fold): `best_iter = 102`
- Three-fold pre-October median = `102` (mean = `195.3`).

To avoid an arbitrary `300`-tree floor and prevent extra tree growth toward the ~1.4% extreme target outliers without peeking at October, the final full-data retrain (`48,000` rows) scales the primary pre-October stopping point (`102`) proportionally by dataset size:
`round(102 * 48,000 / 38,477) = 127 iterations`.

---

## 3. Prediction Generation Process (`src/predict.py`)
1. Loaded saved `models/preprocessor.joblib`, `models/model_full.joblib`, `models/model_december.joblib`, and `models/feature_config.json`.
2. **Validation predictions (`validation_predictions.csv`)**:
   - Applied the exact training preprocessing (`abs(weight)`, weight indicators, training equipment-median weight imputation) and 33-feature engineering pipeline to `data/validation.csv` (`12,000` rows).
   - Mapped predictions by `load_id` onto `data/validation_predictions_template.csv` to preserve exact template ID ordering (`TE-000001`–`TE-012000`).
3. **December chart predictions (`data/december_chart_inputs.csv`)**:
   - Recovered missing `pickup_lat`, `pickup_lon`, `delivery_lat`, `delivery_lon` deterministically from the training-derived `city_coords.json` lookup (`Lexington`: `(36.99152, -84.99876)`, `Fort Wayne`: `(41.31559, -85.36211)`).
   - Predicted all 31 dates (`2025-12-01`–`2025-12-31`) using the unified model, preserving exact fixed inputs (`Lexington → Fort Wayne`, `360` mi, `Dry Van`, `32,000` lb) and 7-column order without fabricating `market_index` or manually smoothing predictions.

---

## 4. Prediction Quality Statistics

### `validation_predictions.csv` (`n = 12,000`)
| Metric | Value |
|---|---:|
| Count | 12,000 |
| Missing values | 0 |
| Non-positive values | 0 |
| Minimum ($) | 177.98 |
| Mean ($) | 2,307.83 |
| Median ($) | 1,993.21 |
| Maximum ($) | 6,737.48 |
| Std Dev ($) | 1,331.24 |

### `data/december_chart_inputs.csv` (`n = 31`)
| Metric | Value |
|---|---:|
| Count | 31 |
| Missing values | 0 |
| Non-positive values | 0 |
| Minimum ($) | 804.02 |
| Mean ($) | 813.68 |
| Median ($) | 813.07 |
| Maximum ($) | 823.02 |
| Std Dev ($) | 4.97 |

- **Historical Context (`Lexington → Fort Wayne`, `Dry Van`, `n = 21` in `train_test.csv`, `mean_dist = 363.8` mi)**: `mean = $823.31`, `median = $807.89`, `min = $757.93`, `max = $934.37`. The genuine December predictions (`$804.02–$823.02`, median `$813.07`) align closely with historical lane pricing and show a natural day-of-week cycle (mid-week peaks ~`$819–$823`, weekend troughs ~`$804–$810`).

---

## 5. Output File Paths
- Final submission predictions: `validation_predictions.csv` (`353,318` bytes)
- Completed December chart inputs: `data/december_chart_inputs.csv`
- Scorer chart output: `scorer_results/candidate_december.png`
- Original root templates (`validation.csv`, `validation-predictions-template.csv`, `december-chart-inputs.csv`, `train-test.csv`, `score.py`) remain unmodified.

---

## 6. Scorer Execution Result (`score.py`)
Command executed in `.venv`:
```powershell
.venv\Scripts\python.exe score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```
Output (exit code `0`):
```text
Validated 12,000 final predictions.
Validated 31 fixed December predictions.
Created chart: scorer_results\candidate_december.png
Final validation metrics are calculated by Spotter after submission.
```
*Note: `score.py` verifies structural validity and generates `candidate_december.png`; hidden validation accuracy is evaluated by Spotter after submission.*

---

## 7. Automated Test & Reproducibility Results (`tests/test_pipeline.py`)
Executed `.venv\Scripts\python.exe -m unittest discover -s tests -v`:
- `test_chronological_splits_disjoint_and_complete`: **OK**
- `test_preprocessing_cleaning_and_leakage_exclusion`: **OK**
- `test_saved_models_load_and_predict_positive_finite`: **OK**
- `test_submission_files_schema_and_reproducibility`: **OK** (verified exact schema, template `load_id` order, non-null/positive values, and bitwise reproducibility within `1e-12` against re-running `predict_rates` in memory).
- **Result**: `Ran 4 tests in 0.448s — OK`.

---

## 8. Actual Execution Time
- Retraining locked unified model (`127` iterations on `48,000` rows) & artifact verification: **16.50s**
- Final prediction generation (`src/predict.py`): **0.32s**
- Automated schema & reproducibility test suite (`tests/test_pipeline.py`): **0.45s**

---

## 9. Limitations & Unresolved Issues
1. **Unobserved Q4 holiday shifts**: Because labeled training data ends `2025-10-31`, any genuine November/December holiday surge cannot be confirmed from training labels; December predictions reflect smooth seasonal and weekly patterns.
2. **Hidden validation accuracy unknown locally**: Actual MAE/RMSE on the `12,000` Nov–Dec loads is computed only by Spotter post-submission, and depends in part on whether the ~1.4% extreme target outliers seen in Jan–Oct also appear in Nov–Dec.
3. **WindowsApps sandbox note**: Running `.venv\Scripts\python.exe` inside a restricted sandbox fails due to `C:\Program Files\WindowsApps\` access controls; running normally in the user shell works cleanly.
