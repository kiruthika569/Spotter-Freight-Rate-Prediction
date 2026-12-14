# Spotter Freight Rate Prediction

A reproducible, leakage-aware machine learning regression pipeline for predicting US domestic truckload freight rates (`posted_rate`, USD), built for the Spotter Machine Learning Engineer assessment.

> The original assessment prompt README is preserved separately in [`ASSESSMENT_README.md`](ASSESSMENT_README.md).

---

## Project Overview

Accurately forecasting truckload freight rates requires capturing haul distance nonlinearity, trailer equipment premiums, regional market imbalances, load weight, and weekly/seasonal demand dynamics without leaking future or post-quote target signals.

This solution trains a unified **CatBoost Regressor** in `rate_per_mile` (`$/mile`) space using 48,000 labeled development loads (`2025-01-01` to `2025-10-31`) and generates validated predictions for:
- **12,000 out-of-time loads** (`2025-11-01` to `2025-12-31`, including 8 unseen cities and 736 distinct unseen lanes (1,461 loads))
- **31 fixed-lane December 2025 benchmark dates** (`Lexington → Fort Wayne`, `360` miles, `Dry Van`, `32,000` lb)

---

## Technology Stack

- **Python**: `3.13.14`
- **Machine Learning & Data**: `catboost`, `xgboost`, `scikit-learn`, `pandas`, `numpy`, `joblib`
- **Visualization & Notebooks**: `matplotlib`, `seaborn`, `jupyter`, `ipykernel`
- **Testing**: `unittest` (Python standard library)

---

## End-to-End ML Workflow

```mermaid
flowchart LR
    A["Assessment CSVs (local data/)"] --> B["src/inspect_data.py & src/eda.py<br/>Quality & Leakage Diagnostics"]
    B --> C["src/preprocessing.py<br/>FreightPreprocessor (abs weight, median impute, city_coords)"]
    C --> D["src/feature_engineering.py<br/>33 Unified Predictors"]
    D --> E["src/validation.py<br/>Jan-Aug / Sep / Oct Split + Expanding CV + 8-City Cold Start"]
    E --> F["src/train.py & src/modeling.py<br/>15-Model Comparison -> CatBoost (127 Trees)"]
    F --> G["src/predict.py<br/>validation_predictions.csv & december_chart_inputs.csv"]
    G --> H["score.py<br/>scorer_results/candidate_december.png"]
    F --> I["src/explain_model.py & demo.py<br/>TreeSHAP & Interactive CLI"]
```

---

## Data Preprocessing (`src/preprocessing.py`)

`FreightPreprocessor` fits strictly on the active training partition (`Jan–Aug` during selection/testing; all `48,000` rows for the final retrain):

- **Negative `weight` correction**: Applies `abs(weight)` (`292` development rows and `145` validation rows had negative weights with magnitudes consistent with positive weights; sign correction is an assumption) and records `weight_was_negative`.
- **Missing `weight` imputation**: Records `weight_is_missing` and imputes missing values (`0.625%` dev, `1.375%` val) with training-only equipment medians (global median fallback).
- **Deterministic coordinate lookup**: Fits a `city -> (lat, lon)` lookup from training data to populate missing coordinates in `data/december_chart_inputs.csv`.
- **Leakage & regime-shift exclusions**:
  - Excludes `quote_signal` (alternates monthly between Spearman `+0.97` target proxy in Jan/Feb/Mar/Jun/Sep, `-0.96` to `-0.97` inverted mirror in Apr/May/Jul/Oct, and `-0.02` noise in Aug, and is absent from December inputs).
  - Excludes `load_id`, `posted_rate`, `rate_per_mile`, `log_posted_rate`, `predicted_rate`, raw `month`, and `date_ordinal`.
  - Excludes `market_index` in the unified `december_compatible` configuration after ablation showed removing it improved September out-of-time validation MAE.
- **Outlier preservation**: Retains all ~1.4% extreme target records (`<$1/mi` or `>$4/mi`) untouched in validation and internal test splits.

---

## Feature Engineering (`src/feature_engineering.py`)

The unified configuration builds **33 predictors** (`30` numeric + `3` categorical):

| Group | Count | Features |
|---|---:|---|
| **Distance** | 4 | `distance`, `log1p_distance`, `inv_distance` (`1/max(d,1)`), `sqrt_distance` |
| **Weight** | 5 | `weight` (cleaned), `weight_k` (`weight/1000`), `weight_x_distance`, `weight_was_negative`, `weight_is_missing` |
| **Geographic** | 12 | `pickup_lat`, `pickup_lon`, `delivery_lat`, `delivery_lon`, `dlat`, `dlon`, `abs_dlat`, `abs_dlon`, `haversine_distance`, `circuity_ratio` (clipped `[0.85, 3.0]`), `bearing_sin`, `bearing_cos` |
| **Temporal** | 9 | `day_of_week`, `is_weekend`, `day_of_month`, `dow_sin`, `dow_cos`, `dom_sin`, `dom_cos`, `doy_sin`, `doy_cos` |
| **Categorical** | 3 | `equipment`, `pickup`, `delivery` |

---

## Chronological Validation & Model Comparison

To reduce temporal leakage and evaluate future-period generalization, `src/validation.py` partitions `train_test.csv` strictly by date:
- **Train**: `2025-01-01` to `2025-08-31` (`38,477` rows)
- **Model Selection (Validation)**: `2025-09-01` to `2025-09-30` (`4,670` rows)
- **Held-out Internal Test (not used for model selection)**: `2025-10-01` to `2025-10-31` (`4,853` rows)

### September 2025 Validation Results (`n = 4,670`, `SEED = 42`)

| Model | Feature Mode | Target | All MAE ($) | All RMSE ($) | All R² | Normal MAE ($) | Normal RMSE ($) |
|---|---|---|---:|---:|---:|---:|---:|
| **CatBoost (RPM RMSE)** | **DecCompat (33)** | **RPM × dist** | **104.06** | **614.31** | **0.8374** | **52.91** | **77.49** |
| CatBoost (RPM MAE) | DecCompat (33) | RPM × dist | 104.62 | 616.54 | 0.8362 | 53.45 | 79.30 |
| CatBoost (RPM RMSE) | Full (35, +`market_index`) | RPM × dist | 106.91 | 617.02 | 0.8359 | 55.73 | 81.34 |
| CatBoost (Direct RMSE) | Full (35) | Direct | 114.53 | 619.28 | 0.8347 | 63.41 | 94.18 |
| Ridge (`alpha=15`) | DecCompat (33) | RPM × dist | 117.25 | 620.29 | 0.8342 | 66.17 | 100.18 |
| Ridge (`alpha=15`) | Full (35) | RPM × dist | 119.46 | 620.71 | 0.8340 | 68.46 | 104.24 |
| XGBoost (RPM RMSE) | Full (35) | RPM × dist | 123.18 | 618.42 | 0.8352 | 72.32 | 105.31 |
| XGBoost (RPM RMSE) | DecCompat (33) | RPM × dist | 130.60 | 618.78 | 0.8350 | 79.81 | 121.41 |
| Median RPM Baseline | Full | RPM × dist | 227.32 | 657.07 | 0.8139 | 177.86 | 260.06 |

*Note: Two `XGBoost (PseudoHuber)` runs diverged (`MAE = $42,465`) and `CatBoost (Huber:0.25)` underperformed (`MAE = $273–$278`).*

- **Selected Model**: **`CatBoost (RPM RMSE, DecCompat)`** (`learning_rate=0.05`, `depth=6`, `l2_leaf_reg=5.0`, `random_seed=42`). Removing `market_index` reduced September All-MAE by `2.66%` (`$104.06` vs `$106.91`) and Normal-MAE by `5.05%` (`$52.91` vs `$55.73`), enabling a single unified pipeline across `validation.csv` and `december_chart_inputs.csv`.
- **Full-Data Retraining (`48,000` rows)**: Used a proportional scaling heuristic based on September's early-stopping point (`102` trees on `38,477` rows) proportionally by training size: `round(102 × 48,000 / 38,477) = 127` trees.

![Model Comparison](reports/figures/10_model_comparison.png)

---

## Evaluation Metrics

### Held-out October 2025 Internal Test (`n = 4,853`, 102-Tree Jan–Aug Model)

| Evaluation Segment | `n` | MAE ($) | RMSE ($) | MAPE (%) | R² |
|---|---:|---:|---:|---:|---:|
| **All October Loads** | 4,853 | **113.13** | **649.68** | **5.29%** | **0.8194** |
| **Normal Rates (`$1.00–$4.00/mi`, 98.37%)** | 4,774 | **52.81** | **74.52** | **2.37%** | **0.9970** |
| Extreme Rate Outliers (`<$1` or `>$4/mi`, 1.63%) | 79 | 3,758.24 | 5,058.98 | 181.94% | 0.0235 |
| Seen OD Routes | 4,843 | 113.30 | 650.35 | 5.30% | 0.8189 |
| Unseen OD Routes | 10 | 29.59 | 42.43 | 1.64% | 0.9993 |

### Expanding Temporal CV & 8-City Cold-Start Stress Test
- **Expanding Temporal CV (Jul / Aug / Sep)**: All-Load MAE `$147.25` / `$112.09` / `$104.06` (Normal-Rate MAE `$93.76` / `$62.64` / `$52.91`).
- **8-City Holdout Stress Test (Sep)**: Normal-Rate MAE `$59.32` on 8 held-out cities (`n = 1,228`) vs `$50.29` on seen cities (`n = 3,442`).

*(Hidden validation performance on the 12,000 November–December `validation.csv` loads is evaluated solely by Spotter post-submission.)*

---

## SHAP Explainability & Interactive Demo

Using CatBoost's built-in `PredictionValuesChange` and TreeSHAP (`get_feature_importance` with `type="ShapValues"`):
- **Top Global Features**: `equipment` (`26.32%`), `haversine_distance` (`11.92%`), `distance` (`11.50%`), `inv_distance` (`8.55%`), `doy_cos` (`7.86%`), `log1p_distance` (`5.84%`), `sqrt_distance` (`5.16%`), `weight` (`4.37%`).
- **December Fixed-Lane Behavior (`Lexington → Fort Wayne`, `360` mi, `Dry Van`, `32,000` lb)**: Daily predictions span `$804.02`–`$823.02` (median `$813.07`, mean `$813.68`), driven purely by the 9 date-derived features with learned date-dependent variation, not verified holiday or market effects.
- **Interactive CLI Demo (`demo.py`)**: Validates US domestic cities case-insensitively against the 64 training cities, rejects invalid inputs, checks distance-coordinate consistency, and displays top-5 TreeSHAP drivers. Option 2 (`2025-12-15` December benchmark) outputs **`$811.48 USD`** (`$2.2541/mile`).

| Global Feature Importance | Local TreeSHAP Explanations |
|---|---|
| ![Global Importance](reports/figures/14_global_feature_importance.png) | ![Local SHAP](reports/figures/15_individual_prediction_explanation.png) |

---

## December Freight Rate Prediction

![December 2025 fixed-lane predictions](scorer_results/candidate_december.png)

The official scorer checks the submission format and generates this chart. It does not reveal hidden validation errors. The chart shows model estimates, not observed December rates.

---

## Installation & Execution Commands

### 1. Setup Virtual Environment & Dependencies
```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
```
The confidential datasets and restricted model binaries are not distributed with this repository. Authorized reviewers can reproduce the pipeline using their local assessment inputs.

Place the supplied assessment datasets in `data/` as `train_test.csv`, `validation.csv`, `validation_predictions_template.csv`, and `december_chart_inputs.csv`.

### 2. Inspect Data & Run EDA
```powershell
.venv\Scripts\python.exe src\inspect_data.py
.venv\Scripts\python.exe src\eda.py
```

### 3. Train, Compare & Save Models
```powershell
.venv\Scripts\python.exe src\train.py
```

### 4. Generate Predictions & Run Official Scorer
```powershell
.venv\Scripts\python.exe src\predict.py
.venv\Scripts\python.exe score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```
Running `score.py` validates all `12,000` validation predictions and `31` December predictions and generates `scorer_results/candidate_december.png` locally.

### 5. Run Explainability, Automated Tests & Interactive Demo
```powershell
.venv\Scripts\python.exe src\explain_model.py
.venv\Scripts\python.exe -m unittest discover -s tests -v
.venv\Scripts\python.exe demo.py
```

---

## Project Structure

```text
Freight-Rate-Prediction-ML/
├── ASSESSMENT_README.md                # Preserved original assessment README
├── README.md                           # Project documentation
├── .gitignore                          # Excludes venv, caches, confidential CSVs, model binaries, personal docs
├── requirements.txt                    # Scorer + ML/EDA dependencies
├── score.py                            # Unmodified Spotter scorer
├── demo.py                             # Interactive US domestic freight rate CLI demo
├── notebooks/
│   └── 01_exploratory_data_analysis.ipynb
├── src/
│   ├── inspect_data.py                 # Phase 1 dataset & leakage checks
│   ├── eda.py                          # Phase 2 EDA & visualizations
│   ├── preprocessing.py                # FreightPreprocessor & deterministic city lookup
│   ├── feature_engineering.py          # 33-feature & 35-feature builders
│   ├── validation.py                   # Chronological, expanding CV & cold-start splits
│   ├── modeling.py                     # Unified model wrappers
│   ├── evaluate.py                     # Stratified evaluation & diagnostic plots
│   ├── train.py                        # Training, comparison, selection & retraining
│   ├── predict.py                      # Final validation & December inference
│   └── explain_model.py                # Global importance, TreeSHAP & sensitivity analysis
├── tests/
│   └── test_pipeline.py                # Schema, preprocessing & reproducibility tests (4/4 passing)
├── scorer_results/
│   └── candidate_december.png
└── reports/
    ├── phase1_summary.md
    ├── phase2_eda_summary.md
    ├── model_development_summary.md
    ├── prediction_summary.md
    ├── model_explainability.md
    └── figures/                        # Diagnostic plots (01 through 16)
```

---

## Limitations

- **Unobserved Q4 Holidays**: Training labels end `2025-10-31`, so November–December holiday rate spikes cannot be directly estimated from training labels.
- **Extreme Target Outliers (~1.4%)**: Difficult-to-predict `<$1/mi` and `>$4/mi` loads inflate overall RMSE despite `R² = 0.9970` on normal loads.
- **Geographic Extrapolation**: Distant unseen cities rely on spatial coordinate generalization learned from the 64 training cities.


---

## Author

**Kiruthika Loganathan**  
B.Tech Artificial Intelligence and Data Science  
KPR Institute of Engineering and Technology
