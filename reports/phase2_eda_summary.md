# Phase 2 Summary: Exploratory Data Analysis & Data Leakage Investigation

## 1. Executive Summary
Exploratory analysis of the 48,000 labeled development loads (`2025-01-01` to `2025-10-31`) and 12,000 unlabeled out-of-time validation loads (`2025-11-01` to `2025-12-31`) reveals a well-structured core pricing signal dominated by **haul distance, equipment type, origin/destination geography, load weight, and weekly/seasonal market dynamics**, alongside **five critical modeling traps**:

1. **`quote_signal` exhibits severe, alternating monthly regime flips**: In 5 months (`Jan, Feb, Mar, Jun, Sep`), `quote_signal` tracks `posted_rate / distance` almost 1:1 (Spearman `0.963–0.970`, median absolute error `$0.015/mi`, ~96.2% within `$0.05/mi`), except on ~1.4% extreme target outliers. In 4 other months (`Apr, May, Jul, Oct`), Spearman flips to **`-0.959` to `-0.968`**, and in `Aug` it drops to **`-0.022`** (uncorrelated noise). Moreover, `quote_signal` is absent from `data/december_chart_inputs.csv`. We strongly recommend **excluding `quote_signal` from the primary feature set**.
2. **Extreme target outliers (~1.4% of rows)**: While `98.61%` of `train_test.csv` sits cleanly in `$1.00–$4.00/mile`, `329` rows fall `< $1.00/mile` (`min $0.334/mi`) and `340` rows exceed `$4.00/mile` (`270` exceed `$6.00/mi`, up to `$14.13/mi` / `$25,533`). Neither `market_index` nor `quote_signal` explains these spikes/drops, and they occur uniformly across all 10 months (`~60–80` rows/month). We should **not** delete them from validation evaluations, and should evaluate both robust training losses (e.g., Huber/L1 vs RMSE) and separate normal-vs-extreme error metrics.
3. **Negative `weight` entries are sign-flipped data-entry errors**: `292` rows in `train_test.csv` (`0.608%`) and `145` rows in `validation.csv` (`1.208%`) have negative weights (`[-47,500, -5,000]`). `abs(negative weight)` matches the positive weight distribution (`mean 31,724` vs `31,415 lb`) and exhibits positive rate-per-mile sensitivity (`corr(|w|, rpm) = 0.051` vs `0.093`), supporting deterministic `abs(weight)` correction paired with a `weight_was_negative` indicator.
4. **Cold-start cities & unseen lanes**: `validation.csv` introduces **8 unseen cities** affecting **1,447 rows (12.06%)** and **736 unseen OD lanes** affecting **1,461 rows (12.17%)**. Geographic coordinates (`lat`/`lon`) must drive generalization rather than raw city/lane IDs alone.
5. **`market_index` shift & missing December columns**: `market_index` shifts downward in Nov–Dec (`mean 0.9269` vs `1.0834` in Jan–Oct), and `december_chart_inputs.csv` lacks `lat/lon`, `market_index`, and `quote_signal`.

---

## 2. Dataset Findings (Recap & Verification)
- **`train_test.csv`**: `48,000` rows × `14` columns (`2025-01-01` to `2025-10-31`, `157.9` loads/day average).
- **`validation.csv`**: `12,000` rows × `13` columns (`2025-11-01` to `2025-12-31`, `196.7` loads/day average).
- **`december_chart_inputs.csv`**: `31` rows × `7` columns (`2025-12-01` to `2025-12-31`, fixed `Lexington → Fort Wayne`, `360` mi, `Dry Van`, `32,000` lb).
- **Duplicates**: `0` exact duplicate rows, `0` duplicate `load_id`s, `0` feature-duplicate rows.

---

## 3. Target Distribution Analysis (`posted_rate`)
For analysis only, we examined `rate_per_mile = posted_rate / distance` (never used as an input feature) and `log(posted_rate)`.

| Metric / Percentile | `posted_rate` ($) | `log(posted_rate)` | Diagnostic `rate_per_mile` ($/mi) |
|---|---:|---:|---:|
| Mean | 2,373.98 | 7.5725 | 2.2153 |
| Std Dev | 1,486.49 | 0.6670 | 0.5839 |
| Skewness | 1.9024 | -0.4906 | 8.7203 |
| Excess Kurtosis | 13.2834 | 0.1418 | 113.6885 |
| Min | 57.22 | 4.0469 | 0.3337 |
| 1% | 327.17 | 5.7905 | 1.6735 |
| 25% | 1,251.56 | 7.1321 | 1.9870 |
| 50% (Median) | 2,030.76 | 7.6162 | 2.1453 |
| 75% | 3,330.75 | 8.1110 | 2.3427 |
| 99% | 5,972.83 | 8.6950 | 3.1769 |
| Max | 25,533.00 | 10.1477 | 14.1253 |

### Extreme Freight Rate Investigation
- **Normal range (`$1.00–$4.00/mi`)**: `47,331` rows (`98.61%`), median `posted_rate = $2,032.14`, median `rate_per_mile = $2.145/mi`.
- **Low tail (`< $1.00/mi`)**: `329` rows (`0.69%`), median distance `855.0` mi, median `posted_rate = $551.31` (e.g., `2,536.4` mi at `$846.42` = `$0.334/mi`).
- **High tail (`> $4.00/mi`)**: `340` rows (`0.71%`), `270` of which exceed `$6.00/mi`, median distance `928.6` mi, median `posted_rate = $6,706.98` (up to `$25,533.00` for `2,829.8` mi = `$9.02/mi`, max `$14.13/mi`).
- **Assessment**: These ~1.4% extremes occur uniformly across all 10 months (`22–40` low/month, `25–41` high/month) and across all equipment types, with normal `market_index` (`~1.05`) and normal `quote_signal` (`~2.03–2.05`). They look like injected/corrupted rate multipliers (roughly `~0.2x` and `~3x–5x` normal rates) rather than seasonal market events. **Action**: Keep them in internal validation/test splits untouched so local metrics mirror reality, while testing robust training losses (Huber / L1 / sample-weighting) in Phase 3–5 rather than blindly dropping rows without measuring impact.

---

## 4. Missing-Value Investigation
Only `weight` and `market_index` contain missing values:

| Feature | `train_test` Missing | `validation` Missing | Notes |
|---|---:|---:|---|
| `weight` | 300 (`0.6250%`) | 165 (`1.3750%`) | Uniform across equipment (`0.58%–0.64%`) & distance quartiles (`0.61%–0.63%`); doubles in Nov–Dec (`1.35%–1.41%`). |
| `market_index` | 374 (`0.7792%`) | 249 (`2.0750%`) | Uniform across equipment/distance; ~2.7× higher in Nov–Dec (`1.97%–2.17%`). **0 days** have all `market_index` missing (max missing in one day: `5` in train, `9` in val). |

### Target Distribution by Missingness (`train_test` only)
- **`weight` missing vs present**: Mean rate `$2,350.67` vs `$2,374.13` (median `$1,985.00` vs `$2,031.03`), median `rate_per_mile` `$2.118` vs `$2.146`. Slightly lower/similar; likely MCAR/MAR.
- **`market_index` missing vs present**: Mean rate `$2,392.12` vs `$2,373.84` (median `$2,081.10` vs `$2,030.10`), median `rate_per_mile` `$2.121` vs `$2.145`.
- **Imputation & Indicator Recommendations**:
  - **`weight`**: Add `weight_is_missing` binary flag; impute using **development-only** median grouped by `equipment` (and optionally distance bin), never fitting on `validation.csv`.
  - **`market_index`**: Add `market_index_is_missing` flag. Because `market_index` has tight within-day clustering (`std ≈ 0.025` vs overall `0.168`) and **0 days** have all values missing, imputing a missing row's `market_index` from the **same-date median `market_index` within that dataset split** (falling back to global train median if a date has no observations, e.g., in `december_chart_inputs.csv`) is clean and leakage-free (since `market_index` is an input feature observed on each date, not the target).

---

## 5. Negative-Weight Investigation
- **Counts**: `292` rows (`0.608%`) in `train_test.csv` (`15–40` per month across all 10 months); `145` rows (`1.208%`) in `validation.csv`. Zero loads fall in `[0, 5000)`.
- **Distribution match**:
  - `train_test`: Positive `weight` has mean `31,415.36 lb` (`std 7,994.90`, `min 5,000`, `median 31,493.5`, `max 47,500`); `abs(negative weight)` has mean `31,724.20 lb` (`std 8,262.54`, `min 5,000`, `median 31,821.5`, `max 47,500`).
  - `validation`: Positive `weight` mean `31,278.01 lb` (`std 7,986.84`); `abs(negative weight)` mean `31,681.82 lb` (`std 8,094.23`).
- **Equipment & Rate behavior**: Equipment mix matches the overall dataset (`53.1%` Dry Van, `24.0%` Flatbed, `23.0%` Reefer in train; `57.2%` Dry Van, `25.5%` Reefer, `17.2%` Flatbed in val). Binned `|weight|` vs median `rate_per_mile` climbs steadily in both positive and negative subsets (`5k–20k`: `$2.06` vs `$2.01/mi`; `20k–30k`: `$2.10` vs `$2.18/mi`; `30k–38k`: `$2.17` vs `$2.16/mi`; `38k–47.5k`: `$2.21` vs `$2.20/mi`).
- **Recommendation**: The evidence strongly supports **sign-flipped data-entry errors**. Apply **`abs(weight)` correction** plus a **`weight_was_negative` binary indicator** so the model recovers the true physical load weight while preserving auditability.

---

## 6. Numerical & Categorical Feature Analysis

### Numerical Relationships (`train_test`)
- **`distance`**: Dominates `posted_rate` (`Pearson r = 0.9085`, `Spearman ρ = 0.9760`) and exhibits a strong **nonlinear taper** in `rate_per_mile` (`Spearman ρ = -0.7357`):
  - Shortest decile (`median 236.1` mi): median `$2.650/mi` (`$614.86`).
  - Middle decile (`median 862.6` mi): median `$2.152/mi` (`$1,866.26`).
  - Longest decile (`median 2,562.3` mi): median `$1.890/mi` (`$4,887.98`).
  - *Implication*: Freight pricing has a fixed stop/dispatch cost plus a concave/tapered per-mile cost. Both `distance` and `log(distance)` / `1 / distance` are natural features.
- **`abs(weight)`**: Weak linear correlation with total `posted_rate` (`r = 0.0413`) because distance varies wildly, but positive Spearman correlation with `rate_per_mile` (`ρ = 0.1990`).
- **`market_index`**: Positive Spearman correlation with `rate_per_mile` (`ρ = 0.1798`).
- **Coordinates (`pickup_lon`, `delivery_lon`)**: Negative correlation with `posted_rate` (`r ≈ -0.255`) because western US cities (e.g., Reno, San Francisco, Fresno, LA, Phoenix) originate/receive much longer average hauls (`1,873–2,088` mi vs `790–839` mi for Southeast/Midwest cities).

### Categorical Relationships (`train_test`)
- **Equipment type** (consistent across every distance band):
  - **Dry Van** (`56.67%`): overall median `$2.046/mi` (`$2.459/mi` short `<=400` to `$1.876/mi` `>1500`).
  - **Flatbed** (`18.24%`): overall median `$2.220/mi` (`+8.5%` over Dry Van; `$2.665/mi` short to `$2.032/mi` `>1500`).
  - **Reefer** (`25.09%`): overall median `$2.312/mi` (`+13.0%` over Dry Van; `$2.779/mi` short to `$2.119/mi` `>1500`).
- **Cities & Routes**:
  - `64` pickup and `64` delivery cities in `train_test` (`276–1,242` loads per city). Southeast/Midwest hubs (`Chattanooga`, `Atlanta`, `Memphis`, `Nashville`, `Birmingham`) have the highest median `$/mi` (`$2.27–$2.29/mi`, shorter average hauls `~800` mi); western hubs (`Reno`, `San Francisco`, `Fresno`, `LA`, `Phoenix`) have the lowest (`$1.95–$2.00/mi`, longer average hauls `~1,900–2,090` mi).
  - `4,014` unique OD routes (`min=1`, `median=10`, `max=39` loads/route; `337` routes have `<= 3` loads). Because route sample sizes are small (`median=10`), raw route IDs will overfit if used without heavy regularization or spatial features.

---

## 7. Geographic & Cold-Start Analysis
- **Unseen Cities & Lanes Verified**:
  - `train_test`: `64` unique cities, `4,014` unique OD lanes.
  - `validation`: `72` unique cities, `4,214` unique OD lanes.
  - **8 unseen cities** in validation: `['Allentown', 'Charlotte', 'Chicago', 'Jackson', 'Knoxville', 'Laredo', 'Norfolk', 'San Diego']`.
  - Validation rows affected: `725` unseen pickup, `722` unseen delivery, **`1,447` rows (12.06%)** with either city unseen (`0` rows with both unseen).
  - **736 unseen OD lanes** cover **`1,461` validation rows (12.17%)**.
- **City-Coordinate Consistency**: Each city maps 1-to-1 to a single `(lat, lon)` coordinate pair (`64` in train, `72` in validation).
- **Synthetic/Approximate Coordinates & Distance Floor**:
  - Notice `Allentown` is placed at `(40.0168, -73.8089)`, only `0.89` miles from `New York`'s coordinates, and `Laredo` at `(25.5000, -97.2268)`, `230.20` miles from `Corpus Christi`. Clearly, coordinates are **approximate/synthetic** rather than exact real-world city centroids.
  - Median `distance / Haversine` ratio is **`1.182`** in both splits (`5%–95%` = `1.143–1.276`), confirming realistic road-circuity behavior for almost all lanes.
  - Extreme ratio anomalies (`ratio > 2.5`): `12` rows in `train_test` (`New Orleans ↔ Shreveport`, `haversine = 7.27` mi, `distance = 70.0` mi, ratio `9.64`) and `11` rows in `validation` (the same `New Orleans ↔ Shreveport` plus `New York ↔ Allentown` at `haversine = 0.89` mi, `distance = 70.0` mi, ratio `78.50`). Thus `distance` has a hard floor at `70.0` miles.
- **Generalizable Spatial Features**: Use `pickup_lat`, `pickup_lon`, `delivery_lat`, `delivery_lon`, Haversine distance, `distance / max(haversine, 1.0)` (capped/logged), directional deltas (`dlat`, `dlon`, bearing `sin/cos`), and spatial distance to nearest major hubs / regional clusters so unseen cities inherit smooth geographic pricing.

---

## 8. Temporal Analysis
- **Monthly Trend (`train_test`, Jan–Oct 2025)**:
  - Median `rate_per_mile` rises from `$2.029/mi` in **Jan** to a summer peak of **`$2.248/mi` in Jun** (`mean $2.333/mi`), dips to `$2.121/mi` in **Aug**, and recovers to `$2.160–$2.164/mi` in **Sep–Oct**.
- **Day-of-Week & Weekend Effect**:
  - Mid-week loads (`Wed–Thu`) command the highest median rates (`$2.163–$2.171/mi`), while `Mon` (`$2.126/mi`) and weekends (`Sat $2.132/mi`, `Sun $2.127/mi`) are lowest (`Weekday $2.151/mi` vs `Weekend $2.130/mi`).
- **Day-of-Month**: Mild variation (`$2.114/mi` on day 2 to `$2.183/mi` on day 30).
- **Nov–Dec Shift & Limitation**: Daily load volume rises from `157.9`/day (`Jan–Oct`) to `196.7`/day (`Nov–Dec`), while equipment share stays nearly identical (`Dry Van 56.5%`, `Reefer 25.4%`, `Flatbed 18.1%`). Because **no labeled Nov–Dec records exist**, December holiday effects cannot be claimed as learned from labeled data and must be modeled conservatively via smooth seasonal/calendar features and/or `market_index`.

---

## 9. Critical `quote_signal` Leakage & Reliability Investigation
We investigated `quote_signal` across all `48,000` training loads and `12,000` validation loads:

- **Overall metrics (`train_test`)**:
  - `Pearson corr(quote_signal, rate_per_mile) = 0.0493`, `Spearman ρ = 0.0911`.
  - `Pearson corr(quote_signal * distance, posted_rate) = 0.8987` (heavily inflated by `distance` multiplying both sides!).
- **Month-by-Month Bimodal Regime Discovery**:

| Month | `n` | Pearson (`qs`, `rpm`) | Spearman (`qs`, `rpm`) | MedAE (`$/mi`) | MAE (`$/mi`) | MedAE (`$` rate) | `% within $0.05/mi` | Daily Regime (`<0.05` vs `>=0.05`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `2025-01` | 4,918 | +0.4467 | **+0.9625** | 0.0149 | 0.0729 | $12.70 | 96.24% | 31 Tight / 0 Shifted |
| `2025-02` | 4,337 | +0.4790 | **+0.9650** | 0.0150 | 0.0627 | $12.95 | 96.29% | 28 Tight / 0 Shifted |
| `2025-03` | 5,036 | +0.4858 | **+0.9701** | 0.0151 | 0.0664 | $12.79 | 96.11% | 31 Tight / 0 Shifted |
| `2025-04` | 4,819 | -0.4717 | **-0.9634** | 0.3222 | 0.4604 | $273.68 | 8.74% | 0 Tight / 30 Shifted |
| `2025-05` | 4,913 | -0.4592 | **-0.9679** | 0.3411 | 0.4978 | $297.14 | 8.41% | 0 Tight / 31 Shifted |
| `2025-06` | 4,783 | +0.4766 | **+0.9681** | 0.0152 | 0.0699 | $12.91 | 96.24% | 30 Tight / 0 Shifted |
| `2025-07` | 4,912 | -0.4683 | **-0.9646** | 0.3435 | 0.4938 | $293.11 | 8.04% | 0 Tight / 31 Shifted |
| `2025-08` | 4,759 | -0.0136 | **-0.0224** | 0.2331 | 0.3271 | $190.69 | 12.02% | 0 Tight / 31 Shifted |
| `2025-09` | 4,670 | +0.4814 | **+0.9665** | 0.0154 | 0.0662 | $12.92 | 96.47% | 30 Tight / 0 Shifted |
| `2025-10` | 4,853 | -0.4340 | **-0.9593** | 0.3292 | 0.4904 | $279.85 | 8.51% | 0 Tight / 31 Shifted |

- **Interpretation (Statistical Evidence vs Provenance)**:
  - While feature provenance is not explicitly documented, statistically `quote_signal` switches cleanly at exact calendar-month boundaries across three distinct regimes:
    1. **Near-exact target rate/mile proxy** (`Months 1, 2, 3, 6, 9`): Residuals lie symmetrically in `[-0.06, +0.06]` (1%–99%) for normal loads, yet miss extreme target outliers (`median |qs - rpm| = 2.78` on `<$1` or `>$4` loads).
    2. **Sign-inverted / negatively correlated mirror** (`Months 4, 5, 7, 10`): Spearman plunges to `-0.96` (`median bias -0.25 to -0.35 $/mi`).
    3. **Uncorrelated noise** (`Month 8`): Spearman `-0.022`.
  - In `validation.csv` (Nov & Dec 2025), `quote_signal` has `mean 2.0513, std 0.2198`, with **no way to know without labels** which regime applies in Nov/Dec—and **`quote_signal` is absent from `december_chart_inputs.csv`**.
  - **Recommendation**: **Exclude `quote_signal` from the primary model feature set** to prevent catastrophic regime-flip errors on `validation.csv` and ensure complete consistency with `december_chart_inputs.csv`.

---

## 10. `market_index` Distribution Shift
- **Temporal Pattern**: Exhibits a regular **7-day weekly cycle** (amplitude `~0.18–0.22`) superimposed on a multi-month seasonal wave peaking in **May–June (`mean 1.28–1.30`)** and sitting lower in **Jan (`0.927`), Sep (`0.893`), Oct (`0.958`), Nov (`0.919`), and Dec (`0.935`)**.
- **Shift**: `validation.csv` (`mean 0.9269, std 0.0741, range [0.7236, 1.0990]`) sits in the lower half of the `train_test` range (`mean 1.0834, std 0.1681, range [0.6764, 1.4678]`).
- **Within-Day Variation**: Mean within-day `std` is `0.0249` in train and `0.0248` in val; within-day deviations show near-zero correlation with `rate_per_mile` (`r = 0.0136`), `pickup_lat` (`-0.0017`), `pickup_lon` (`0.0035`), `distance` (`-0.0041`), or `equipment` (`mean ≈ 0`). Thus `market_index` behaves as a **global daily market index + small i.i.d. noise**.
- **Rate Relationship**: Positive correlation with distance+equipment-adjusted `rate_per_mile` (`r = 0.0920` overall; visually monotonic from `~1.99` to `~2.12 $/mi` for Dry Van across `market_index` quantiles).
- **Handling Missing / December Values**:
  - For `train_test` and `validation`: impute missing `market_index` (`0.78%` / `2.08%`) using **same-date median `market_index`** within each split (using `market_index` only as a date-level observed input), plus a `market_index_is_missing` flag.
  - For `december_chart_inputs.csv`: **do not fabricate future `market_index` values**; evaluate in Phase 3–4 whether a **common-feature model without `market_index`** vs a **market-index-imputed/separate December model** is cleaner and preserves a genuine model-driven December curve (noting that `market_index` is available in `validation.csv` for Dec 2025, or can be omitted in a unified common-feature model; we will test ablation impact on OOT CV in Phase 3!).

---

## 11. December Input Compatibility (`data/december_chart_inputs.csv`)
- **Schema Gap**: `december_chart_inputs.csv` contains only `['pickup', 'delivery', 'distance', 'equipment', 'weight', 'date', 'predicted_rate']`—lacking `load_id`, `pickup_lat/lon`, `delivery_lat/lon`, `market_index`, and `quote_signal`.
- **Historical Lane Baseline (`Lexington → Fort Wayne`, `Dry Van`)**:
  - `21` loads in `train_test.csv` (`distance` `350.9–378.8` mi, `mean 363.8`; `posted_rate` `$757.93–$934.37`, `mean $823.31`, `median $807.89`; `rate_per_mile` `median $2.233/mi`).
  - `6` Dry Van loads exist in `validation.csv` (`12` total on lane).
- **Compatibility Design**:
  1. **Deterministic geographic lookup** from `train_test.csv` recovers exact coordinates for `Lexington` (`36.9915, -84.9988`) and `Fort Wayne` (`41.3156, -85.3621`), since every seen city maps 1-to-1 to `(lat, lon)`.
  2. **Temporal features** (`dayofweek`, `is_weekend`, `day_of_month`, cyclical `sin/cos` of day-of-week and day-of-year/month) derive purely from `date` and generalize smoothly without manually smoothing the output.
  3. **Model architecture option to test in Phase 3**: Compare (a) a **single unified common-feature model** (excluding `quote_signal` and testing with/without `market_index`) vs (b) a **primary model using `market_index`** for `validation.csv` + a **dedicated December-compatible reduced-feature model** (without `market_index`)—selecting based on out-of-time CV ablation so neither `validation.csv` accuracy nor `december_chart_inputs.csv` integrity is compromised.

---

## 12. Recommended Data-Cleaning Strategy (Phase 4 Implementation)
1. **Do not drop target outliers blindly**: Keep all `48,000` rows in evaluation folds; experiment with Huber / MAE / sample-weighted objectives in modeling.
2. **Deterministic `weight` cleaning**:
   - Create `weight_was_negative = (weight < 0).astype(int)` and `weight_is_missing = weight.isna().astype(int)`.
   - Replace `weight = weight.abs()`.
   - Impute missing `weight` using **training-fold-only** median grouped by `equipment`.
3. **Deterministic `market_index` cleaning**:
   - Create `market_index_is_missing = market_index.isna().astype(int)`.
   - Impute missing `market_index` using **same-date median `market_index`** (fallback to training-fold global median if an entire date were missing).
4. **Drop `quote_signal` and `load_id` from model predictors**: `load_id` is a monotonic row counter; `quote_signal` is an unstable/regime-flipping target-like signal absent from December inputs.

---

## 13. Recommended Feature Engineering
1. **Distance & Nonlinear Geometry**: `distance`, `log1p(distance)`, `inv_distance = 1 / distance`, `sqrt_distance`.
2. **Spatial & Cold-Start Generalization**: `pickup_lat`, `pickup_lon`, `delivery_lat`, `delivery_lon`, `haversine_distance`, `circuity_ratio = distance / np.maximum(haversine_distance, 1.0)` (clipped or flagged for `ratio > 2.5`), `dlat`, `dlon`, `abs_dlat`, `abs_dlon`, `bearing_sin`, `bearing_cos`.
3. **Equipment & Weight Interactions**: `equipment` (one-hot / native categorical), `abs_weight`, `weight_x_distance`, `weight_per_1000`, and equipment-distance interaction terms.
4. **Regularized Out-of-Fold Encodings**: Out-of-fold smoothed target encoding (on `rate_per_mile` or residual `rate_per_mile` after distance/equipment baseline) for `pickup`, `delivery`, and `(pickup, delivery)` lane—strictly inside CV folds with heavy smoothing so rare lanes shrink toward coordinate-based predictions and unseen cities gracefully fall back to global/spatial features.
5. **Temporal Features**: `dayofweek` (plus `sin`/`cos`), `is_weekend`, `day_of_month` (`sin`/`cos`), `month` / `day_of_year` (`sin`/`cos`) — carefully avoiding ungeneralizable monotonic trends like `date_ordinal` if extrapolating into Nov–Dec.

---

## 14. Recommended Validation Strategy
**Why random splitting fails**: Random K-Fold leaks future market regimes, allows same-day `market_index` memorization, and exposes every city and nearly every lane in training—giving overly optimistic CV scores that fail on Nov–Dec (`validation.csv`), where **12.06%** of rows involve unseen cities and **12.17%** involve unseen lanes.

**Recommended Scheme**:
1. **Primary Out-of-Time (OOT) Validation**:
   - **Rolling / Expanding Temporal CV** across later months of `train_test.csv` (e.g., Fold 1: train Jan–Jun → val Jul; Fold 2: train Jan–Jul → val Aug; Fold 3: train Jan–Aug → val Sep).
   - **Untouched Final Internal Test Set**: Hold out **`2025-10-01` to `2025-10-31`** (`4,853` loads) strictly for final model selection and calibration check before retraining on full Jan–Oct (`48,000` loads).
2. **Cold-Start City & Lane Stress Test**:
   - Create a dedicated **Group/City-Holdout CV** holding out ~8 cities (`~12%` of rows) per fold—mirroring the exact `8` unseen cities (`12.06%` rows) in `validation.csv`—to verify spatial feature generalization.
3. **Metrics & Stratified Reporting**:
   - Report **MAE ($)**, **RMSE ($)**, **MAPE (%)**, and **R²**.
   - Report metrics separately on **Normal Rates (`$1.00–$4.00/mi`, 98.6%)** vs **All Loads (including `<$1` / `>$4` outliers, 100%)** so extreme outlier noise does not hide genuine improvements on normal loads.
4. **Never** use unlabeled `validation.csv` accuracy for model selection.

---

## 15. Generated Visualization Filenames (`reports/figures/`)
1. `reports/figures/01_target_distributions.png`
2. `reports/figures/02_missing_and_negative_weight.png`
3. `reports/figures/03_correlation_heatmap.png`
4. `reports/figures/04_numerical_relationships.png`
5. `reports/figures/05_categorical_analysis.png`
6. `reports/figures/06_geographic_coverage.png`
7. `reports/figures/07_temporal_trends.png`
8. `reports/figures/08_quote_signal_investigation.png`
9. `reports/figures/09_market_index_analysis.png`

---

## 16. Key Technical Risks & Unresolved Questions
1. **Cause of ~1.4% extreme target outliers (`<$1/mi` and `>$4/mi`)**: Are similar outliers present in Spotter's hidden Nov–Dec evaluation set? (If yes, RMSE will be heavily dominated by those ~1.4% rows; if no, MAE/Huber-trained models will score much better on normal loads.)
2. **Q4 Holiday / November–December Seasonality**: Since labeled data ends `2025-10-31`, Thanksgiving and Christmas rate spikes cannot be directly estimated from training labels—predictions for December will reflect smooth baseline/weekly/`market_index` patterns rather than fabricated holiday spikes.
3. **Role of `market_index` in `december_chart_inputs.csv`**: Because `market_index` is omitted from `december_chart_inputs.csv` (even though `validation.csv` contains `market_index` for `2025-12-01`..`2025-12-31`), Phase 3 must explicitly test how much `market_index` contributes to OOT accuracy and whether the December chart should use a clean reduced-feature model (no `market_index`) or a unified common-feature model.
4. **`Laredo` extrapolation**: `Laredo` (`25.50, -97.23`) is `230.2` miles south of the nearest training city (`Corpus Christi`), making it the farthest geographic extrapolation among the 8 unseen validation cities.

---

## 17. Recommended Next Steps (Phase 3)
1. Implement the **Validation Framework** (expanding temporal CV + untouched October holdout + 8-city cold-start CV) in `src/validation.py`.
2. Build **leakage-free Baseline Models** (e.g., Ridge Regression and HistGradientBoosting/LightGBM-style baseline predicting `posted_rate` and `rate_per_mile * distance`) **without `quote_signal`**, plus ablation checking `market_index` inclusion vs exclusion.
3. Verify end-to-end compatibility with `score.py` using baseline outputs (strictly as a pipeline smoke test, not final submission).
