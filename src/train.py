"""Model training, chronological validation, comparison, and artifact persistence.

Trains and compares:
1. Median Rate-per-Mile Baseline (grouped by equipment)
2. Ridge Regression (with distance-equipment interactions)
3. CatBoost Regressor (direct posted_rate vs rate_per_mile; RMSE, MAE, Huber)
4. XGBoost Regressor (rate_per_mile; squarederror vs pseudohubererror)

Compares both feature configurations on September 2025 validation:
- ``full``: includes ``market_index`` and ``market_index_is_missing``
- ``december_compatible``: excludes ``market_index`` (compatible with ``december_chart_inputs.csv``)

Locks the winning configuration(s) before evaluating on untouched October 2025,
runs expanding-window CV and an 8-city cold-start stress test, retrains on all
48,000 development records, saves artifacts to ``models/``, and verifies inference
consistency without writing final submission files.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

import joblib
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.evaluate import (
    evaluate_stratified,
    plot_actual_vs_predicted,
    plot_feature_importance,
    plot_model_comparison,
    plot_residuals,
)
from src.feature_engineering import build_features, get_feature_columns
from src.modeling import FreightModelWrapper, MIN_PREDICTED_RATE, MedianRPMBaseline, SEED
from src.preprocessing import FreightPreprocessor
from src.validation import (
    get_city_holdout_split,
    get_expanding_window_folds,
    get_primary_chronological_splits,
)


DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

TRAIN_PATH = DATA_DIR / "train_test.csv"
VAL_PATH = DATA_DIR / "validation.csv"
DEC_PATH = DATA_DIR / "december_chart_inputs.csv"


def make_features_for_split(
    train_df: pd.DataFrame,
    eval_dfs: list[pd.DataFrame],
    include_market_index: bool,
) -> tuple[FreightPreprocessor, pd.DataFrame, list[pd.DataFrame]]:
    """Fit preprocessor strictly on ``train_df`` and transform train + eval frames."""
    prep = FreightPreprocessor().fit(train_df)
    tr_clean = prep.transform(train_df, include_market_index=include_market_index, allow_same_date_market_impute=True)
    X_train = build_features(tr_clean, include_market_index=include_market_index)

    X_evals = []
    for ev_df in eval_dfs:
        ev_clean = prep.transform(ev_df, include_market_index=include_market_index, allow_same_date_market_impute=True)
        X_evals.append(build_features(ev_clean, include_market_index=include_market_index))
    return prep, X_train, X_evals


def flatten_stratified_metrics(
    model_label: str,
    family: str,
    feature_mode: str,
    target_mode: str,
    loss_name: str,
    fit_seconds: float,
    best_iter: int | None,
    strat: dict[str, dict[str, float]],
) -> dict[str, Any]:
    """Flatten nested evaluation dict into a single CSV-ready row."""
    row: dict[str, Any] = {
        "model_label": model_label,
        "family": family,
        "feature_mode": feature_mode,
        "target_mode": target_mode,
        "loss": loss_name,
        "fit_seconds": round(fit_seconds, 2),
        "best_iteration": best_iter,
    }
    for stratum in ("all", "normal_rate", "extreme_rate", "seen_routes", "unseen_routes"):
        m = strat.get(stratum, {})
        row[f"{stratum}_n"] = m.get("n", 0)
        row[f"{stratum}_mae"] = m.get("mae", np.nan)
        row[f"{stratum}_rmse"] = m.get("rmse", np.nan)
        row[f"{stratum}_mape"] = m.get("mape_pct", np.nan)
        row[f"{stratum}_r2"] = m.get("r2", np.nan)
    return row


def run_experiment_suite(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, tuple[FreightModelWrapper, np.ndarray]]]:
    """Compare all candidate models on the September chronological validation fold."""
    train_routes = set(zip(train_df["pickup"].astype(str), train_df["delivery"].astype(str)))
    y_train = train_df["posted_rate"].to_numpy(dtype=float)

    _, X_tr_full, [X_va_full] = make_features_for_split(train_df, [val_df], include_market_index=True)
    _, X_tr_dec, [X_va_dec] = make_features_for_split(train_df, [val_df], include_market_index=False)
    y_val = val_df["posted_rate"].to_numpy(dtype=float)

    specs: list[tuple[str, str, str, str, str, dict[str, Any]]] = [
        # Baseline & Ridge (Full)
        ("Median RPM Baseline", "baseline", "full", "rate_per_mile", "median", {}),
        ("Ridge (Direct Rate, Full)", "ridge", "full", "posted_rate", "l2", {"alpha": 15.0}),
        ("Ridge (RPM*dist, Full)", "ridge", "full", "rate_per_mile", "l2", {"alpha": 15.0}),
        # CatBoost (Full)
        ("CatBoost (Direct RMSE, Full)", "catboost", "full", "posted_rate", "RMSE", {"loss_function": "RMSE"}),
        ("CatBoost (RPM RMSE, Full)", "catboost", "full", "rate_per_mile", "RMSE", {"loss_function": "RMSE"}),
        ("CatBoost (RPM MAE, Full)", "catboost", "full", "rate_per_mile", "MAE", {"loss_function": "MAE"}),
        ("CatBoost (RPM Huber, Full)", "catboost", "full", "rate_per_mile", "Huber:0.25", {"loss_function": "Huber:delta=0.25"}),
        # XGBoost (Full)
        ("XGBoost (RPM RMSE, Full)", "xgboost", "full", "rate_per_mile", "squarederror", {"objective": "reg:squarederror", "eval_metric": "rmse"}),
        ("XGBoost (RPM Huber, Full)", "xgboost", "full", "rate_per_mile", "pseudohuber:0.25", {"objective": "reg:pseudohubererror", "huber_slope": 0.25, "eval_metric": "mae"}),
        # December-Compatible (No market_index) counterparts
        ("Ridge (RPM*dist, DecCompat)", "ridge", "december_compatible", "rate_per_mile", "l2", {"alpha": 15.0}),
        ("CatBoost (RPM RMSE, DecCompat)", "catboost", "december_compatible", "rate_per_mile", "RMSE", {"loss_function": "RMSE"}),
        ("CatBoost (RPM MAE, DecCompat)", "catboost", "december_compatible", "rate_per_mile", "MAE", {"loss_function": "MAE"}),
        ("CatBoost (RPM Huber, DecCompat)", "catboost", "december_compatible", "rate_per_mile", "Huber:0.25", {"loss_function": "Huber:delta=0.25"}),
        ("XGBoost (RPM RMSE, DecCompat)", "xgboost", "december_compatible", "rate_per_mile", "squarederror", {"objective": "reg:squarederror", "eval_metric": "rmse"}),
        ("XGBoost (RPM Huber, DecCompat)", "xgboost", "december_compatible", "rate_per_mile", "pseudohuber:0.25", {"objective": "reg:pseudohubererror", "huber_slope": 0.25, "eval_metric": "mae"}),
    ]

    records: list[dict[str, Any]] = []
    fitted_cache: dict[str, tuple[FreightModelWrapper, np.ndarray]] = {}

    for label, family, fmode, tmode, loss_name, params in specs:
        X_tr = X_tr_full if fmode == "full" else X_tr_dec
        X_va = X_va_full if fmode == "full" else X_va_dec

        t0 = time.perf_counter()
        wrapper = FreightModelWrapper(
            model_name=label,
            family=family,
            feature_mode=fmode,
            target_mode=tmode,
            params=params,
        )
        wrapper.fit(X_tr, y_train, X_va, y_val)
        preds = wrapper.predict(X_va)
        elapsed = time.perf_counter() - t0

        strat = evaluate_stratified(val_df, preds, train_routes=train_routes)
        records.append(
            flatten_stratified_metrics(
                model_label=label,
                family=family,
                feature_mode=fmode,
                target_mode=tmode,
                loss_name=loss_name,
                fit_seconds=elapsed,
                best_iter=wrapper.best_iteration,
                strat=strat,
            )
        )
        fitted_cache[label] = (wrapper, preds)
        print(
            f"  [{label:34s}] All MAE=${strat['all']['mae']:7.2f} RMSE=${strat['all']['rmse']:7.2f} "
            f"| Normal MAE=${strat['normal_rate']['mae']:6.2f} RMSE=${strat['normal_rate']['rmse']:6.2f} "
            f"R2={strat['all']['r2']:.4f} ({elapsed:.1f}s, iter={wrapper.best_iteration})"
        )

    return pd.DataFrame(records), fitted_cache


def select_best_models(comp_df: pd.DataFrame) -> tuple[str, str, bool]:
    """Select best full-feature and December-compatible models using balanced OOT criteria.

    Selection rule: rank models primarily by Normal-Rate MAE & RMSE (so extreme
    target outliers do not distort selection) plus All-Load MAE & RMSE on September.
    Decide whether a unified December-compatible model is competitive (within 1.5%
    Normal-Rate MAE & All-Load MAE of the best full-feature model) or if separate
    full vs reduced models are justified.
    """
    full_df = comp_df[comp_df["feature_mode"] == "full"].copy()
    dec_df = comp_df[comp_df["feature_mode"] == "december_compatible"].copy()

    # Composite rank on September validation (lower is better)
    for sub in (full_df, dec_df):
        sub["rank_score"] = (
            sub["all_mae"].rank()
            + sub["all_rmse"].rank()
            + sub["normal_rate_mae"].rank()
            + sub["normal_rate_rmse"].rank()
        )

    best_full_row = full_df.sort_values(["rank_score", "normal_rate_mae", "all_mae"]).iloc[0]
    best_dec_row = dec_df.sort_values(["rank_score", "normal_rate_mae", "all_mae"]).iloc[0]

    mae_gap_pct = (best_dec_row["all_mae"] - best_full_row["all_mae"]) / best_full_row["all_mae"] * 100.0
    norm_gap_pct = (
        (best_dec_row["normal_rate_mae"] - best_full_row["normal_rate_mae"])
        / best_full_row["normal_rate_mae"]
        * 100.0
    )
    use_unified = (mae_gap_pct <= 1.5) and (norm_gap_pct <= 1.5)
    print(
        f"\nFull vs DecCompat gap: All-MAE {mae_gap_pct:+.2f}%, Normal-MAE {norm_gap_pct:+.2f}% -> "
        f"{'UNIFIED model selected' if use_unified else 'SEPARATE Full + DecCompat models selected'}"
    )
    return str(best_full_row["model_label"]), str(best_dec_row["model_label"]), bool(use_unified)


def run_expanding_cv_and_cold_start(
    dev_df: pd.DataFrame,
    selected_spec: FreightModelWrapper,
    dec_spec: FreightModelWrapper,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run 3-fold expanding temporal CV and 8-city cold-start stress test."""
    print("\n--- Expanding-Window Temporal CV (Jul, Aug, Sep) ---")
    folds = get_expanding_window_folds(dev_df)
    cv_rows = []
    for fold in folds:
        tr_routes = set(zip(fold.train_df["pickup"].astype(str), fold.train_df["delivery"].astype(str)))
        y_tr = fold.train_df["posted_rate"].to_numpy(dtype=float)
        y_ev = fold.eval_df["posted_rate"].to_numpy(dtype=float)

        for tag, spec in [("Full", selected_spec), ("DecCompat", dec_spec)]:
            _, X_tr, [X_ev] = make_features_for_split(
                fold.train_df, [fold.eval_df], include_market_index=spec.include_market_index
            )
            m = FreightModelWrapper(
                model_name=spec.model_name,
                family=spec.family,
                feature_mode=spec.feature_mode,
                target_mode=spec.target_mode,
                params=dict(spec.params),
            )
            m.fit(X_tr, y_tr, X_ev, y_ev)
            preds = m.predict(X_ev)
            strat = evaluate_stratified(fold.eval_df, preds, train_routes=tr_routes)
            cv_rows.append(
                {
                    "fold": fold.name,
                    "config": tag,
                    "train_n": len(fold.train_df),
                    "eval_n": len(fold.eval_df),
                    "all_mae": strat["all"]["mae"],
                    "all_rmse": strat["all"]["rmse"],
                    "all_r2": strat["all"]["r2"],
                    "normal_mae": strat["normal_rate"]["mae"],
                    "normal_rmse": strat["normal_rate"]["rmse"],
                    "best_iter": m.best_iteration,
                }
            )
            print(
                f"  {fold.name} [{tag:9s}]: All MAE=${strat['all']['mae']:.2f}, "
                f"Normal MAE=${strat['normal_rate']['mae']:.2f}, R2={strat['all']['r2']:.4f}"
            )

    print("\n--- Bounded 8-City Cold-Start Stress Test (Train Jan-Aug w/o 8 cities -> Eval Sep) ---")
    train_df, val_df, _ = get_primary_chronological_splits(dev_df)
    tr_filtered, val_copy, is_cold_mask, holdout_cities = get_city_holdout_split(
        train_df, val_df, n_holdout_cities=8, seed=SEED
    )
    print(f"Held-out cities ({len(holdout_cities)}): {holdout_cities}")
    print(f"Filtered train rows: {len(tr_filtered):,} | Sep cold-start rows: {is_cold_mask.sum():,} / {len(val_copy):,}")

    _, X_tr_cs, [X_va_cs] = make_features_for_split(
        tr_filtered, [val_copy], include_market_index=selected_spec.include_market_index
    )
    cs_model = FreightModelWrapper(
        model_name=selected_spec.model_name,
        family=selected_spec.family,
        feature_mode=selected_spec.feature_mode,
        target_mode=selected_spec.target_mode,
        params=dict(selected_spec.params),
    )
    cs_model.fit(
        X_tr_cs,
        tr_filtered["posted_rate"].to_numpy(dtype=float),
        X_va_cs,
        val_copy["posted_rate"].to_numpy(dtype=float),
    )
    cs_preds = cs_model.predict(X_va_cs)

    cs_seen_strat = evaluate_stratified(val_copy.loc[~is_cold_mask], cs_preds[~is_cold_mask.to_numpy()])
    cs_unseen_strat = evaluate_stratified(val_copy.loc[is_cold_mask], cs_preds[is_cold_mask.to_numpy()])
    cs_df = pd.DataFrame(
        [
            {"segment": "Seen Cities (Sep)", **cs_seen_strat["all"], "normal_mae": cs_seen_strat["normal_rate"]["mae"], "normal_rmse": cs_seen_strat["normal_rate"]["rmse"]},
            {"segment": "Unseen 8 Cities (Sep)", **cs_unseen_strat["all"], "normal_mae": cs_unseen_strat["normal_rate"]["mae"], "normal_rmse": cs_unseen_strat["normal_rate"]["rmse"]},
        ]
    )
    print(cs_df.round(3).to_string(index=False))
    return pd.DataFrame(cv_rows), cs_df


def retrain_on_full_dev(
    dev_df: pd.DataFrame,
    spec: FreightModelWrapper,
    fixed_iterations: int,
) -> tuple[FreightPreprocessor, FreightModelWrapper]:
    """Retrain locked configuration on all 48,000 development rows using fixed iterations."""
    prep, X_full, _ = make_features_for_split(dev_df, [], include_market_index=spec.include_market_index)
    params = dict(spec.params)
    if spec.family == "catboost":
        params["iterations"] = fixed_iterations
    elif spec.family == "xgboost":
        params["n_estimators"] = fixed_iterations

    final_model = FreightModelWrapper(
        model_name=spec.model_name,
        family=spec.family,
        feature_mode=spec.feature_mode,
        target_mode=spec.target_mode,
        params=params,
        best_iteration=fixed_iterations,
    )
    final_model.fit(X_full, dev_df["posted_rate"].to_numpy(dtype=float))
    return prep, final_model


def verify_saved_artifacts(
    models_dir: Path,
    dev_df: pd.DataFrame,
    val_df: pd.DataFrame,
    dec_df: pd.DataFrame,
    use_unified: bool,
) -> dict[str, Any]:
    """Verify saved artifacts load cleanly and handle edge cases & missing December cols."""
    prep = FreightPreprocessor.load(models_dir / "preprocessor.joblib")
    model_full = joblib.load(models_dir / "model_full.joblib")
    model_dec = joblib.load(models_dir / "model_december.joblib")

    # 1. Check preprocessing consistency on train_test sample with negative & missing weight
    neg_sample = dev_df[dev_df["weight"] < 0].head(10)
    miss_sample = dev_df[dev_df["weight"].isna()].head(10)
    cleaned_neg = prep.transform(neg_sample, include_market_index=model_full.include_market_index)
    cleaned_miss = prep.transform(miss_sample, include_market_index=model_full.include_market_index)
    assert (cleaned_neg["weight"] > 0).all(), "Negative weights were not converted to positive!"
    assert (cleaned_neg["weight_was_negative"] == 1).all(), "weight_was_negative flag missing!"
    assert cleaned_miss["weight"].notna().all(), "Missing weights were not imputed!"
    assert (cleaned_miss["weight_is_missing"] == 1).all(), "weight_is_missing flag missing!"

    # 2. Check leakage columns excluded
    for forbidden in ("quote_signal", "load_id", "posted_rate", "rate_per_mile"):
        assert forbidden not in cleaned_neg.columns, f"Forbidden column {forbidden} leaked into preprocessed output!"

    # 3. Run inference in-memory on 12,000 validation.csv rows (unseen cities & missing values)
    val_clean = prep.transform(val_df, include_market_index=model_full.include_market_index, allow_same_date_market_impute=True)
    X_val = build_features(val_clean, include_market_index=model_full.include_market_index)
    val_preds = model_full.predict(X_val)
    assert len(val_preds) == 12_000, f"Expected 12,000 predictions, got {len(val_preds)}"
    assert np.isfinite(val_preds).all() and (val_preds > 0).all(), "Non-finite or non-positive validation predictions!"

    # 4. Run inference in-memory on 31 december_chart_inputs.csv rows
    dec_clean = prep.transform(dec_df, include_market_index=model_dec.include_market_index, allow_same_date_market_impute=False)
    X_dec = build_features(dec_clean, include_market_index=model_dec.include_market_index)
    dec_preds = model_dec.predict(X_dec)
    assert len(dec_preds) == 31, f"Expected 31 December predictions, got {len(dec_preds)}"
    assert np.isfinite(dec_preds).all() and (dec_preds > 0).all(), "Non-finite or non-positive December predictions!"

    summary = {
        "unified_model": use_unified,
        "validation_pred_count": int(len(val_preds)),
        "validation_pred_min": round(float(val_preds.min()), 2),
        "validation_pred_median": round(float(np.median(val_preds)), 2),
        "validation_pred_max": round(float(val_preds.max()), 2),
        "december_pred_count": int(len(dec_preds)),
        "december_pred_min": round(float(dec_preds.min()), 2),
        "december_pred_median": round(float(np.median(dec_preds)), 2),
        "december_pred_max": round(float(dec_preds.max()), 2),
        "all_checks_passed": True,
    }
    print("\n--- Verification Checks Passed ---")
    print(json.dumps(summary, indent=2))
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Train, evaluate, select, and save Freight Rate models.")
    parser.add_argument(
        "--retrain-only",
        action="store_true",
        help="Re-run locked model plots, full-data retrain, and verification from saved comparison CSV.",
    )
    args = parser.parse_args()

    t_start = time.perf_counter()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    dev_df = pd.read_csv(TRAIN_PATH)
    val_external_df = pd.read_csv(VAL_PATH)
    dec_df = pd.read_csv(DEC_PATH)

    # 1. Chronological Split
    train_df, sep_val_df, oct_test_df = get_primary_chronological_splits(dev_df)
    print("=" * 84)
    print("CHRONOLOGICAL SPLIT DETAILS")
    print("=" * 84)
    for name, part in [("Train", train_df), ("Sep Validation", sep_val_df), ("Oct Internal Test", oct_test_df)]:
        print(f"  {name:18s}: {len(part):6,} rows | {part['date'].min()} to {part['date'].max()}")

    comp_path = REPORTS_DIR / "model_comparison.csv"
    if args.retrain_only:
        comp_df = pd.read_csv(comp_path)
        plot_model_comparison(comp_df, FIGURES_DIR / "10_model_comparison.png")
        best_full_name, best_dec_name, use_unified = select_best_models(comp_df)
        target_name = best_dec_name if use_unified else best_full_name
        row = comp_df[comp_df["model_label"] == target_name].iloc[0]
        _, X_tr_sel, [X_va_sel] = make_features_for_split(
            train_df, [sep_val_df], include_market_index=(row["feature_mode"] == "full")
        )
        primary_spec = FreightModelWrapper(
            model_name=str(row["model_label"]),
            family=str(row["family"]),
            feature_mode=str(row["feature_mode"]),
            target_mode=str(row["target_mode"]),
            params={"loss_function": str(row["loss"])} if row["family"] == "catboost" else {},
        )
        primary_spec.fit(
            X_tr_sel,
            train_df["posted_rate"].to_numpy(dtype=float),
            X_va_sel,
            sep_val_df["posted_rate"].to_numpy(dtype=float),
        )
        dec_spec = primary_spec if use_unified else primary_spec
        meta_existing = json.loads((MODELS_DIR / "training_metadata.json").read_text(encoding="utf-8"))
        prior_runtime = meta_existing.get("total_runtime_seconds")
    else:
        prior_runtime = None
        # 2. Model Comparison on September Validation
        print("\n" + "=" * 84)
        print("MODEL COMPARISON ON SEPTEMBER 2025 VALIDATION")
        print("=" * 84)
        comp_df, fitted_cache = run_experiment_suite(train_df, sep_val_df)
        comp_df.to_csv(comp_path, index=False)
        print(f"\nSaved model comparison table: {comp_path}")

        plot_model_comparison(comp_df, FIGURES_DIR / "10_model_comparison.png")

        # 3. Lock Winning Model Configuration(s) BEFORE Touching October
        best_full_name, best_dec_name, use_unified = select_best_models(comp_df)
        locked_full_spec = fitted_cache[best_full_name][0]
        locked_dec_spec = fitted_cache[best_dec_name][0]

        # If unified is competitive, use the December-compatible model for both!
        primary_spec = locked_dec_spec if use_unified else locked_full_spec
        dec_spec = locked_dec_spec

        # 4. Expanding CV & Cold-Start Stress Test
        cv_df, cs_df = run_expanding_cv_and_cold_start(dev_df, locked_full_spec, locked_dec_spec)
        cv_df.to_csv(REPORTS_DIR / "expanding_cv_results.csv", index=False)
        cs_df.to_csv(REPORTS_DIR / "cold_start_stress_test.csv", index=False)

    print(f"\nLOCKED PRIMARY MODEL : {primary_spec.model_name}")
    print(f"LOCKED DECEMBER MODEL: {dec_spec.model_name}")

    # 5. Untouched October Internal Test Evaluation (ONE-SHOT)
    print("\n" + "=" * 84)
    print("UNTOUCHED OCTOBER 2025 INTERNAL TEST EVALUATION")
    print("=" * 84)
    train_routes = set(zip(train_df["pickup"].astype(str), train_df["delivery"].astype(str)))
    _, X_tr_p, [X_oct_p] = make_features_for_split(
        train_df, [oct_test_df], include_market_index=primary_spec.include_market_index
    )
    oct_preds = primary_spec.predict(X_oct_p)
    oct_strat = evaluate_stratified(oct_test_df, oct_preds, train_routes=train_routes)
    for k, m in oct_strat.items():
        print(
            f"  {k:14s}: n={m['n']:5,}, MAE=${m['mae']:7.2f}, RMSE=${m['rmse']:7.2f}, "
            f"MAPE={m['mape_pct']:6.2f}%, R2={m['r2']:.4f}"
        )

    oct_dec_strat = None
    if not use_unified:
        _, _, [X_oct_d] = make_features_for_split(
            train_df, [oct_test_df], include_market_index=dec_spec.include_market_index
        )
        oct_dec_preds = dec_spec.predict(X_oct_d)
        oct_dec_strat = evaluate_stratified(oct_test_df, oct_dec_preds, train_routes=train_routes)
        print("\n  [December-Compatible Reduced Model on October Test]:")
        for k, m in oct_dec_strat.items():
            print(
                f"    {k:14s}: n={m['n']:5,}, MAE=${m['mae']:7.2f}, RMSE=${m['rmse']:7.2f}, "
                f"MAPE={m['mape_pct']:6.2f}%, R2={m['r2']:.4f}"
            )

    # Diagnostic plots on untouched October internal test set
    plot_actual_vs_predicted(
        oct_test_df["posted_rate"],
        oct_preds,
        oct_test_df["distance"],
        f"October Internal Test: Actual vs Predicted ({primary_spec.model_name})",
        FIGURES_DIR / "11_actual_vs_predicted.png",
    )
    plot_residuals(
        oct_test_df["posted_rate"],
        oct_preds,
        oct_test_df["distance"],
        f"October Internal Test: Residual Diagnostics ({primary_spec.model_name})",
        FIGURES_DIR / "12_residual_distribution.png",
    )
    feat_cols = get_feature_columns(primary_spec.include_market_index)["all"]
    imp = primary_spec.get_feature_importance(feat_cols)
    if imp is not None:
        plot_feature_importance(
            feat_cols,
            imp,
            f"Top 20 Feature Importances ({primary_spec.model_name})",
            FIGURES_DIR / "13_feature_importance.png",
        )

    # 6. Retrain Locked Configuration(s) on Full 48,000 Development Records
    print("\n" + "=" * 84)
    print("RETRAINING LOCKED MODEL(S) ON FULL 48,000 DEVELOPMENT ROWS")
    print("=" * 84)
    # Scale best_iteration proportionally from Jan-Aug (38,477 rows) -> full dev (48,000 rows)
    scale_factor = len(dev_df) / len(train_df)
    full_iters = max(int(round((primary_spec.best_iteration or 102) * scale_factor)), 1)
    prep_full, final_primary = retrain_on_full_dev(dev_df, primary_spec, fixed_iterations=full_iters)
    prep_full.save(MODELS_DIR)
    joblib.dump(final_primary, MODELS_DIR / "model_full.joblib")

    if use_unified:
        joblib.dump(final_primary, MODELS_DIR / "model_december.joblib")
        dec_iters = full_iters
    else:
        dec_iters = max(int(round((dec_spec.best_iteration or 102) * scale_factor)), 1)
        _, final_dec = retrain_on_full_dev(dev_df, dec_spec, fixed_iterations=dec_iters)
        joblib.dump(final_dec, MODELS_DIR / "model_december.joblib")

    feature_config = {
        "unified_model": use_unified,
        "primary_model_name": primary_spec.model_name,
        "primary_include_market_index": primary_spec.include_market_index,
        "primary_features": get_feature_columns(primary_spec.include_market_index),
        "december_model_name": dec_spec.model_name,
        "december_include_market_index": dec_spec.include_market_index,
        "december_features": get_feature_columns(dec_spec.include_market_index),
        "excluded_columns": ["load_id", "quote_signal", "posted_rate", "rate_per_mile", "log_posted_rate", "predicted_rate"],
    }
    (MODELS_DIR / "feature_config.json").write_text(json.dumps(feature_config, indent=2), encoding="utf-8")

    # 7. Verify Saved Artifacts
    verif = verify_saved_artifacts(MODELS_DIR, dev_df, val_external_df, dec_df, use_unified=use_unified)

    total_runtime = round(time.perf_counter() - t_start, 2)
    metadata = {
        "seed": SEED,
        "total_runtime_seconds": prior_runtime if prior_runtime is not None else total_runtime,
        "retrain_refresh_seconds": total_runtime if prior_runtime is not None else None,
        "unified_model": use_unified,
        "selected_primary": {
            "name": primary_spec.model_name,
            "family": primary_spec.family,
            "feature_mode": primary_spec.feature_mode,
            "target_mode": primary_spec.target_mode,
            "params": final_primary.params,
            "sep_best_iteration": primary_spec.best_iteration,
            "full_retrain_iterations": full_iters,
        },
        "selected_december": {
            "name": dec_spec.model_name,
            "family": dec_spec.family,
            "feature_mode": dec_spec.feature_mode,
            "target_mode": dec_spec.target_mode,
            "sep_best_iteration": dec_spec.best_iteration,
            "full_retrain_iterations": dec_iters,
        },
        "october_internal_test_primary": oct_strat,
        "october_internal_test_december": oct_dec_strat,
        "verification": verif,
    }
    (MODELS_DIR / "training_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"\nCompleted Phase 3-5 pipeline in {total_runtime:.2f}s.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
