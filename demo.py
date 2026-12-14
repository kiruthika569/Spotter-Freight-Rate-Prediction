"""Interactive terminal demo for the Spotter US Domestic Freight Rate Prediction model.

Reuses the saved unified CatBoost model, preprocessing pipeline, and feature
engineering pipeline via ``src/predict.py`` without retraining, modifying
batch inference behavior, or altering any saved models or submission files.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import sys
from typing import Any

from catboost import Pool
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.feature_engineering import build_features, get_feature_columns, haversine_miles
from src.modeling import FreightModelWrapper
from src.predict import load_artifacts, predict_rates
from src.preprocessing import FreightPreprocessor


EQUIPMENT_CANONICAL: dict[str, str] = {
    "dry van": "Dry Van",
    "dryvan": "Dry Van",
    "flatbed": "Flatbed",
    "reefer": "Reefer",
}

TRAIN_DISTANCE_MIN = 70.0
TRAIN_DISTANCE_MAX = 3439.8
TRAIN_WEIGHT_MIN = 5000.0
TRAIN_WEIGHT_MAX = 47500.0
TRAIN_DATE_MIN = "2025-01-01"
TRAIN_DATE_MAX = "2025-10-31"
CIRCUITY_WARN_MIN = 0.95
CIRCUITY_WARN_MAX = 2.00


def build_city_lookup(prep: FreightPreprocessor) -> dict[str, str]:
    """Build case-insensitive lookup mapping lowercase city names to canonical names."""
    return {city.strip().lower(): city for city in sorted(prep.city_coords.keys())}


def display_supported_cities(prep: FreightPreprocessor) -> None:
    """Display all supported US training cities in readable columns."""
    cities = sorted(prep.city_coords.keys())
    print(f"\n=== Supported US Domestic Training Cities ({len(cities)} Cities) ===")
    cols = 4
    rows = (len(cities) + cols - 1) // cols
    for r in range(rows):
        row_items = []
        for c in range(cols):
            idx = r + c * rows
            if idx < len(cities):
                row_items.append(f"{idx + 1:2d}. {cities[idx]:<16s}")
        print("  " + "".join(row_items))


def validate_and_warn_inputs(
    record: dict[str, Any],
    prep: FreightPreprocessor,
) -> list[str]:
    """Return warnings for out-of-range inputs or distance-coordinate inconsistencies."""
    warnings: list[str] = []

    dist = float(record["distance"])
    if dist < TRAIN_DISTANCE_MIN or dist > TRAIN_DISTANCE_MAX:
        warnings.append(
            f"Distance {dist:,.1f} mi is outside the training range "
            f"[{TRAIN_DISTANCE_MIN:,.1f}, {TRAIN_DISTANCE_MAX:,.1f}] mi."
        )

    pickup = str(record["pickup"])
    delivery = str(record["delivery"])
    if pickup in prep.city_coords and delivery in prep.city_coords:
        p_lat, p_lon = prep.city_coords[pickup]
        d_lat, d_lon = prep.city_coords[delivery]
        hav = float(haversine_miles(p_lat, p_lon, d_lat, d_lon))
        if hav > 0:
            ratio = dist / hav
            if ratio < CIRCUITY_WARN_MIN or ratio > CIRCUITY_WARN_MAX:
                warnings.append(
                    f"Entered distance ({dist:,.1f} mi) is inconsistent with straight-line "
                    f"coordinate distance ({hav:,.1f} mi; ratio={ratio:.2f}x vs typical ~1.18x)."
                )

    raw_weight = record["weight"]
    if raw_weight is None or (isinstance(raw_weight, float) and np.isnan(raw_weight)):
        warnings.append(
            "Weight is missing; it will be imputed using the training median for "
            f"'{record['equipment']}'."
        )
    else:
        w = float(raw_weight)
        if w < TRAIN_WEIGHT_MIN or w > TRAIN_WEIGHT_MAX:
            warnings.append(
                f"Weight {w:,.1f} lb is outside the positive training range "
                f"[{TRAIN_WEIGHT_MIN:,.0f}, {TRAIN_WEIGHT_MAX:,.0f}] lb."
            )

    date_str = str(record["date"])
    if date_str < TRAIN_DATE_MIN or date_str > TRAIN_DATE_MAX:
        warnings.append(
            f"Date {date_str} is outside the labeled training period "
            f"[{TRAIN_DATE_MIN}, {TRAIN_DATE_MAX}] (out-of-time extrapolation)."
        )

    return warnings


def run_single_prediction(
    record: dict[str, Any],
    prep: FreightPreprocessor,
    model: FreightModelWrapper,
) -> dict[str, Any]:
    """Run preprocessing, feature engineering, prediction, and SHAP breakdown at full precision."""
    raw_df = pd.DataFrame([record])
    cleaned_df = prep.transform(
        raw_df,
        include_market_index=model.include_market_index,
        allow_same_date_market_impute=False,
    )
    X = build_features(cleaned_df, include_market_index=model.include_market_index)

    # Full-precision internal predictions via src/predict.py
    total_rate = float(predict_rates(raw_df, prep, model, allow_same_date_market_impute=False)[0])
    pred_rpm = float(model.estimator.predict(X)[0])
    distance = float(cleaned_df.loc[0, "distance"])

    # Compute local SHAP contributions via CatBoost Pool
    cat_cols = get_feature_columns(model.include_market_index)["categorical"]
    pool = Pool(X, cat_features=cat_cols)
    shap_matrix = np.asarray(model.estimator.get_feature_importance(pool, type="ShapValues"), dtype=float)
    shap_rpm = shap_matrix[0, :-1]
    shap_reference_rpm = float(shap_matrix[0, -1])

    feature_cols = list(X.columns)
    shap_df = pd.DataFrame(
        {
            "feature": feature_cols,
            "value": [X.loc[0, c] for c in feature_cols],
            "shap_rpm": shap_rpm,
            "shap_usd": shap_rpm * distance,
        }
    )
    shap_df["abs_shap"] = shap_df["shap_rpm"].abs()
    top5 = shap_df.sort_values("abs_shap", ascending=False).head(5).drop(columns=["abs_shap"])

    return {
        "entered": record,
        "cleaned": cleaned_df.iloc[0].to_dict(),
        "shap_reference_rpm": shap_reference_rpm,
        "shap_sum_rpm": float(shap_rpm.sum()),
        "pred_rpm": pred_rpm,
        "distance": distance,
        "total_rate": total_rate,
        "top5_shap": top5,
    }


def display_result(result: dict[str, Any], warnings: list[str]) -> None:
    """Format and print estimated freight rate, SHAP contributions, and warnings."""
    print("\n" + "=" * 78)
    print("ESTIMATED US DOMESTIC FREIGHT RATE (MODEL ESTIMATE ONLY)")
    print("=" * 78)

    if warnings:
        print("\n[Warnings - Outside Training Distribution / Consistency Checks]")
        for w in warnings:
            print(f"  ! {w}")

    entered = result["entered"]
    cleaned = result["cleaned"]

    print("\n1. Entered Input Details:")
    print(f"   Pickup     : {entered['pickup']}")
    print(f"   Delivery   : {entered['delivery']}")
    print(f"   Distance   : {float(entered['distance']):,.1f} miles")
    print(f"   Equipment  : {entered['equipment']}")
    w_disp = "Missing (NaN)" if pd.isna(entered["weight"]) else f"{float(entered['weight']):,.1f} lb"
    print(f"   Weight     : {w_disp}")
    print(f"   Date       : {entered['date']}")

    print("\n2. Cleaned Input Values (After FreightPreprocessor):")
    print(
        f"   Pickup Coords  : ({cleaned['pickup_lat']:.5f}, {cleaned['pickup_lon']:.5f})\n"
        f"   Delivery Coords: ({cleaned['delivery_lat']:.5f}, {cleaned['delivery_lon']:.5f})\n"
        f"   Cleaned Weight : {cleaned['weight']:,.1f} lb "
        f"(weight_is_missing={cleaned['weight_is_missing']}, "
        f"weight_was_negative={cleaned['weight_was_negative']})\n"
        f"   Parsed Date    : {cleaned['date_dt'].strftime('%Y-%m-%d (%A)')}"
    )

    print("\n3. Estimated Freight Rate:")
    print(f"   Estimated Rate per Mile : ${result['pred_rpm']:.4f} / mile")
    print(f"   Estimated Total Rate    : ${result['total_rate']:,.2f} USD")
    print("   Note: This is a statistical model estimate, not a guaranteed market price.")

    print("\n4. Top 5 SHAP Feature Contributions:")
    for _, row in result["top5_shap"].iterrows():
        val = row["value"]
        val_str = f"{val:.4g}" if isinstance(val, (int, float, np.number)) else str(val)
        print(
            f"   - {row['feature']:20s} = {val_str:12s} | "
            f"{row['shap_rpm']:+.4f} $/mi ({row['shap_usd']:+.2f} USD)"
        )

    ref_usd = result["shap_reference_rpm"] * result["distance"]
    print("\n5. How the Estimated Rate Was Calculated:")
    print(
        f"   - CatBoost starts from the SHAP reference RPM: ${result['shap_reference_rpm']:.4f}/mi "
        f"(${ref_usd:,.2f} at {result['distance']:,.1f} mi)."
    )
    print(
        f"   - Across 127 decision trees and 33 engineered features, the net SHAP adjustment "
        f"is {result['shap_sum_rpm']:+.4f}/mi, giving ${result['pred_rpm']:.4f}/mi."
    )
    print(
        f"   - Estimated total rate = max(${result['pred_rpm']:.4f}/mi x {result['distance']:,.1f} mi, $1.00) "
        f"= ${result['total_rate']:,.2f}."
    )
    print("=" * 78)


def prompt_supported_city(
    label: str,
    city_lookup: dict[str, str],
    disallow_city: str | None = None,
) -> str:
    """Prompt until the user enters a supported training city (case-insensitive)."""
    while True:
        raw = input(label).strip()
        if not raw:
            print("  City name cannot be empty. Please enter a supported city.")
            continue
        canonical = city_lookup.get(raw.lower())
        if canonical is None:
            suggestions = [c for k, c in city_lookup.items() if raw.lower() in k][:5]
            hint = f" Did you mean: {', '.join(suggestions)}?" if suggestions else ""
            print(
                f"  '{raw}' is not one of the {len(city_lookup)} supported training cities.{hint} "
                "Please enter a supported city (use menu option 3 to view all cities)."
            )
            continue
        if disallow_city is not None and canonical.lower() == disallow_city.lower():
            print(f"  Delivery city cannot be the same as pickup city ('{disallow_city}'). Please choose another city.")
            continue
        return canonical


def prompt_positive_float(label: str) -> float:
    while True:
        raw = input(label).strip()
        try:
            val = float(raw)
            if np.isfinite(val) and val > 0:
                return val
        except ValueError:
            pass
        print("  Please enter a finite number greater than 0.")


def prompt_equipment() -> str:
    while True:
        raw = input("Equipment type (Dry Van / Flatbed / Reefer): ").strip()
        canon = EQUIPMENT_CANONICAL.get(raw.lower())
        if canon:
            return canon
        print("  Invalid equipment. Choose one of: Dry Van, Flatbed, Reefer.")


def prompt_positive_or_missing_weight() -> float:
    """Prompt for a positive numeric weight in pounds, or blank for missing-weight imputation."""
    while True:
        raw = input("Weight in pounds (positive number, or leave blank if unknown): ").strip()
        if raw == "":
            return float("nan")
        try:
            val = float(raw)
            if np.isfinite(val) and val > 0:
                return val
        except ValueError:
            pass
        print("  Please enter a positive numeric weight (> 0), or leave blank for imputation.")


def prompt_date() -> str:
    while True:
        raw = input("Date (YYYY-MM-DD): ").strip()
        try:
            datetime.strptime(raw, "%Y-%m-%d")
            return raw
        except ValueError:
            print("  Invalid date format. Please use YYYY-MM-DD (e.g., 2025-12-15).")


def get_custom_input(city_lookup: dict[str, str]) -> dict[str, Any]:
    print("\n--- Enter Custom US Domestic Freight Details ---")
    print(f"Only the {len(city_lookup)} supported training cities are accepted (case-insensitive).")
    pickup = prompt_supported_city("Pickup city: ", city_lookup)
    delivery = prompt_supported_city("Delivery city: ", city_lookup, disallow_city=pickup)
    distance = prompt_positive_float("Distance in miles: ")
    equipment = prompt_equipment()
    weight = prompt_positive_or_missing_weight()
    date_str = prompt_date()
    return {
        "pickup": pickup,
        "delivery": delivery,
        "distance": distance,
        "equipment": equipment,
        "weight": weight,
        "date": date_str,
    }


def get_predefined_december_input() -> dict[str, Any]:
    return {
        "pickup": "Lexington",
        "delivery": "Fort Wayne",
        "distance": 360.0,
        "equipment": "Dry Van",
        "weight": 32000.0,
        "date": "2025-12-15",
    }


def main() -> int:
    print("=" * 78)
    print("Spotter Freight Rate Prediction Demo (US Domestic Freight Only)")
    print("Estimates are statistical model predictions, not guaranteed market prices.")
    print("=" * 78)
    print("Loading saved CatBoost model and preprocessing artifacts...")
    prep, _, model_dec, feature_config = load_artifacts()
    city_lookup = build_city_lookup(prep)
    print(
        f"Ready: {feature_config['primary_model_name']} | "
        f"{len(feature_config['primary_features']['all'])} features | "
        f"{len(city_lookup)} supported US cities loaded."
    )

    while True:
        print("\n=== Main Menu (US Domestic Freight Rate Demo) ===")
        print("1. Enter custom freight details")
        print("2. Run predefined December prediction example (2025-12-15, Lexington -> Fort Wayne, 360 mi, Dry Van, 32,000 lb)")
        print("3. Display all 64 supported training cities")
        print("4. Exit")
        choice = input("Select an option (1-4): ").strip()

        if choice == "1":
            record = get_custom_input(city_lookup)
        elif choice == "2":
            record = get_predefined_december_input()
        elif choice == "3":
            display_supported_cities(prep)
            continue
        elif choice == "4":
            print("Exiting demo. Goodbye!")
            return 0
        else:
            print("Invalid choice. Please enter 1, 2, 3, or 4.")
            continue

        warnings = validate_and_warn_inputs(record, prep)
        result = run_single_prediction(record, prep, model_dec)
        display_result(result, warnings)


if __name__ == "__main__":
    sys.exit(main())
