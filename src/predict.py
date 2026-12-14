"""Final inference script for Spotter Freight Rate Prediction Challenge.

Loads the saved unified CatBoost model and preprocessing artifacts from
``models/``, applies the exact training preprocessing and feature engineering
pipelines, and generates:
1. ``validation_predictions.csv`` (12,000 rows mapped by ``load_id``)
2. ``data/december_chart_inputs.csv`` (31 daily rows with ``predicted_rate`` filled)

Original root assessment datasets and ``score.py`` are never modified.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import joblib
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.feature_engineering import build_features
from src.modeling import FreightModelWrapper
from src.preprocessing import FreightPreprocessor


DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"

VALIDATION_INPUT_PATH = DATA_DIR / "validation.csv"
VALIDATION_TEMPLATE_PATH = DATA_DIR / "validation_predictions_template.csv"
VALIDATION_OUTPUT_PATH = ROOT_DIR / "validation_predictions.csv"
DECEMBER_PATH = DATA_DIR / "december_chart_inputs.csv"
DEV_DATA_PATH = DATA_DIR / "train_test.csv"


def load_artifacts(
    models_dir: Path = MODELS_DIR,
) -> tuple[FreightPreprocessor, FreightModelWrapper, FreightModelWrapper, dict]:
    """Load saved preprocessor, primary/December models, and feature configuration."""
    prep = FreightPreprocessor.load(models_dir / "preprocessor.joblib")
    model_full = joblib.load(models_dir / "model_full.joblib")
    model_dec = joblib.load(models_dir / "model_december.joblib")
    feature_config = json.loads((models_dir / "feature_config.json").read_text(encoding="utf-8"))
    return prep, model_full, model_dec, feature_config


def predict_rates(
    df: pd.DataFrame,
    prep: FreightPreprocessor,
    model: FreightModelWrapper,
    allow_same_date_market_impute: bool = True,
) -> np.ndarray:
    """Run deterministic preprocessing, feature engineering, and rate prediction."""
    cleaned = prep.transform(
        df,
        include_market_index=model.include_market_index,
        allow_same_date_market_impute=allow_same_date_market_impute,
    )
    X = build_features(cleaned, include_market_index=model.include_market_index)
    preds = model.predict(X)
    if not np.isfinite(preds).all() or (preds <= 0).any():
        raise ValueError("Model produced non-finite or non-positive rate predictions.")
    return preds.astype(float)


def summarize_predictions(values: pd.Series | np.ndarray, label: str) -> dict[str, float | int]:
    """Compute exact summary and sanity statistics for a prediction vector."""
    s = pd.Series(values, dtype=float)
    stats = {
        "label": label,
        "count": int(len(s)),
        "missing_count": int(s.isna().sum()),
        "nonpositive_count": int((s <= 0).sum()),
        "min": float(s.min()),
        "max": float(s.max()),
        "mean": float(s.mean()),
        "median": float(s.median()),
        "std": float(s.std(ddof=1)),
    }
    return stats


def generate_validation_predictions(
    prep: FreightPreprocessor,
    model: FreightModelWrapper,
) -> pd.DataFrame:
    """Generate and validate ``validation_predictions.csv`` mapped strictly by ``load_id``."""
    val_df = pd.read_csv(VALIDATION_INPUT_PATH)
    template_df = pd.read_csv(VALIDATION_TEMPLATE_PATH)

    preds = predict_rates(val_df, prep, model, allow_same_date_market_impute=True)
    pred_map = dict(zip(val_df["load_id"].astype(str), preds))

    out_df = pd.DataFrame({"load_id": template_df["load_id"].astype(str)})
    out_df["predicted_rate"] = out_df["load_id"].map(pred_map)

    # Strict schema and integrity checks
    assert list(out_df.columns) == ["load_id", "predicted_rate"], "Invalid column order"
    assert len(out_df) == 12_000, f"Expected 12,000 rows, got {len(out_df)}"
    assert out_df["load_id"].isna().sum() == 0 and not out_df["load_id"].duplicated().any()
    assert out_df["predicted_rate"].isna().sum() == 0
    assert np.isfinite(out_df["predicted_rate"]).all() and (out_df["predicted_rate"] > 0).all()

    out_df.to_csv(VALIDATION_OUTPUT_PATH, index=False)
    return out_df


def generate_december_predictions(
    prep: FreightPreprocessor,
    model: FreightModelWrapper,
) -> pd.DataFrame:
    """Predict all 31 rows in ``data/december_chart_inputs.csv`` without altering inputs."""
    dec_df = pd.read_csv(DECEMBER_PATH)
    expected_cols = ["pickup", "delivery", "distance", "equipment", "weight", "date", "predicted_rate"]
    assert list(dec_df.columns) == expected_cols, f"Unexpected December columns: {list(dec_df.columns)}"

    preds = predict_rates(dec_df, prep, model, allow_same_date_market_impute=False)
    out_df = dec_df.copy()
    out_df["predicted_rate"] = preds

    assert len(out_df) == 31, f"Expected 31 December rows, got {len(out_df)}"
    assert (out_df["pickup"] == "Lexington").all()
    assert (out_df["delivery"] == "Fort Wayne").all()
    assert np.isclose(out_df["distance"], 360).all()
    assert (out_df["equipment"] == "Dry Van").all()
    assert np.isclose(out_df["weight"], 32000).all()
    assert np.isfinite(out_df["predicted_rate"]).all() and (out_df["predicted_rate"] > 0).all()

    out_df.to_csv(DECEMBER_PATH, index=False)
    return out_df


def main() -> int:
    t0 = time.perf_counter()
    prep, model_full, model_dec, feature_config = load_artifacts()
    print(
        f"Loaded model: {feature_config['primary_model_name']} | "
        f"unified={feature_config['unified_model']} | "
        f"features={len(feature_config['primary_features']['all'])}"
    )

    val_out = generate_validation_predictions(prep, model_full)
    dec_out = generate_december_predictions(prep, model_dec)

    val_stats = summarize_predictions(val_out["predicted_rate"], "validation_predictions.csv")
    dec_stats = summarize_predictions(dec_out["predicted_rate"], "data/december_chart_inputs.csv")

    print("\n--- Validation Prediction Summary ---")
    print(json.dumps(val_stats, indent=2))
    print("\n--- December Prediction Summary ---")
    print(json.dumps(dec_stats, indent=2))

    # Historical lane context from development data
    if DEV_DATA_PATH.is_file():
        dev_df = pd.read_csv(DEV_DATA_PATH)
        hist = dev_df[
            (dev_df["pickup"] == "Lexington")
            & (dev_df["delivery"] == "Fort Wayne")
            & (dev_df["equipment"] == "Dry Van")
        ]
        print(
            f"\nHistorical Lexington -> Fort Wayne (Dry Van, n={len(hist)}): "
            f"mean=${hist['posted_rate'].mean():.2f}, median=${hist['posted_rate'].median():.2f}, "
            f"min=${hist['posted_rate'].min():.2f}, max=${hist['posted_rate'].max():.2f}, "
            f"mean_dist={hist['distance'].mean():.1f} mi"
        )

    elapsed = time.perf_counter() - t0
    print(f"\nGenerated outputs in {elapsed:.2f}s:")
    print(f"  - {VALIDATION_OUTPUT_PATH}")
    print(f"  - {DECEMBER_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
