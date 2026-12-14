"""Automated verification tests for preprocessing, feature engineering, splits, and saved models."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

import joblib
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.feature_engineering import build_features, get_feature_columns
from src.predict import load_artifacts, predict_rates
from src.preprocessing import EXCLUDED_PREDICTOR_COLUMNS, FreightPreprocessor
from src.validation import get_primary_chronological_splits


class TestFreightPipeline(unittest.TestCase):
    """Verify preprocessing, feature engineering, splits, and saved model inference."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.dev_df = pd.read_csv(ROOT_DIR / "data" / "train_test.csv")
        cls.val_df = pd.read_csv(ROOT_DIR / "data" / "validation.csv")
        cls.dec_df = pd.read_csv(ROOT_DIR / "data" / "december_chart_inputs.csv")

    def test_chronological_splits_disjoint_and_complete(self) -> None:
        tr, va, te = get_primary_chronological_splits(self.dev_df)
        self.assertEqual(len(tr) + len(va) + len(te), len(self.dev_df))
        self.assertLess(tr["date"].max(), va["date"].min())
        self.assertLess(va["date"].max(), te["date"].min())

    def test_preprocessing_cleaning_and_leakage_exclusion(self) -> None:
        prep = FreightPreprocessor().fit(self.dev_df.head(5000))
        sample = pd.DataFrame(
            [
                {
                    "load_id": "X-1",
                    "pickup": "Lexington",
                    "delivery": "UnseenCityXYZ",
                    "distance": 360.0,
                    "equipment": "Dry Van",
                    "weight": -28000.0,
                    "date": "2025-12-01",
                    "market_index": np.nan,
                    "quote_signal": 2.25,
                    "posted_rate": 850.0,
                },
                {
                    "load_id": "X-2",
                    "pickup": "Richmond",
                    "delivery": "Baltimore",
                    "distance": 275.0,
                    "equipment": "UnknownEquip",
                    "weight": np.nan,
                    "date": "2025-12-01",
                    "market_index": 0.95,
                    "quote_signal": 2.10,
                    "posted_rate": 640.0,
                },
            ]
        )
        cleaned = prep.transform(sample, include_market_index=True, allow_same_date_market_impute=True)
        self.assertEqual(cleaned.loc[0, "weight"], 28000.0)
        self.assertEqual(cleaned.loc[0, "weight_was_negative"], 1)
        self.assertEqual(cleaned.loc[1, "weight_is_missing"], 1)
        self.assertTrue(np.isfinite(cleaned["weight"]).all())
        self.assertEqual(cleaned.loc[0, "market_index"], 0.95)
        self.assertEqual(cleaned.loc[0, "market_index_is_missing"], 1)
        for col in EXCLUDED_PREDICTOR_COLUMNS:
            self.assertNotIn(col, cleaned.columns)

        X_full = build_features(cleaned, include_market_index=True)
        self.assertEqual(list(X_full.columns), get_feature_columns(True)["all"])
        self.assertFalse(X_full.isna().any().any())

    def test_saved_models_load_and_predict_positive_finite(self) -> None:
        models_dir = ROOT_DIR / "models"
        prep = FreightPreprocessor.load(models_dir / "preprocessor.joblib")
        model_full = joblib.load(models_dir / "model_full.joblib")
        model_dec = joblib.load(models_dir / "model_december.joblib")

        val_clean = prep.transform(self.val_df, include_market_index=model_full.include_market_index)
        X_val = build_features(val_clean, include_market_index=model_full.include_market_index)
        val_preds = model_full.predict(X_val)
        self.assertEqual(len(val_preds), 12_000)
        self.assertTrue(np.isfinite(val_preds).all())
        self.assertTrue((val_preds > 0).all())

        dec_clean = prep.transform(self.dec_df, include_market_index=model_dec.include_market_index, allow_same_date_market_impute=False)
        X_dec = build_features(dec_clean, include_market_index=model_dec.include_market_index)
        dec_preds = model_dec.predict(X_dec)
        self.assertEqual(len(dec_preds), 31)
        self.assertTrue(np.isfinite(dec_preds).all())
        self.assertTrue((dec_preds > 0).all())

    def test_submission_files_schema_and_reproducibility(self) -> None:
        sub_df = pd.read_csv(ROOT_DIR / "validation_predictions.csv")
        tmpl_df = pd.read_csv(ROOT_DIR / "data" / "validation_predictions_template.csv")
        self.assertEqual(list(sub_df.columns), ["load_id", "predicted_rate"])
        self.assertEqual(len(sub_df), 12_000)
        self.assertEqual(sub_df["load_id"].tolist(), tmpl_df["load_id"].tolist())
        self.assertFalse(sub_df["predicted_rate"].isna().any())
        self.assertTrue(np.isfinite(sub_df["predicted_rate"]).all())
        self.assertTrue((sub_df["predicted_rate"] > 0).all())

        dec_out = pd.read_csv(ROOT_DIR / "data" / "december_chart_inputs.csv")
        self.assertEqual(
            list(dec_out.columns),
            ["pickup", "delivery", "distance", "equipment", "weight", "date", "predicted_rate"],
        )
        self.assertEqual(len(dec_out), 31)
        self.assertFalse(dec_out["predicted_rate"].isna().any())
        self.assertTrue((dec_out["predicted_rate"] > 0).all())

        # Reproducibility check: re-run inference in-memory and compare identically
        prep, model_full, model_dec, _ = load_artifacts()
        val_repred = predict_rates(self.val_df, prep, model_full, allow_same_date_market_impute=True)
        dec_repred = predict_rates(dec_out, prep, model_dec, allow_same_date_market_impute=False)
        np.testing.assert_allclose(sub_df["predicted_rate"].to_numpy(), val_repred, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(dec_out["predicted_rate"].to_numpy(), dec_repred, rtol=1e-12, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
