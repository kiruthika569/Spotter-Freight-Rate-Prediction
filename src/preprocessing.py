"""Reusable, leakage-free data preprocessing for Freight Rate Prediction.

Implements deterministic cleaning and imputation rules established in Phase 2:
- Converts negative weights to ``abs(weight)`` and records ``weight_was_negative``.
- Records ``weight_is_missing`` and imputes missing weights with training-only
  equipment-specific medians (falling back to global training median).
- Records ``market_index_is_missing`` and imputes missing ``market_index`` using
  same-date observed feature medians (when legitimately available at inference
  time) with a training-only global median fallback.
- Fits a deterministic ``city -> (lat, lon)`` coordinate lookup from training
  data to recover missing coordinates (e.g., in ``december_chart_inputs.csv``).
- Excludes ``load_id``, ``quote_signal``, ``posted_rate``, ``rate_per_mile``,
  and any target-derived columns from model predictors.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd


EXCLUDED_PREDICTOR_COLUMNS: tuple[str, ...] = (
    "load_id",
    "quote_signal",  # Excluded: severe monthly regime flips (+0.97 to -0.97 Spearman) & absent in December inputs
    "posted_rate",
    "rate_per_mile",
    "log_posted_rate",
    "predicted_rate",
)

CATEGORICAL_COLUMNS: tuple[str, ...] = ("equipment", "pickup", "delivery")


@dataclass
class FreightPreprocessor:
    """Stateful preprocessor fitted strictly on training data."""

    equipment_weight_medians: dict[str, float] = field(default_factory=dict)
    global_weight_median: float = 31400.0
    global_market_index_median: float = 1.05
    city_coords: dict[str, tuple[float, float]] = field(default_factory=dict)
    global_lat_median: float = 35.5
    global_lon_median: float = -90.9
    known_categories: dict[str, list[str]] = field(default_factory=dict)
    is_fitted: bool = False

    def fit(self, df: pd.DataFrame) -> "FreightPreprocessor":
        """Fit imputation medians and city-coordinate lookup on training rows only."""
        work = df.copy()
        for col in CATEGORICAL_COLUMNS:
            if col in work.columns:
                work[col] = work[col].fillna("UNKNOWN").astype(str).str.strip()
                self.known_categories[col] = sorted(work[col].unique().tolist())

        # Clean weight on training data using abs() before computing medians
        weights = pd.to_numeric(work["weight"], errors="coerce").abs()
        self.global_weight_median = float(weights.median())
        eq_medians = (
            work.assign(_clean_weight=weights)
            .groupby("equipment")["_clean_weight"]
            .median()
            .dropna()
            .to_dict()
        )
        self.equipment_weight_medians = {str(k): float(v) for k, v in eq_medians.items()}

        # Global market_index fallback from training data
        if "market_index" in work.columns:
            mi = pd.to_numeric(work["market_index"], errors="coerce")
            if mi.notna().any():
                self.global_market_index_median = float(mi.median())

        # Deterministic city -> (lat, lon) lookup from training data
        coord_frames = []
        for prefix in ("pickup", "delivery"):
            lat_col = f"{prefix}_lat"
            lon_col = f"{prefix}_lon"
            if {prefix, lat_col, lon_col}.issubset(work.columns):
                sub = work[[prefix, lat_col, lon_col]].rename(
                    columns={prefix: "city", lat_col: "lat", lon_col: "lon"}
                )
                coord_frames.append(sub)
        if coord_frames:
            all_coords = pd.concat(coord_frames, ignore_index=True).dropna()
            city_grouped = all_coords.groupby("city")[["lat", "lon"]].median()
            self.city_coords = {
                str(city): (float(row["lat"]), float(row["lon"]))
                for city, row in city_grouped.iterrows()
            }
            self.global_lat_median = float(all_coords["lat"].median())
            self.global_lon_median = float(all_coords["lon"].median())

        self.is_fitted = True
        return self

    def transform(
        self,
        df: pd.DataFrame,
        include_market_index: bool = True,
        allow_same_date_market_impute: bool = True,
    ) -> pd.DataFrame:
        """Transform a dataset deterministically without modifying the caller's frame.

        Args:
            df: Input DataFrame (train, internal val/test, final validation, or December).
            include_market_index: Whether to populate/clean ``market_index`` features.
            allow_same_date_market_impute: If True and ``market_index`` is present,
                missing rows on a date are imputed with that date's observed
                ``market_index`` median before falling back to the training median.
        """
        if not self.is_fitted:
            raise RuntimeError("FreightPreprocessor must be fitted before calling transform().")

        out = df.copy()

        # Parse and validate date
        out["date_dt"] = pd.to_datetime(out["date"], errors="raise")

        # Normalize categorical columns cleanly (unknown values stay valid strings)
        for col in CATEGORICAL_COLUMNS:
            if col in out.columns:
                out[col] = out[col].fillna("UNKNOWN").astype(str).str.strip()
            else:
                out[col] = "UNKNOWN"

        # Verify numeric distance
        out["distance"] = pd.to_numeric(out["distance"], errors="raise").astype(float)

        # Clean weight: indicators + abs() + equipment-specific training median imputation
        raw_weight = pd.to_numeric(out["weight"], errors="coerce")
        out["weight_is_missing"] = raw_weight.isna().astype(int)
        out["weight_was_negative"] = (raw_weight < 0).fillna(False).astype(int)
        clean_weight = raw_weight.abs()

        eq_mapped = out["equipment"].map(self.equipment_weight_medians).fillna(
            self.global_weight_median
        )
        out["weight"] = clean_weight.fillna(eq_mapped).astype(float)

        # Recover or validate geographic coordinates
        for prefix in ("pickup", "delivery"):
            lat_col = f"{prefix}_lat"
            lon_col = f"{prefix}_lon"
            lookup_lat = out[prefix].map(
                lambda c: self.city_coords.get(c, (self.global_lat_median, self.global_lon_median))[0]
            )
            lookup_lon = out[prefix].map(
                lambda c: self.city_coords.get(c, (self.global_lat_median, self.global_lon_median))[1]
            )
            if lat_col in out.columns and lon_col in out.columns:
                out[lat_col] = pd.to_numeric(out[lat_col], errors="coerce").fillna(lookup_lat).astype(float)
                out[lon_col] = pd.to_numeric(out[lon_col], errors="coerce").fillna(lookup_lon).astype(float)
            else:
                out[lat_col] = lookup_lat.astype(float)
                out[lon_col] = lookup_lon.astype(float)

        # Market index handling
        if include_market_index:
            if "market_index" in out.columns:
                mi = pd.to_numeric(out["market_index"], errors="coerce")
                out["market_index_is_missing"] = mi.isna().astype(int)
                if allow_same_date_market_impute and mi.isna().any():
                    date_medians = mi.groupby(out["date_dt"]).transform("median")
                    mi = mi.fillna(date_medians)
                out["market_index"] = mi.fillna(self.global_market_index_median).astype(float)
            else:
                out["market_index_is_missing"] = 1
                out["market_index"] = float(self.global_market_index_median)

        # Drop excluded / target-leakage columns from returned predictor frame
        cols_to_drop = [c for c in EXCLUDED_PREDICTOR_COLUMNS if c in out.columns]
        if cols_to_drop:
            out = out.drop(columns=cols_to_drop)

        if not include_market_index:
            for c in ("market_index", "market_index_is_missing"):
                if c in out.columns:
                    out = out.drop(columns=[c])

        return out

    def save(self, model_dir: Path) -> dict[str, Path]:
        """Persist preprocessor state and city-coordinate lookup to disk."""
        model_dir.mkdir(parents=True, exist_ok=True)
        prep_path = model_dir / "preprocessor.joblib"
        coords_path = model_dir / "city_coords.json"
        joblib.dump(self, prep_path)
        coords_payload: dict[str, Any] = {
            "city_coords": {
                k: {"lat": v[0], "lon": v[1]} for k, v in sorted(self.city_coords.items())
            },
            "global_fallback": {"lat": self.global_lat_median, "lon": self.global_lon_median},
        }
        coords_path.write_text(json.dumps(coords_payload, indent=2), encoding="utf-8")
        return {"preprocessor": prep_path, "city_coords": coords_path}

    @classmethod
    def load(cls, path: Path) -> "FreightPreprocessor":
        """Load a previously saved FreightPreprocessor."""
        obj = joblib.load(path)
        if not isinstance(obj, cls):
            raise TypeError(f"Expected FreightPreprocessor, got {type(obj)}")
        return obj
