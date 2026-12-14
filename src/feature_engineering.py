"""Feature engineering for Freight Rate Prediction.

Builds compact, leakage-free feature matrices supporting two explicit modes:
- ``full``: Includes ``market_index`` and ``market_index_is_missing``.
- ``december_compatible``: Excludes ``market_index`` (and ``quote_signal``) so
  the exact same pipeline runs on ``data/december_chart_inputs.csv``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


CATEGORICAL_FEATURES: list[str] = ["equipment", "pickup", "delivery"]

BASE_NUMERIC_FEATURES: list[str] = [
    # Distance
    "distance",
    "log1p_distance",
    "inv_distance",
    "sqrt_distance",
    # Weight
    "weight",
    "weight_k",
    "weight_x_distance",
    "weight_was_negative",
    "weight_is_missing",
    # Geographic
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "dlat",
    "dlon",
    "abs_dlat",
    "abs_dlon",
    "haversine_distance",
    "circuity_ratio",
    "bearing_sin",
    "bearing_cos",
    # Temporal (cyclical & calendar; avoids unextrapolatable date_ordinal / raw month)
    "day_of_week",
    "is_weekend",
    "day_of_month",
    "dow_sin",
    "dow_cos",
    "dom_sin",
    "dom_cos",
    "doy_sin",
    "doy_cos",
]

MARKET_NUMERIC_FEATURES: list[str] = [
    "market_index",
    "market_index_is_missing",
]


def haversine_miles(
    lat1: pd.Series | np.ndarray,
    lon1: pd.Series | np.ndarray,
    lat2: pd.Series | np.ndarray,
    lon2: pd.Series | np.ndarray,
) -> np.ndarray:
    """Compute great-circle distance in statute miles."""
    earth_radius_miles = 3958.7613
    phi1 = np.radians(np.asarray(lat1, dtype=float))
    lam1 = np.radians(np.asarray(lon1, dtype=float))
    phi2 = np.radians(np.asarray(lat2, dtype=float))
    lam2 = np.radians(np.asarray(lon2, dtype=float))

    dphi = phi2 - phi1
    dlam = lam2 - lam1
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlam / 2.0) ** 2
    return 2.0 * earth_radius_miles * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def get_feature_columns(include_market_index: bool = True) -> dict[str, list[str]]:
    """Return numeric, categorical, and combined feature column lists."""
    numeric = list(BASE_NUMERIC_FEATURES)
    if include_market_index:
        numeric.extend(MARKET_NUMERIC_FEATURES)
    categorical = list(CATEGORICAL_FEATURES)
    return {
        "numeric": numeric,
        "categorical": categorical,
        "all": numeric + categorical,
    }


def build_features(
    preprocessed_df: pd.DataFrame,
    include_market_index: bool = True,
) -> pd.DataFrame:
    """Construct engineered features from a preprocessed DataFrame.

    Args:
        preprocessed_df: Output of ``FreightPreprocessor.transform``.
        include_market_index: Whether to include market index features.
    """
    df = preprocessed_df.copy()

    # Distance features
    dist = df["distance"].astype(float)
    df["log1p_distance"] = np.log1p(np.maximum(dist, 0.0))
    df["inv_distance"] = 1.0 / np.maximum(dist, 1.0)
    df["sqrt_distance"] = np.sqrt(np.maximum(dist, 0.0))

    # Weight features
    df["weight_k"] = df["weight"].astype(float) / 1000.0
    df["weight_x_distance"] = df["weight_k"] * dist

    # Geographic features
    p_lat = df["pickup_lat"].astype(float)
    p_lon = df["pickup_lon"].astype(float)
    d_lat = df["delivery_lat"].astype(float)
    d_lon = df["delivery_lon"].astype(float)

    df["dlat"] = d_lat - p_lat
    df["dlon"] = d_lon - p_lon
    df["abs_dlat"] = df["dlat"].abs()
    df["abs_dlon"] = df["dlon"].abs()

    hav = haversine_miles(p_lat, p_lon, d_lat, d_lon)
    df["haversine_distance"] = hav
    # Clip extreme circuity values caused by the 70-mile minimum distance floor
    df["circuity_ratio"] = np.clip(dist.values / np.maximum(hav, 1.0), 0.85, 3.0)

    mean_lat_rad = np.radians(0.5 * (p_lat + d_lat))
    bearing = np.arctan2(df["dlon"] * np.cos(mean_lat_rad), df["dlat"])
    df["bearing_sin"] = np.sin(bearing)
    df["bearing_cos"] = np.cos(bearing)

    # Temporal features (no raw month or date_ordinal)
    dt = pd.to_datetime(df["date_dt"])
    dow = dt.dt.dayofweek.astype(float)
    dom = dt.dt.day.astype(float)
    doy = dt.dt.dayofyear.astype(float)

    df["day_of_week"] = dow
    df["is_weekend"] = (dow >= 5).astype(int)
    df["day_of_month"] = dom

    df["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
    df["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)
    df["dom_sin"] = np.sin(2.0 * np.pi * (dom - 1.0) / 31.0)
    df["dom_cos"] = np.cos(2.0 * np.pi * (dom - 1.0) / 31.0)
    df["doy_sin"] = np.sin(2.0 * np.pi * doy / 365.25)
    df["doy_cos"] = np.cos(2.0 * np.pi * doy / 365.25)

    cols = get_feature_columns(include_market_index=include_market_index)["all"]
    return df[cols].copy()
