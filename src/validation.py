"""Chronological and cold-start validation split utilities."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class TemporalSplit:
    """Container for one chronological train/evaluation split."""

    name: str
    train_df: pd.DataFrame
    eval_df: pd.DataFrame


def get_primary_chronological_splits(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return exact chronological Train (Jan-Aug), Val (Sep), and Test (Oct) slices."""
    dates = pd.to_datetime(df["date"])
    train_mask = (dates >= "2025-01-01") & (dates <= "2025-08-31")
    val_mask = (dates >= "2025-09-01") & (dates <= "2025-09-30")
    test_mask = (dates >= "2025-10-01") & (dates <= "2025-10-31")

    train_df = df.loc[train_mask].copy().reset_index(drop=True)
    val_df = df.loc[val_mask].copy().reset_index(drop=True)
    test_df = df.loc[test_mask].copy().reset_index(drop=True)

    if len(train_df) + len(val_df) + len(test_df) != len(df):
        raise ValueError("Chronological splits do not partition the full development dataset.")
    return train_df, val_df, test_df


def get_expanding_window_folds(df: pd.DataFrame) -> list[TemporalSplit]:
    """Return 3 expanding-window temporal folds (Jul, Aug, Sep validation months)."""
    dates = pd.to_datetime(df["date"])
    fold_specs = [
        ("Fold 1 (Train Jan-Jun -> Val Jul)", "2025-06-30", "2025-07-01", "2025-07-31"),
        ("Fold 2 (Train Jan-Jul -> Val Aug)", "2025-07-31", "2025-08-01", "2025-08-31"),
        ("Fold 3 (Train Jan-Aug -> Val Sep)", "2025-08-31", "2025-09-01", "2025-09-30"),
    ]
    folds: list[TemporalSplit] = []
    for name, train_end, val_start, val_end in fold_specs:
        tr = df.loc[dates <= train_end].copy().reset_index(drop=True)
        ev = df.loc[(dates >= val_start) & (dates <= val_end)].copy().reset_index(drop=True)
        folds.append(TemporalSplit(name=name, train_df=tr, eval_df=ev))
    return folds


def get_city_holdout_split(
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    n_holdout_cities: int = 8,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, list[str]]:
    """Simulate unseen-city cold start by removing ``n_holdout_cities`` from training.

    Returns:
        filtered_train_df: ``train_df`` with rows touching any holdout city removed.
        eval_df: unchanged ``eval_df``.
        is_cold_start_mask: boolean mask on ``eval_df`` indicating rows with >=1 unseen city.
        holdout_cities: sorted list of held-out city names.
    """
    all_cities = sorted(set(train_df["pickup"]).union(set(train_df["delivery"])))
    rng = np.random.default_rng(seed)
    holdout_cities = sorted(rng.choice(all_cities, size=n_holdout_cities, replace=False).tolist())
    holdout_set = set(holdout_cities)

    train_keep = ~train_df["pickup"].isin(holdout_set) & ~train_df["delivery"].isin(holdout_set)
    filtered_train = train_df.loc[train_keep].copy().reset_index(drop=True)

    is_cold_start = eval_df["pickup"].isin(holdout_set) | eval_df["delivery"].isin(holdout_set)
    return filtered_train, eval_df.copy().reset_index(drop=True), is_cold_start.reset_index(drop=True), holdout_cities
