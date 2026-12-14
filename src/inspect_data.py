"""Initial dataset inspection script for the Spotter Freight Rate Prediction ML assessment.

Loads the copied datasets in ``data/``, prints structural summaries, missingness,
duplicates, date ranges, categorical value distributions, schema differences,
data-quality anomalies, and empirical target-leakage diagnostics without
modifying any input files or training any models.
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Iterable

import numpy as np
import pandas as pd


DATA_DIR = Path(__file__).resolve().parent.parent / "data"

DATASET_FILES = {
    "train_test": DATA_DIR / "train_test.csv",
    "validation": DATA_DIR / "validation.csv",
    "validation_template": DATA_DIR / "validation_predictions_template.csv",
    "december_chart": DATA_DIR / "december_chart_inputs.csv",
}

TARGET_COLUMN = "posted_rate"


def print_section(title: str) -> None:
    """Print a clearly delimited section header."""
    bar = "=" * 80
    print(f"\n{bar}\n{title}\n{bar}")


def haversine_miles(
    lat1: pd.Series, lon1: pd.Series, lat2: pd.Series, lon2: pd.Series
) -> pd.Series:
    """Compute great-circle distance in statute miles between lat/lon pairs."""
    earth_radius_miles = 3958.7613
    lat1_rad = np.radians(lat1.astype(float))
    lon1_rad = np.radians(lon1.astype(float))
    lat2_rad = np.radians(lat2.astype(float))
    lon2_rad = np.radians(lon2.astype(float))

    dlat = lat2_rad - lat1_rad
    dlon = lon2_rad - lon1_rad
    a = (
        np.sin(dlat / 2.0) ** 2
        + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(dlon / 2.0) ** 2
    )
    c = 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
    return earth_radius_miles * c


def load_datasets() -> dict[str, pd.DataFrame]:
    """Load all four assessment CSV files from ``data/``."""
    datasets: dict[str, pd.DataFrame] = {}
    for name, path in DATASET_FILES.items():
        if not path.is_file():
            raise FileNotFoundError(f"Expected dataset not found: {path}")
        datasets[name] = pd.read_csv(path)
    return datasets


def inspect_overview(datasets: dict[str, pd.DataFrame]) -> None:
    """Display dimensions, column names, dtypes, and first five records."""
    print_section("1. DATASET DIMENSIONS, COLUMNS, DTYPES & FIRST 5 RECORDS")
    for name, df in datasets.items():
        print(f"\n--- {name} ({DATASET_FILES[name].name}) ---")
        print(f"Shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
        print("Columns & Dtypes:")
        for col in df.columns:
            print(f"  - {col}: {df[col].dtype}")
        print("\nFirst 5 rows:")
        print(df.head(5).to_string())


def inspect_feature_types_and_target(train_df: pd.DataFrame) -> None:
    """Classify target, numerical, and categorical/date features in train_test."""
    print_section("2. TARGET VARIABLE, NUMERICAL & CATEGORICAL FEATURES (train_test)")
    print(f"Target variable: {TARGET_COLUMN}")
    target = pd.to_numeric(train_df[TARGET_COLUMN], errors="coerce")
    print(target.describe(percentiles=[0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]).to_string())

    numeric_cols = [
        c for c in train_df.select_dtypes(include=[np.number]).columns if c != TARGET_COLUMN
    ]
    categorical_cols = [
        c for c in train_df.select_dtypes(exclude=[np.number]).columns if c != TARGET_COLUMN
    ]
    print(f"\nNumerical feature columns ({len(numeric_cols)}): {numeric_cols}")
    print(f"Non-numeric / categorical / ID / date columns ({len(categorical_cols)}): {categorical_cols}")

    if numeric_cols:
        print("\nNumeric feature summary (train_test):")
        print(
            train_df[numeric_cols]
            .describe(percentiles=[0.01, 0.05, 0.5, 0.95, 0.99])
            .T.to_string()
        )


def inspect_missing_and_duplicates(datasets: dict[str, pd.DataFrame]) -> None:
    """Report missing value counts/percentages, exact row duplicates, and duplicate load_ids."""
    print_section("3. MISSING VALUES, DUPLICATE RECORDS & DUPLICATE LOAD IDs")
    for name, df in datasets.items():
        print(f"\n--- {name} ---")
        missing_count = df.isna().sum()
        missing_pct = (missing_count / len(df)) * 100.0
        missing_table = pd.DataFrame(
            {"missing_count": missing_count, "missing_pct": missing_pct.round(4)}
        )
        print(missing_table.to_string())

        dup_rows = int(df.duplicated().sum())
        print(f"Exact duplicate rows: {dup_rows:,}")

        if "load_id" in df.columns:
            dup_ids = int(df["load_id"].duplicated().sum())
            null_ids = int(df["load_id"].isna().sum())
            print(f"Duplicate load_id values: {dup_ids:,} (missing load_id: {null_ids:,})")
            if dup_ids > 0:
                sample_dups = df.loc[df["load_id"].duplicated(keep=False), "load_id"].head(10).tolist()
                print(f"Sample duplicate load_ids: {sample_dups}")

        feature_cols = [c for c in df.columns if c not in {"load_id", TARGET_COLUMN, "predicted_rate"}]
        if feature_cols:
            dup_features = int(df.duplicated(subset=feature_cols).sum())
            print(f"Duplicate feature-only rows (excluding load_id & target): {dup_features:,}")


def inspect_dates_and_categories(datasets: dict[str, pd.DataFrame]) -> None:
    """Report date ranges, monthly counts, and unique categorical values across splits."""
    print_section("4. DATE RANGES & UNIQUE CATEGORICAL VALUES")
    for name in ("train_test", "validation", "december_chart"):
        df = datasets[name]
        print(f"\n--- {name} ---")
        if "date" in df.columns:
            parsed = pd.to_datetime(df["date"], errors="coerce")
            invalid_dates = int(parsed.isna().sum() - df["date"].isna().sum())
            print(
                f"Date range: {parsed.min()} to {parsed.max()} "
                f"(unique dates: {parsed.nunique():,}, invalid non-null dates: {invalid_dates:,})"
            )
            monthly_counts = parsed.dt.to_period("M").value_counts().sort_index()
            print("Monthly row counts:")
            for period, count in monthly_counts.items():
                print(f"  {period}: {count:,}")

        for col in ("pickup", "delivery", "equipment"):
            if col in df.columns:
                nunique = df[col].nunique(dropna=False)
                print(f"Column '{col}': {nunique:,} unique values")
                if nunique <= 20:
                    print(df[col].value_counts(dropna=False).to_string())
                else:
                    top5 = df[col].value_counts(dropna=False).head(5).to_dict()
                    print(f"  Top 5: {top5}")

    # Cross-split overlap checks
    train_df = datasets["train_test"]
    val_df = datasets["validation"]
    dec_df = datasets["december_chart"]

    print("\n--- Cross-Split Categorical Overlap ---")
    for col in ("pickup", "delivery", "equipment"):
        train_vals = set(train_df[col].dropna().astype(str))
        val_vals = set(val_df[col].dropna().astype(str))
        dec_vals = set(dec_df[col].dropna().astype(str))
        print(
            f"{col}: train={len(train_vals)}, val={len(val_vals)}, "
            f"unseen_in_val={sorted(val_vals - train_vals)}, "
            f"unseen_in_dec={sorted(dec_vals - train_vals)}"
        )

    train_lanes = set(zip(train_df["pickup"].astype(str), train_df["delivery"].astype(str)))
    val_lanes = set(zip(val_df["pickup"].astype(str), val_df["delivery"].astype(str)))
    dec_lanes = set(zip(dec_df["pickup"].astype(str), dec_df["delivery"].astype(str)))
    print(
        f"OD lanes (pickup, delivery): train={len(train_lanes)}, val={len(val_lanes)}, "
        f"val_unseen_lanes={len(val_lanes - train_lanes)}, "
        f"dec_unseen_lanes={len(dec_lanes - train_lanes)}"
    )


def inspect_schema_differences(datasets: dict[str, pd.DataFrame]) -> None:
    """Compare column sets and load_id alignment across all datasets."""
    print_section("5. SCHEMA DIFFERENCES ACROSS DATASETS")
    cols_map = {name: list(df.columns) for name, df in datasets.items()}
    for name, cols in cols_map.items():
        print(f"{name:20s}: {cols}")

    train_cols = set(cols_map["train_test"])
    val_cols = set(cols_map["validation"])
    dec_cols = set(cols_map["december_chart"])

    print(f"\nIn train_test but not validation: {sorted(train_cols - val_cols)}")
    print(f"In validation but not train_test: {sorted(val_cols - train_cols)}")
    print(f"In validation but not december_chart: {sorted(val_cols - dec_cols)}")
    print(f"In december_chart but not validation: {sorted(dec_cols - val_cols)}")

    # Check template vs validation load_id alignment
    val_ids = datasets["validation"]["load_id"].tolist()
    tmpl_ids = datasets["validation_template"]["load_id"].tolist()
    print(
        f"\nvalidation vs template load_id exact order match: {val_ids == tmpl_ids}, "
        f"set match: {set(val_ids) == set(tmpl_ids)}"
    )


def inspect_data_quality(datasets: dict[str, pd.DataFrame]) -> None:
    """Investigate potential data-quality anomalies across train_test and validation."""
    print_section("6. DATA-QUALITY DIAGNOSTICS")
    for name in ("train_test", "validation"):
        df = datasets[name].copy()
        print(f"\n--- {name} ---")

        # 1. Non-positive or extreme numerical values
        num_checks: Iterable[str] = [
            c for c in ("distance", "weight", "market_index", "quote_signal", TARGET_COLUMN) if c in df.columns
        ]
        for col in num_checks:
            s = pd.to_numeric(df[col], errors="coerce")
            n_non_num = int(s.isna().sum() - df[col].isna().sum())
            n_le_zero = int((s <= 0).sum())
            q001, q999 = s.quantile([0.001, 0.999])
            print(
                f"  {col:14s}: min={s.min():.5g}, max={s.max():.5g}, "
                f"q0.1%={q001:.5g}, q99.9%={q999:.5g}, "
                f"<=0 count={n_le_zero:,}, non-numeric={n_non_num:,}"
            )
        w = pd.to_numeric(df["weight"], errors="coerce")
        print(
            f"  weight breakdown: <0={(w < 0).sum():,}, ==0={(w == 0).sum():,}, "
            f">0 and <5000={((w > 0) & (w < 5000)).sum():,}, >45000={(w > 45000).sum():,}"
        )

        # 2. Coordinate sanity and Haversine vs reported distance
        lat_ok = df["pickup_lat"].between(15, 72) & df["delivery_lat"].between(15, 72)
        lon_ok = df["pickup_lon"].between(-175, -50) & df["delivery_lon"].between(-175, -50)
        print(
            f"  Coordinates outside rough US bounds: "
            f"lat_out={int((~lat_ok).sum()):,}, lon_out={int((~lon_ok).sum()):,}"
        )

        hav = haversine_miles(
            df["pickup_lat"], df["pickup_lon"], df["delivery_lat"], df["delivery_lon"]
        )
        valid_mask = hav.notna() & df["distance"].notna() & (hav > 0) & (df["distance"] > 0)
        ratio = df.loc[valid_mask, "distance"] / hav.loc[valid_mask]
        print(
            f"  Reported distance / Haversine ratio: "
            f"min={ratio.min():.3f}, p5={ratio.quantile(0.05):.3f}, "
            f"median={ratio.median():.3f}, p95={ratio.quantile(0.95):.3f}, max={ratio.max():.3f}"
        )
        weird_mask = (ratio < 0.85) | (ratio > 2.5)
        weird_dist = int(weird_mask.sum())
        print(f"  Rows with distance/haversine ratio <0.85 or >2.5: {weird_dist:,}")
        if weird_dist > 0:
            sample_weird = df.loc[ratio[weird_mask].index, ["load_id", "pickup", "delivery", "distance"]].copy()
            sample_weird["haversine"] = hav.loc[sample_weird.index].round(1)
            sample_weird["ratio"] = ratio.loc[sample_weird.index].round(2)
            print("  Sample weird distance rows (up to 5):")
            print(sample_weird.head(5).to_string(index=False))

        # 3. City-to-coordinate consistency
        for prefix in ("pickup", "delivery"):
            city_col = prefix
            lat_col = f"{prefix}_lat"
            lon_col = f"{prefix}_lon"
            coord_counts = df.groupby(city_col)[[lat_col, lon_col]].nunique()
            multi_coords = coord_counts[(coord_counts[lat_col] > 1) | (coord_counts[lon_col] > 1)]
            print(f"  {prefix} cities with >1 distinct lat/lon: {len(multi_coords)}")

        # 4. Whitespace or case issues in string columns
        for col in ("pickup", "delivery", "equipment"):
            s = df[col].dropna().astype(str)
            ws = int((s != s.str.strip()).sum())
            if ws > 0:
                print(f"  {col} leading/trailing whitespace rows: {ws:,}")

        # 5. Same pickup & delivery city?
        same_city = int((df["pickup"].astype(str) == df["delivery"].astype(str)).sum())
        print(f"  Rows where pickup == delivery: {same_city:,}")

        # 6. Rate per mile outliers (train_test only)
        if TARGET_COLUMN in df.columns:
            valid_rpm = df["distance"].notna() & (df["distance"] > 0) & df[TARGET_COLUMN].notna()
            rpm = df.loc[valid_rpm, TARGET_COLUMN] / df.loc[valid_rpm, "distance"]
            print(
                f"  posted_rate / distance ($/mile): min={rpm.min():.3f}, "
                f"p1={rpm.quantile(0.01):.3f}, median={rpm.median():.3f}, "
                f"p99={rpm.quantile(0.99):.3f}, max={rpm.max():.3f}"
            )
            print(
                f"  rpm < 1.0 count={(rpm < 1.0).sum():,}, rpm > 4.0 count={(rpm > 4.0).sum():,}, "
                f"rpm > 6.0 count={(rpm > 6.0).sum():,}"
            )


def inspect_leakage_risks(datasets: dict[str, pd.DataFrame]) -> None:
    """Empirically examine candidate features for target leakage or structural shift."""
    print_section("7. TARGET LEAKAGE & DISTRIBUTION SHIFT INVESTIGATION")
    train_df = datasets["train_test"].copy()
    val_df = datasets["validation"].copy()

    # Numeric correlations with posted_rate and rate-per-mile
    train_df["rate_per_mile"] = train_df[TARGET_COLUMN] / train_df["distance"].replace(0, np.nan)
    train_df["load_id_num"] = (
        train_df["load_id"].astype(str).str.extract(r"(\d+)")[0].astype(float)
    )
    train_df["date_dt"] = pd.to_datetime(train_df["date"], errors="coerce")
    train_df["date_ordinal"] = train_df["date_dt"].map(
        lambda d: d.toordinal() if pd.notna(d) else np.nan
    )

    corr_cols = [
        "distance",
        "weight",
        "pickup_lat",
        "pickup_lon",
        "delivery_lat",
        "delivery_lon",
        "market_index",
        "quote_signal",
        "load_id_num",
        "date_ordinal",
        TARGET_COLUMN,
        "rate_per_mile",
    ]
    print("Pearson correlations with posted_rate and rate_per_mile (train_test):")
    corr = train_df[corr_cols].corr(numeric_only=True)[[TARGET_COLUMN, "rate_per_mile"]]
    print(corr.round(4).to_string())

    # Specifically inspect quote_signal relationship with posted_rate and rate_per_mile
    qs = train_df["quote_signal"]
    rpm = train_df["rate_per_mile"]
    valid_qs = qs.notna() & rpm.notna()
    diff_qs_rpm = (qs[valid_qs] - rpm[valid_qs]).abs()
    ratio_qs_rpm = qs[valid_qs] / rpm[valid_qs]
    print("\n--- quote_signal vs rate_per_mile diagnostics ---")
    print(
        f"abs(quote_signal - rate_per_mile): mean={diff_qs_rpm.mean():.4f}, "
        f"median={diff_qs_rpm.median():.4f}, p95={diff_qs_rpm.quantile(0.95):.4f}"
    )
    print(
        f"quote_signal / rate_per_mile: mean={ratio_qs_rpm.mean():.4f}, "
        f"median={ratio_qs_rpm.median():.4f}, std={ratio_qs_rpm.std():.4f}"
    )
    qs_times_dist = qs * train_df["distance"]
    valid_qsd = qs_times_dist.notna() & train_df[TARGET_COLUMN].notna()
    err_qsd = train_df.loc[valid_qsd, TARGET_COLUMN] - qs_times_dist[valid_qsd]
    print(
        f"posted_rate - (quote_signal * distance): mean={err_qsd.mean():.2f}, "
        f"std={err_qsd.std():.2f}, MAE={err_qsd.abs().mean():.2f}, "
        f"RMSE={np.sqrt((err_qsd ** 2).mean()):.2f}, "
        f"corr(posted_rate, quote_signal*distance)={train_df.loc[valid_qsd, TARGET_COLUMN].corr(qs_times_dist[valid_qsd]):.5f}"
    )

    # Check quote_signal and market_index distribution across train_test vs validation
    print("\n--- Train vs Validation Feature Distribution Shift ---")
    for col in ("distance", "weight", "market_index", "quote_signal"):
        tr = train_df[col].dropna()
        va = val_df[col].dropna()
        print(
            f"  {col:14s} | train mean={tr.mean():.4f} std={tr.std():.4f} "
            f"[{tr.min():.4f}, {tr.max():.4f}] | "
            f"val mean={va.mean():.4f} std={va.std():.4f} "
            f"[{va.min():.4f}, {va.max():.4f}]"
        )

    # Check if quote_signal is missing in december_chart_inputs.csv
    dec_df = datasets["december_chart"]
    missing_from_dec = [c for c in val_df.columns if c not in dec_df.columns]
    print(
        f"\nCRITICAL SCHEMA OBSERVATION: december_chart_inputs.csv lacks columns: {missing_from_dec}"
    )

    # Check load_id ordering vs date
    is_date_sorted = train_df["date_dt"].is_monotonic_increasing
    print(f"train_test sorted monotonically by date: {is_date_sorted}")
    val_dates = pd.to_datetime(val_df["date"], errors="coerce")
    print(f"validation sorted monotonically by date: {val_dates.is_monotonic_increasing}")

    # Check market_index variation within same day vs across days
    daily_mi_std = train_df.groupby("date")["market_index"].std().mean()
    overall_mi_std = train_df["market_index"].std()
    print(
        f"market_index within-day mean std={daily_mi_std:.5f} vs overall std={overall_mi_std:.5f}"
    )

    # Check monthly target mean & rate_per_mile drift in train_test
    print("\n--- Monthly posted_rate, rate_per_mile & quote_signal diagnostics (train_test) ---")
    train_df["month"] = train_df["date_dt"].dt.to_period("M")
    train_df["qs_rpm_abs_diff"] = (train_df["quote_signal"] - train_df["rate_per_mile"]).abs()
    train_df["qs_x_dist"] = train_df["quote_signal"] * train_df["distance"]
    monthly = train_df.groupby("month").agg(
        count=("posted_rate", "count"),
        mean_rate=("posted_rate", "mean"),
        mean_dist=("distance", "mean"),
        mean_rpm=("rate_per_mile", "mean"),
        mean_market_index=("market_index", "mean"),
        mean_quote_signal=("quote_signal", "mean"),
        median_qs_rpm_diff=("qs_rpm_abs_diff", "median"),
        mean_qs_rpm_diff=("qs_rpm_abs_diff", "mean"),
    )
    monthly_corr = train_df.groupby("month").apply(
        lambda g: g["posted_rate"].corr(g["qs_x_dist"]), include_groups=False
    )
    monthly["corr_rate_qs_dist"] = monthly_corr
    print(monthly.round(4).to_string())

    # Check quote_signal quantiles of (quote_signal - rate_per_mile)
    qs_diff = train_df["quote_signal"] - train_df["rate_per_mile"]
    print("\nQuantiles of (quote_signal - rate_per_mile):")
    print(qs_diff.quantile([0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]).round(4).to_string())


def main() -> int:
    """Run all Phase 1 inspection checks."""
    datasets = load_datasets()
    inspect_overview(datasets)
    inspect_feature_types_and_target(datasets["train_test"])
    inspect_missing_and_duplicates(datasets)
    inspect_dates_and_categories(datasets)
    inspect_schema_differences(datasets)
    inspect_data_quality(datasets)
    inspect_leakage_risks(datasets)
    return 0


if __name__ == "__main__":
    sys.exit(main())
