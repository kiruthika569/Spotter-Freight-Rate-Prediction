"""Phase 2 Exploratory Data Analysis (EDA) & Data Leakage Investigation.

Loads the copied datasets in ``data/``, performs target, missing-value,
negative-weight, numerical, categorical, geographic/cold-start, temporal,
quote_signal leakage, market_index shift, and December-compatibility analyses,
and saves diagnostic figures under ``reports/figures/``.

Never modifies original datasets, never uses target-derived features as model
inputs, and never trains final submission models.
"""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
FIGURES_DIR = ROOT_DIR / "reports" / "figures"

TRAIN_PATH = DATA_DIR / "train_test.csv"
VAL_PATH = DATA_DIR / "validation.csv"
DEC_PATH = DATA_DIR / "december_chart_inputs.csv"

PALETTE = ["#064A56", "#D97706", "#2563EB", "#DC2626", "#059669"]


def section(title: str) -> None:
    """Print a clearly delimited section banner."""
    bar = "=" * 84
    print(f"\n{bar}\n{title}\n{bar}")


def haversine_miles(
    lat1: np.ndarray | pd.Series,
    lon1: np.ndarray | pd.Series,
    lat2: np.ndarray | pd.Series,
    lon2: np.ndarray | pd.Series,
) -> np.ndarray:
    """Compute great-circle distance in statute miles between lat/lon pairs."""
    r_miles = 3958.7613
    phi1 = np.radians(np.asarray(lat1, dtype=float))
    lam1 = np.radians(np.asarray(lon1, dtype=float))
    phi2 = np.radians(np.asarray(lat2, dtype=float))
    lam2 = np.radians(np.asarray(lon2, dtype=float))

    dphi = phi2 - phi1
    dlam = lam2 - lam1
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlam / 2.0) ** 2
    return 2.0 * r_miles * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load train_test, validation, and december_chart datasets with parsed dates."""
    train = pd.read_csv(TRAIN_PATH)
    val = pd.read_csv(VAL_PATH)
    dec = pd.read_csv(DEC_PATH)

    for df in (train, val, dec):
        df["date_dt"] = pd.to_datetime(df["date"])
        df["month"] = df["date_dt"].dt.to_period("M").astype(str)
        df["dayofweek"] = df["date_dt"].dt.dayofweek
        df["day_name"] = df["date_dt"].dt.day_name().str[:3]
        df["is_weekend"] = df["dayofweek"] >= 5
        df["day_of_month"] = df["date_dt"].dt.day

    # Diagnostic-only target transformations on development data
    train["rate_per_mile"] = train["posted_rate"] / train["distance"]
    train["log_posted_rate"] = np.log(train["posted_rate"])
    return train, val, dec


def analyze_target(train: pd.DataFrame) -> None:
    """Section 2: Target variable distribution, log transform, RPM, and extremes."""
    section("1. TARGET VARIABLE ANALYSIS (posted_rate & diagnostic rate_per_mile)")
    pr = train["posted_rate"]
    lpr = train["log_posted_rate"]
    rpm = train["rate_per_mile"]

    for label, s in [
        ("posted_rate", pr),
        ("log(posted_rate)", lpr),
        ("rate_per_mile (diagnostic)", rpm),
    ]:
        print(f"\n--- {label} ---")
        desc = s.describe(percentiles=[0.001, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 0.999])
        print(desc.round(4).to_string())
        print(f"Skewness: {s.skew():.4f} | Excess Kurtosis: {s.kurtosis():.4f}")

    # Investigate extreme rate-per-mile records
    low_rpm = train[rpm < 1.0]
    high_rpm = train[rpm > 4.0]
    very_high_rpm = train[rpm > 6.0]
    normal_rpm = train[(rpm >= 1.0) & (rpm <= 4.0)]

    print("\n--- Extreme Rate-Per-Mile Diagnostics ---")
    print(f"Normal RPM [1.0, 4.0]: {len(normal_rpm):,} rows ({len(normal_rpm)/len(train)*100:.2f}%)")
    print(f"Low RPM (< $1.00/mi):  {len(low_rpm):,} rows ({len(low_rpm)/len(train)*100:.2f}%)")
    print(f"High RPM (> $4.00/mi): {len(high_rpm):,} rows ({len(high_rpm)/len(train)*100:.2f}%)")
    print(f"Very High (> $6.00/mi):{len(very_high_rpm):,} rows ({len(very_high_rpm)/len(train)*100:.2f}%)")

    for tag, sub in [("Low (<$1/mi)", low_rpm), ("Normal [$1-$4/mi]", normal_rpm), ("High (>$4/mi)", high_rpm)]:
        qs_ratio = (sub["quote_signal"] / sub["rate_per_mile"]).median()
        print(
            f"  {tag:18s}: n={len(sub):5,}, dist_med={sub['distance'].median():.1f}, "
            f"rate_med=${sub['posted_rate'].median():.2f}, mi_med={sub['market_index'].median():.4f}, "
            f"qs_med={sub['quote_signal'].median():.4f}, median(qs/rpm)={qs_ratio:.4f}"
        )

    print("\nEquipment mix in extreme vs normal RPM (%):")
    eq_df = pd.DataFrame(
        {
            "Normal": normal_rpm["equipment"].value_counts(normalize=True) * 100,
            "Low (<$1/mi)": low_rpm["equipment"].value_counts(normalize=True) * 100,
            "High (>$4/mi)": high_rpm["equipment"].value_counts(normalize=True) * 100,
        }
    )
    print(eq_df.round(2).to_string())

    print("\nMonthly counts of Low (<$1/mi) and High (>$4/mi) RPM rows:")
    ext_monthly = pd.DataFrame(
        {
            "total": train.groupby("month").size(),
            "low_rpm_lt1": low_rpm.groupby("month").size(),
            "high_rpm_gt4": high_rpm.groupby("month").size(),
        }
    ).fillna(0).astype(int)
    print(ext_monthly.to_string())

    print("\nSample 5 lowest RPM rows:")
    cols = ["load_id", "date", "pickup", "delivery", "equipment", "distance", "weight", "market_index", "quote_signal", "posted_rate", "rate_per_mile"]
    print(train.nsmallest(5, "rate_per_mile")[cols].to_string(index=False))
    print("\nSample 5 highest posted_rate rows:")
    print(train.nlargest(5, "posted_rate")[cols].to_string(index=False))

    # Figure 1
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=160)
    sns.histplot(pr, bins=80, kde=True, color=PALETTE[0], ax=axes[0, 0])
    axes[0, 0].set_title("posted_rate Distribution ($)")
    axes[0, 0].set_xlabel("posted_rate ($)")

    sns.boxplot(x=pr, color=PALETTE[0], ax=axes[0, 1])
    axes[0, 1].set_title("posted_rate Box Plot (Highlighting Right Tail)")
    axes[0, 1].set_xlabel("posted_rate ($)")

    sns.histplot(lpr, bins=70, kde=True, color=PALETTE[2], ax=axes[1, 0])
    axes[1, 0].set_title("Log-Transformed posted_rate Distribution")
    axes[1, 0].set_xlabel("log(posted_rate)")

    sns.histplot(rpm.clip(upper=5.0), bins=80, kde=True, color=PALETTE[1], ax=axes[1, 1])
    axes[1, 1].axvline(rpm.median(), color="black", linestyle="--", linewidth=1.2, label=f"Median: ${rpm.median():.2f}/mi")
    axes[1, 1].set_title("Diagnostic rate_per_mile (clipped at $5/mi for display)")
    axes[1, 1].set_xlabel("posted_rate / distance ($/mile)")
    axes[1, 1].legend()

    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Target Variable Analysis (train_test.csv, n=48,000)", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "01_target_distributions.png", bbox_inches="tight")
    plt.close(fig)


def analyze_missing_values(train: pd.DataFrame, val: pd.DataFrame) -> None:
    """Section 3: Missingness patterns across weight and market_index."""
    section("2. MISSING-VALUE ANALYSIS (weight & market_index)")
    for name, df in [("train_test", train), ("validation", val)]:
        print(f"\n--- {name} Missing Counts & Percentages ---")
        for col in ("weight", "market_index"):
            cnt = int(df[col].isna().sum())
            print(f"  {col:14s}: {cnt:,} / {len(df):,} ({cnt / len(df) * 100:.4f}%)")

    # Check missingness across subgroups in train_test and validation
    train = train.copy()
    train["weight_missing"] = train["weight"].isna()
    train["mi_missing"] = train["market_index"].isna()
    train["dist_quartile"] = pd.qcut(train["distance"], q=4, labels=["Q1 (short)", "Q2", "Q3", "Q4 (long)"])

    val = val.copy()
    val["weight_missing"] = val["weight"].isna()
    val["mi_missing"] = val["market_index"].isna()

    print("\n--- Train Missingness Rate (%) by Month ---")
    m_miss = train.groupby("month").agg(
        rows=("load_id", "count"),
        weight_miss_pct=("weight_missing", lambda s: s.mean() * 100),
        mi_miss_pct=("mi_missing", lambda s: s.mean() * 100),
    )
    print(m_miss.round(3).to_string())

    print("\n--- Validation Missingness Rate (%) by Month ---")
    vm_miss = val.groupby("month").agg(
        rows=("load_id", "count"),
        weight_miss_pct=("weight_missing", lambda s: s.mean() * 100),
        mi_miss_pct=("mi_missing", lambda s: s.mean() * 100),
    )
    print(vm_miss.round(3).to_string())

    print("\n--- Train Missingness Rate (%) by Equipment & Distance Quartile ---")
    print((train.groupby("equipment")[["weight_missing", "mi_missing"]].mean() * 100).round(3).to_string())
    print((train.groupby("dist_quartile", observed=False)[["weight_missing", "mi_missing"]].mean() * 100).round(3).to_string())

    # Check if market_index is ever missing for an entire day
    train_day_mi = train.groupby("date")["market_index"].agg(total="size", non_null="count", missing=lambda s: s.isna().sum())
    val_day_mi = val.groupby("date")["market_index"].agg(total="size", non_null="count", missing=lambda s: s.isna().sum())
    print(
        f"\nDays with ALL market_index missing -> train: {(train_day_mi['non_null'] == 0).sum()}, "
        f"val: {(val_day_mi['non_null'] == 0).sum()}"
    )
    print(
        f"Max missing market_index rows in a single day -> train: {train_day_mi['missing'].max()} "
        f"(out of {train_day_mi.loc[train_day_mi['missing'].idxmax(), 'total']}), "
        f"val: {val_day_mi['missing'].max()} "
        f"(out of {val_day_mi.loc[val_day_mi['missing'].idxmax(), 'total']})"
    )

    # Target distributions for missing vs non-missing (dev data only)
    print("\n--- Development Target Distribution: Missing vs Non-Missing ---")
    for col_flag, label in [("weight_missing", "weight"), ("mi_missing", "market_index")]:
        grp = train.groupby(col_flag).agg(
            n=("posted_rate", "count"),
            rate_mean=("posted_rate", "mean"),
            rate_median=("posted_rate", "median"),
            rate_std=("posted_rate", "std"),
            rpm_mean=("rate_per_mile", "mean"),
            rpm_median=("rate_per_mile", "median"),
            dist_mean=("distance", "mean"),
        )
        grp.index = [f"{label} present", f"{label} MISSING"]
        print(grp.round(3).to_string())


def analyze_negative_weights(train: pd.DataFrame, val: pd.DataFrame) -> None:
    """Section 4: Investigate negative-weight records in train_test and validation."""
    section("3. NEGATIVE-WEIGHT INVESTIGATION")
    for name, df in [("train_test", train), ("validation", val)]:
        w = df["weight"]
        neg = df[w < 0]
        pos = df[w > 0]
        print(f"\n--- {name}: neg={len(neg):,} ({len(neg)/len(df)*100:.3f}%), pos={len(pos):,}, na={w.isna().sum():,} ---")
        comp = pd.DataFrame(
            {
                "pos_weight": pos["weight"].describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95]),
                "abs(neg_weight)": neg["weight"].abs().describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95]),
            }
        )
        print(comp.round(2).to_string())

        eq_comp = pd.DataFrame(
            {
                "pos_pct": pos["equipment"].value_counts(normalize=True) * 100,
                "neg_pct": neg["equipment"].value_counts(normalize=True) * 100,
            }
        )
        print("Equipment distribution (%):")
        print(eq_comp.round(2).to_string())

    # Compare target behavior for negative weight vs positive weight in train_test
    tr_neg = train[train["weight"] < 0].copy()
    tr_pos = train[train["weight"] > 0].copy()
    print("\n--- Train Target & Weight-Sensitivity Comparison ---")
    for label, sub in [("Positive weight", tr_pos), ("Negative weight", tr_neg)]:
        abs_w = sub["weight"].abs()
        corr_rpm = abs_w.corr(sub["rate_per_mile"])
        corr_rate = abs_w.corr(sub["posted_rate"])
        print(
            f"  {label:16s}: n={len(sub):5,}, rate_mean=${sub['posted_rate'].mean():.2f}, "
            f"rate_med=${sub['posted_rate'].median():.2f}, rpm_mean=${sub['rate_per_mile'].mean():.4f}, "
            f"rpm_med=${sub['rate_per_mile'].median():.4f}, corr(|w|, rpm)={corr_rpm:.4f}, corr(|w|, rate)={corr_rate:.4f}"
        )

    # Binned comparison of abs(weight) vs rate_per_mile for positive vs negative weights
    bins = [0, 20000, 30000, 38000, 50000]
    labels = ["5k-20k", "20k-30k", "30k-38k", "38k-47.5k"]
    tr_pos["w_bin"] = pd.cut(tr_pos["weight"], bins=bins, labels=labels)
    tr_neg["w_bin"] = pd.cut(tr_neg["weight"].abs(), bins=bins, labels=labels)
    bin_table = pd.DataFrame(
        {
            "pos_n": tr_pos.groupby("w_bin", observed=False)["rate_per_mile"].count(),
            "pos_med_rpm": tr_pos.groupby("w_bin", observed=False)["rate_per_mile"].median(),
            "neg_n": tr_neg.groupby("w_bin", observed=False)["rate_per_mile"].count(),
            "neg_med_rpm": tr_neg.groupby("w_bin", observed=False)["rate_per_mile"].median(),
        }
    )
    print("\nBinned |weight| vs median rate_per_mile ($/mi):")
    print(bin_table.round(4).to_string())

    # Monthly count of negative weights
    neg_monthly = pd.DataFrame(
        {
            "train_neg_cnt": train[train["weight"] < 0].groupby("month").size(),
            "train_neg_pct": train.groupby("month")["weight"].apply(lambda s: (s < 0).mean() * 100),
        }
    )
    print("\nMonthly negative weight incidence (train_test):")
    print(neg_monthly.round(3).to_string())

    # Figure 2: Missingness & negative-weight diagnostics
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), dpi=160)
    sns.kdeplot(tr_pos["weight"], label="Valid Positive Weight", color=PALETTE[0], fill=True, alpha=0.25, ax=axes[0])
    sns.kdeplot(tr_neg["weight"].abs(), label="|Negative Weight|", color=PALETTE[3], linestyle="--", linewidth=2, ax=axes[0])
    axes[0].set_title("Positive Weight vs |Negative Weight|")
    axes[0].set_xlabel("Weight (lb)")
    axes[0].legend()

    status = np.where(
        train["weight"].isna(),
        "Weight Missing",
        np.where(train["weight"] < 0, "Weight < 0", "Weight > 0"),
    )
    order = ["Weight > 0", "Weight < 0", "Weight Missing"]
    sns.boxplot(x=status, y=train["rate_per_mile"].clip(upper=4.5), order=order, hue=status, palette=[PALETTE[0], PALETTE[3], PALETTE[1]], legend=False, ax=axes[1])
    axes[1].set_title("Diagnostic rate_per_mile by Weight Status")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("rate_per_mile ($/mi, clipped @ 4.5)")

    mi_status = np.where(train["market_index"].isna(), "market_index Missing", "market_index Present")
    sns.boxplot(x=mi_status, y=train["rate_per_mile"].clip(upper=4.5), hue=mi_status, palette=[PALETTE[0], PALETTE[1]], legend=False, ax=axes[2])
    axes[2].set_title("Diagnostic rate_per_mile by market_index Status")
    axes[2].set_xlabel("")
    axes[2].set_ylabel("rate_per_mile ($/mi, clipped @ 4.5)")

    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Missing-Value & Negative-Weight Investigation (train_test.csv)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "02_missing_and_negative_weight.png", bbox_inches="tight")
    plt.close(fig)


def analyze_numerical_features(train: pd.DataFrame) -> None:
    """Section 5: Numerical correlations, nonlinearity, and scatter plots."""
    section("4. NUMERICAL FEATURE ANALYSIS")
    df = train.copy()
    df["abs_weight"] = df["weight"].abs()

    num_cols = [
        "distance",
        "weight",
        "abs_weight",
        "market_index",
        "quote_signal",
        "pickup_lat",
        "pickup_lon",
        "delivery_lat",
        "delivery_lon",
        "posted_rate",
        "rate_per_mile",
    ]
    pearson_corr = df[num_cols].corr(method="pearson")
    spearman_corr = df[num_cols].corr(method="spearman")

    print("\n--- Pearson Correlations with posted_rate & rate_per_mile ---")
    print(pearson_corr[["posted_rate", "rate_per_mile"]].round(4).to_string())
    print("\n--- Spearman Correlations with posted_rate & rate_per_mile ---")
    print(spearman_corr[["posted_rate", "rate_per_mile"]].round(4).to_string())

    # Nonlinearity check: distance deciles vs posted_rate & rate_per_mile
    df["dist_decile"] = pd.qcut(df["distance"], q=10)
    print("\n--- Distance Deciles vs posted_rate & rate_per_mile ---")
    dec_tbl = df.groupby("dist_decile", observed=False).agg(
        n=("posted_rate", "count"),
        dist_med=("distance", "median"),
        rate_med=("posted_rate", "median"),
        rpm_med=("rate_per_mile", "median"),
        rpm_mean=("rate_per_mile", "mean"),
    )
    print(dec_tbl.round(3).to_string())

    # Figure 3: Correlation Heatmap
    fig, ax = plt.subplots(figsize=(10, 8), dpi=160)
    sns.heatmap(
        pearson_corr,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.4,
        ax=ax,
    )
    ax.set_title("Numerical Correlation Matrix (Pearson, train_test.csv)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "03_correlation_heatmap.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 4: 2x2 Scatter / Relationship plots (sample 6,000 for readable scatter)
    sample = df.sample(n=min(6000, len(df)), random_state=42)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=160)

    axes[0, 0].scatter(sample["distance"], sample["posted_rate"], alpha=0.18, s=8, color=PALETTE[0])
    dist_bins = pd.qcut(df["distance"], q=20)
    d_trend = df.groupby(dist_bins, observed=False)[["distance", "posted_rate"]].median()
    axes[0, 0].plot(d_trend["distance"], d_trend["posted_rate"], color=PALETTE[3], linewidth=2.2, label="Binned Median")
    axes[0, 0].set_title("Distance vs posted_rate")
    axes[0, 0].set_xlabel("Distance (miles)")
    axes[0, 0].set_ylabel("posted_rate ($)")
    axes[0, 0].legend()

    axes[0, 1].scatter(sample["distance"], sample["rate_per_mile"].clip(upper=5.5), alpha=0.18, s=8, color=PALETTE[2])
    rpm_trend = df.groupby(dist_bins, observed=False)[["distance", "rate_per_mile"]].median()
    axes[0, 1].plot(rpm_trend["distance"], rpm_trend["rate_per_mile"], color=PALETTE[3], linewidth=2.2, label="Binned Median")
    axes[0, 1].set_title("Distance vs Diagnostic rate_per_mile (Nonlinear Taper)")
    axes[0, 1].set_xlabel("Distance (miles)")
    axes[0, 1].set_ylabel("rate_per_mile ($/mi, clipped @ 5.5)")
    axes[0, 1].legend()

    axes[1, 0].scatter(sample["weight"], sample["posted_rate"], alpha=0.18, s=8, color=PALETTE[4])
    axes[1, 0].axvline(0, color=PALETTE[3], linestyle="--", linewidth=1.2, label="weight = 0")
    axes[1, 0].set_title("Weight (Raw) vs posted_rate")
    axes[1, 0].set_xlabel("Weight (lb)")
    axes[1, 0].set_ylabel("posted_rate ($)")
    axes[1, 0].legend()

    axes[1, 1].scatter(sample["market_index"], sample["rate_per_mile"].clip(upper=5.5), alpha=0.18, s=8, color=PALETTE[1])
    mi_bins = pd.qcut(df["market_index"].dropna(), q=15)
    mi_trend = df.dropna(subset=["market_index"]).groupby(mi_bins, observed=False)[["market_index", "rate_per_mile"]].median()
    axes[1, 1].plot(mi_trend["market_index"], mi_trend["rate_per_mile"], color="black", linewidth=2.2, label="Binned Median")
    axes[1, 1].set_title("market_index vs Diagnostic rate_per_mile")
    axes[1, 1].set_xlabel("market_index")
    axes[1, 1].set_ylabel("rate_per_mile ($/mi, clipped @ 5.5)")
    axes[1, 1].legend()

    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Numerical Feature Relationships (train_test.csv)", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "04_numerical_relationships.png", bbox_inches="tight")
    plt.close(fig)


def analyze_categorical_features(train: pd.DataFrame) -> None:
    """Section 6: Equipment, pickup/delivery cities, and OD route analysis."""
    section("5. CATEGORICAL FEATURE ANALYSIS")
    df = train.copy()
    df["route"] = df["pickup"] + " -> " + df["delivery"]
    df["dist_band"] = pd.cut(
        df["distance"],
        bins=[0, 400, 800, 1500, 4000],
        labels=["Short (<=400)", "Med (400-800)", "Long (800-1500)", "XLong (>1500)"],
    )

    print("\n--- Equipment Summary ---")
    eq_summary = df.groupby("equipment").agg(
        count=("posted_rate", "count"),
        pct=("posted_rate", lambda s: len(s) / len(df) * 100),
        dist_mean=("distance", "mean"),
        rate_mean=("posted_rate", "mean"),
        rate_median=("posted_rate", "median"),
        rpm_mean=("rate_per_mile", "mean"),
        rpm_median=("rate_per_mile", "median"),
    )
    print(eq_summary.round(3).to_string())

    print("\n--- Equipment Median rate_per_mile ($/mi) by Distance Band ---")
    eq_band = df.pivot_table(index="dist_band", columns="equipment", values="rate_per_mile", aggfunc="median", observed=False)
    print(eq_band.round(4).to_string())

    # Pickup & delivery cities
    for col in ("pickup", "delivery"):
        city_tbl = df.groupby(col).agg(
            count=("posted_rate", "count"),
            dist_mean=("distance", "mean"),
            rate_mean=("posted_rate", "mean"),
            rate_median=("posted_rate", "median"),
            rpm_mean=("rate_per_mile", "mean"),
            rpm_median=("rate_per_mile", "median"),
        ).sort_values("rpm_median", ascending=False)
        print(f"\n--- Top 5 & Bottom 5 {col} cities by median rate_per_mile ---")
        print("Top 5:")
        print(city_tbl.head(5).round(3).to_string())
        print("Bottom 5:")
        print(city_tbl.tail(5).round(3).to_string())
        print(
            f"{col} frequency range: min={city_tbl['count'].min():,}, "
            f"median={city_tbl['count'].median():.0f}, max={city_tbl['count'].max():,}"
        )

    # Route analysis
    route_tbl = df.groupby("route").agg(
        count=("posted_rate", "count"),
        dist_med=("distance", "median"),
        rate_med=("posted_rate", "median"),
        rpm_med=("rate_per_mile", "median"),
    )
    print("\n--- Origin-Destination Route Summary ---")
    print(
        f"Unique routes: {len(route_tbl):,} | count quantiles: "
        f"min={route_tbl['count'].min()}, p25={route_tbl['count'].quantile(0.25):.0f}, "
        f"median={route_tbl['count'].median():.0f}, p75={route_tbl['count'].quantile(0.75):.0f}, "
        f"max={route_tbl['count'].max()}"
    )
    print(f"Routes with <= 3 loads: {(route_tbl['count'] <= 3).sum():,} | Routes with >= 30 loads: {(route_tbl['count'] >= 30).sum():,}")
    print("\nTop 8 most common routes:")
    print(route_tbl.sort_values("count", ascending=False).head(8).round(3).to_string())

    # Figure 5
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), dpi=160)
    eq_band.plot(kind="bar", ax=axes[0], color=[PALETTE[0], PALETTE[1], PALETTE[2]])
    axes[0].set_title("Median rate_per_mile by Equipment & Distance Band")
    axes[0].set_xlabel("Distance Band (miles)")
    axes[0].set_ylabel("Median rate_per_mile ($/mi)")
    axes[0].tick_params(axis="x", rotation=20)

    top_pu = df.groupby("pickup")["rate_per_mile"].median().sort_values(ascending=False)
    pu_extremes = pd.concat([top_pu.head(7), top_pu.tail(7)]).sort_values()
    pu_extremes.plot(kind="barh", color=PALETTE[0], ax=axes[1])
    axes[1].set_title("Pickup Cities: Highest & Lowest Median $/mi")
    axes[1].set_xlabel("Median rate_per_mile ($/mi)")

    top_de = df.groupby("delivery")["rate_per_mile"].median().sort_values(ascending=False)
    de_extremes = pd.concat([top_de.head(7), top_de.tail(7)]).sort_values()
    de_extremes.plot(kind="barh", color=PALETTE[2], ax=axes[2])
    axes[2].set_title("Delivery Cities: Highest & Lowest Median $/mi")
    axes[2].set_xlabel("Median rate_per_mile ($/mi)")

    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Categorical & Distance-Adjusted Pricing Analysis (train_test.csv)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "05_categorical_analysis.png", bbox_inches="tight")
    plt.close(fig)


def analyze_geography_and_cold_start(train: pd.DataFrame, val: pd.DataFrame) -> None:
    """Section 7: Unseen cities/lanes, coordinates, Haversine ratios, and anomalies."""
    section("6. GEOGRAPHIC & COLD-START ANALYSIS")
    train_cities = set(train["pickup"]).union(set(train["delivery"]))
    val_cities = set(val["pickup"]).union(set(val["delivery"]))
    unseen_cities = sorted(val_cities - train_cities)

    train_lanes = set(zip(train["pickup"], train["delivery"]))
    val_lane_series = list(zip(val["pickup"], val["delivery"]))
    unseen_lane_set = set(val_lane_series) - train_lanes

    val_unseen_pu = val["pickup"].isin(unseen_cities)
    val_unseen_de = val["delivery"].isin(unseen_cities)
    val_unseen_any_city = val_unseen_pu | val_unseen_de
    val_unseen_both_cities = val_unseen_pu & val_unseen_de
    val_unseen_lane_rows = pd.Series(val_lane_series).isin(unseen_lane_set).sum()

    print(f"Train unique cities: {len(train_cities)} | Validation unique cities: {len(val_cities)}")
    print(f"Unseen cities in validation ({len(unseen_cities)}): {unseen_cities}")
    print(
        f"Validation rows with unseen pickup={val_unseen_pu.sum():,}, unseen delivery={val_unseen_de.sum():,}, "
        f"either city unseen={val_unseen_any_city.sum():,} ({val_unseen_any_city.mean()*100:.2f}%), "
        f"both cities unseen={val_unseen_both_cities.sum():,}"
    )
    print(
        f"Train unique OD lanes: {len(train_lanes):,} | Validation unique OD lanes: {len(set(val_lane_series)):,} | "
        f"Unseen OD lanes in validation: {len(unseen_lane_set):,} covering {val_unseen_lane_rows:,} rows "
        f"({val_unseen_lane_rows/len(val)*100:.2f}%)"
    )

    # Build city coordinate lookup from train and val
    tr_coords = (
        pd.concat(
            [
                train[["pickup", "pickup_lat", "pickup_lon"]].rename(columns={"pickup": "city", "pickup_lat": "lat", "pickup_lon": "lon"}),
                train[["delivery", "delivery_lat", "delivery_lon"]].rename(columns={"delivery": "city", "delivery_lat": "lat", "delivery_lon": "lon"}),
            ]
        )
        .drop_duplicates()
        .reset_index(drop=True)
    )
    va_coords = (
        pd.concat(
            [
                val[["pickup", "pickup_lat", "pickup_lon"]].rename(columns={"pickup": "city", "pickup_lat": "lat", "pickup_lon": "lon"}),
                val[["delivery", "delivery_lat", "delivery_lon"]].rename(columns={"delivery": "city", "delivery_lat": "lat", "delivery_lon": "lon"}),
            ]
        )
        .drop_duplicates()
        .reset_index(drop=True)
    )
    print(f"City coordinate rows -> train unique (city,lat,lon)={len(tr_coords)} (unique cities={tr_coords['city'].nunique()}), val unique={len(va_coords)} (unique cities={va_coords['city'].nunique()})")

    # Nearest seen neighbor for each unseen city
    print("\n--- Unseen Validation Cities: Provided Coordinates & Nearest Seen Train City ---")
    unseen_df = va_coords[va_coords["city"].isin(unseen_cities)].copy()
    nearest_info = []
    for _, row in unseen_df.iterrows():
        dists = haversine_miles(row["lat"], row["lon"], tr_coords["lat"].values, tr_coords["lon"].values)
        idx = int(np.argmin(dists))
        nearest_info.append(
            {
                "unseen_city": row["city"],
                "lat": round(row["lat"], 4),
                "lon": round(row["lon"], 4),
                "nearest_seen_city": tr_coords.iloc[idx]["city"],
                "haversine_to_nearest_mi": round(float(dists[idx]), 2),
            }
        )
    print(pd.DataFrame(nearest_info).to_string(index=False))

    # Haversine & circuity ratio diagnostics
    for name, df in [("train_test", train), ("validation", val)]:
        hav = haversine_miles(df["pickup_lat"], df["pickup_lon"], df["delivery_lat"], df["delivery_lon"])
        ratio = df["distance"].values / hav
        anomalies = df[(ratio < 0.85) | (ratio > 2.5)].copy()
        anomalies["haversine"] = hav[(ratio < 0.85) | (ratio > 2.5)]
        anomalies["ratio"] = ratio[(ratio < 0.85) | (ratio > 2.5)]
        print(
            f"\n{name} distance/haversine ratio: min={ratio.min():.3f}, p5={np.percentile(ratio, 5):.3f}, "
            f"median={np.median(ratio):.3f}, p95={np.percentile(ratio, 95):.3f}, max={ratio.max():.3f} | "
            f"anomalies (<0.85 or >2.5): {len(anomalies)}"
        )
        if len(anomalies) > 0:
            print(
                anomalies[["pickup", "delivery", "distance", "haversine", "ratio"]]
                .drop_duplicates()
                .sort_values("ratio", ascending=False)
                .round(2)
                .to_string(index=False)
            )

    # Figure 6: Geographic map & circuity histogram
    city_rpm = train.groupby("pickup")["rate_per_mile"].median().rename("med_rpm")
    tr_plot = tr_coords.merge(city_rpm, left_on="city", right_index=True, how="left")

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), dpi=160)
    sc = axes[0].scatter(tr_plot["lon"], tr_plot["lat"], c=tr_plot["med_rpm"], cmap="viridis", s=65, edgecolor="black", linewidth=0.5, label="Seen Cities (64)")
    plt.colorbar(sc, ax=axes[0], label="Median Pickup $/mile (train_test)")
    axes[0].scatter(unseen_df["lon"], unseen_df["lat"], color=PALETTE[3], marker="^", s=110, edgecolor="black", label="Unseen Validation Cities (8)")
    for _, r in unseen_df.iterrows():
        axes[0].annotate(r["city"], (r["lon"], r["lat"]), xytext=(4, 4), textcoords="offset points", fontsize=8, fontweight="bold", color=PALETTE[3])
    axes[0].set_title("City Coordinates & Median Pickup $/mi (Dataset Coordinates)")
    axes[0].set_xlabel("Longitude")
    axes[0].set_ylabel("Latitude")
    axes[0].legend(loc="lower left")

    tr_hav = haversine_miles(train["pickup_lat"], train["pickup_lon"], train["delivery_lat"], train["delivery_lon"])
    tr_ratio = train["distance"].values / tr_hav
    sns.histplot(np.clip(tr_ratio, 0.8, 2.0), bins=60, color=PALETTE[0], ax=axes[1])
    axes[1].axvline(np.median(tr_ratio), color=PALETTE[3], linestyle="--", label=f"Median Ratio = {np.median(tr_ratio):.3f}")
    axes[1].set_title("Road Distance / Haversine Ratio (Clipped at 2.0)")
    axes[1].set_xlabel("distance / Haversine")
    axes[1].legend()

    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Geographic Coverage & Cold-Start Analysis", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "06_geographic_coverage.png", bbox_inches="tight")
    plt.close(fig)


def analyze_temporal_patterns(train: pd.DataFrame, val: pd.DataFrame) -> None:
    """Section 8: Daily, monthly, day-of-week, weekend, and day-of-month trends."""
    section("7. TEMPORAL ANALYSIS")
    daily = train.groupby("date_dt").agg(
        count=("posted_rate", "count"),
        rate_med=("posted_rate", "median"),
        rpm_med=("rate_per_mile", "median"),
        mi_mean=("market_index", "mean"),
    )
    monthly = train.groupby("month").agg(
        count=("posted_rate", "count"),
        rate_med=("posted_rate", "median"),
        rate_mean=("posted_rate", "mean"),
        rpm_med=("rate_per_mile", "median"),
        rpm_mean=("rate_per_mile", "mean"),
        mi_mean=("market_index", "mean"),
    )
    print("\n--- Monthly Temporal Summary (train_test) ---")
    print(monthly.round(4).to_string())

    dow_tbl = train.groupby(["dayofweek", "day_name"]).agg(
        count=("posted_rate", "count"),
        rate_med=("posted_rate", "median"),
        rpm_med=("rate_per_mile", "median"),
        rpm_mean=("rate_per_mile", "mean"),
    )
    print("\n--- Day-of-Week Summary (train_test) ---")
    print(dow_tbl.round(4).to_string())

    wknd_tbl = train.groupby("is_weekend").agg(
        count=("posted_rate", "count"),
        rate_med=("posted_rate", "median"),
        rpm_med=("rate_per_mile", "median"),
        rpm_mean=("rate_per_mile", "mean"),
        dist_med=("distance", "median"),
    )
    wknd_tbl.index = ["Weekday (Mon-Fri)", "Weekend (Sat-Sun)"]
    print("\n--- Weekday vs Weekend Summary (train_test) ---")
    print(wknd_tbl.round(4).to_string())

    dom_tbl = train.groupby("day_of_month").agg(rpm_med=("rate_per_mile", "median"), rate_med=("posted_rate", "median"))
    print(
        f"\nDay-of-month median $/mi range: min={dom_tbl['rpm_med'].min():.4f} (day {dom_tbl['rpm_med'].idxmin()}), "
        f"max={dom_tbl['rpm_med'].max():.4f} (day {dom_tbl['rpm_med'].idxmax()})"
    )

    # Compare dev vs validation feature distributions
    print("\n--- Feature Shift: Development (Jan-Oct) vs Validation (Nov-Dec) ---")
    print(f"Daily load volume -> train mean={len(train)/train['date_dt'].nunique():.1f}, val mean={len(val)/val['date_dt'].nunique():.1f}")
    print("Equipment share (%):")
    eq_shift = pd.DataFrame(
        {
            "train_pct": train["equipment"].value_counts(normalize=True) * 100,
            "val_pct": val["equipment"].value_counts(normalize=True) * 100,
        }
    )
    print(eq_shift.round(2).to_string())

    # Figure 7
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), dpi=160)
    axes[0, 0].plot(daily.index, daily["rate_med"], alpha=0.35, color=PALETTE[0], label="Daily Median")
    axes[0, 0].plot(daily.index, daily["rate_med"].rolling(7).mean(), color=PALETTE[3], linewidth=2, label="7-Day Rolling Mean")
    axes[0, 0].set_title("Daily Median posted_rate (Jan–Oct 2025)")
    axes[0, 0].set_ylabel("posted_rate ($)")
    axes[0, 0].legend()

    axes[0, 1].plot(daily.index, daily["rpm_med"], alpha=0.35, color=PALETTE[2], label="Daily Median")
    axes[0, 1].plot(daily.index, daily["rpm_med"].rolling(7).mean(), color=PALETTE[3], linewidth=2, label="7-Day Rolling Mean")
    axes[0, 1].set_title("Daily Median rate_per_mile (Jan–Oct 2025)")
    axes[0, 1].set_ylabel("rate_per_mile ($/mi)")
    axes[0, 1].legend()

    x_m = np.arange(len(monthly))
    axes[1, 0].bar(x_m, monthly["rpm_med"], color=PALETTE[0], alpha=0.85)
    axes[1, 0].set_xticks(x_m)
    axes[1, 0].set_xticklabels(monthly.index, rotation=35)
    axes[1, 0].set_title("Monthly Median rate_per_mile ($/mi)")
    axes[1, 0].set_ylabel("Median rate_per_mile ($/mi)")

    dow_reset = dow_tbl.reset_index()
    axes[1, 1].bar(dow_reset["day_name"], dow_reset["rpm_med"], color=PALETTE[1])
    axes[1, 1].set_ylim(dow_reset["rpm_med"].min() * 0.95, dow_reset["rpm_med"].max() * 1.03)
    axes[1, 1].set_title("Median rate_per_mile by Day of Week")
    axes[1, 1].set_ylabel("Median rate_per_mile ($/mi)")

    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Temporal Pricing Patterns (train_test.csv)", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "07_temporal_trends.png", bbox_inches="tight")
    plt.close(fig)


def analyze_quote_signal(train: pd.DataFrame, val: pd.DataFrame) -> None:
    """Section 9: Rigorous quote_signal leakage & regime-shift investigation."""
    section("8. CRITICAL quote_signal LEAKAGE & RELIABILITY INVESTIGATION")
    df = train.copy()
    df["qs_x_dist"] = df["quote_signal"] * df["distance"]
    df["qs_resid"] = df["quote_signal"] - df["rate_per_mile"]
    df["qs_abs_err"] = df["qs_resid"].abs()
    df["rate_err"] = df["posted_rate"] - df["qs_x_dist"]

    print(
        f"Overall Pearson corr(quote_signal, rate_per_mile) = {df['quote_signal'].corr(df['rate_per_mile']):.5f}"
    )
    print(
        f"Overall Spearman corr(quote_signal, rate_per_mile) = {df['quote_signal'].corr(df['rate_per_mile'], method='spearman'):.5f}"
    )
    print(
        f"Overall Pearson corr(quote_signal * distance, posted_rate) = {df['qs_x_dist'].corr(df['posted_rate']):.5f}"
    )
    print(
        f"Overall MAE(quote_signal vs rpm) = {df['qs_abs_err'].mean():.4f} | "
        f"MedAE = {df['qs_abs_err'].median():.4f} | "
        f"MAE(qs*dist vs posted_rate) = ${df['rate_err'].abs().mean():.2f}"
    )

    # Monthly reliability breakdown
    m_rows = []
    for month, grp in df.groupby("month"):
        m_rows.append(
            {
                "month": month,
                "n": len(grp),
                "pearson_qs_rpm": grp["quote_signal"].corr(grp["rate_per_mile"]),
                "spearman_qs_rpm": grp["quote_signal"].corr(grp["rate_per_mile"], method="spearman"),
                "pearson_qsd_rate": grp["qs_x_dist"].corr(grp["posted_rate"]),
                "med_abs_err_rpm": grp["qs_abs_err"].median(),
                "mae_rpm": grp["qs_abs_err"].mean(),
                "rmse_rpm": np.sqrt((grp["qs_resid"] ** 2).mean()),
                "mean_bias_qs_minus_rpm": grp["qs_resid"].mean(),
                "med_rate_err_$": grp["rate_err"].abs().median(),
                "mae_rate_$": grp["rate_err"].abs().mean(),
                "pct_within_0.05": (grp["qs_abs_err"] <= 0.05).mean() * 100,
            }
        )
    m_df = pd.DataFrame(m_rows)
    print("\n--- Monthly quote_signal Reliability Breakdown ---")
    print(m_df.round(4).to_string(index=False))

    # Daily reliability check: how many days are "tight" (median abs err < 0.05) vs "shifted"?
    daily_qs = df.groupby("date_dt").agg(
        month=("month", "first"),
        med_abs_err=("qs_abs_err", "median"),
        pct_within_005=("qs_abs_err", lambda s: (s <= 0.05).mean() * 100),
        corr_qs_rpm=("quote_signal", lambda s: s.corr(df.loc[s.index, "rate_per_mile"])),
    )
    daily_qs["regime"] = np.where(daily_qs["med_abs_err"] < 0.05, "Tight (<0.05)", "Shifted (>=0.05)")
    print("\n--- Daily Regime Counts by Month ---")
    print(pd.crosstab(daily_qs["month"], daily_qs["regime"]).to_string())

    # Residual diagnostics in Tight vs Shifted months
    tight_months = ["2025-01", "2025-02", "2025-03", "2025-06", "2025-09"]
    df["regime"] = np.where(df["month"].isin(tight_months), "Tight Months (1,2,3,6,9)", "Shifted Months (4,5,7,8,10)")
    print("\n--- Residual Quantiles (quote_signal - rate_per_mile) by Regime ---")
    for reg, g in df.groupby("regime"):
        q = g["qs_resid"].quantile([0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
        print(f"\n{reg} (n={len(g):,}):")
        print(q.round(4).to_string())
        print(
            f"  Extreme RPM (>4 or <1) median |qs - rpm|: "
            f"{g.loc[(g['rate_per_mile'] < 1) | (g['rate_per_mile'] > 4), 'qs_abs_err'].median():.4f}"
        )

    # Check if quote_signal is correlated with market_index or date in shifted months
    shifted_g = df[~df["month"].isin(tight_months)]
    print(
        f"\nIn shifted months, corr(qs_resid, market_index)={shifted_g['qs_resid'].corr(shifted_g['market_index']):.4f}, "
        f"corr(quote_signal / rate_per_mile, market_index)="
        f"{(shifted_g['quote_signal'] / shifted_g['rate_per_mile']).corr(shifted_g['market_index']):.4f}"
    )

    # Compare train_test vs validation quote_signal distribution (Nov & Dec)
    print("\n--- quote_signal Distribution: Train vs Validation (Nov vs Dec) ---")
    val_nov = val[val["month"] == "2025-11"]["quote_signal"]
    val_dec = val[val["month"] == "2025-12"]["quote_signal"]
    for label, s in [
        ("train_test (Jan-Oct)", df["quote_signal"]),
        ("train tight months", df.loc[df["month"].isin(tight_months), "quote_signal"]),
        ("train shifted months", df.loc[~df["month"].isin(tight_months), "quote_signal"]),
        ("validation ALL (Nov-Dec)", val["quote_signal"]),
        ("validation 2025-11", val_nov),
        ("validation 2025-12", val_dec),
    ]:
        print(
            f"  {label:24s}: n={len(s):5,}, mean={s.mean():.4f}, std={s.std():.4f}, "
            f"median={s.median():.4f}, [p5={s.quantile(0.05):.4f}, p95={s.quantile(0.95):.4f}]"
        )

    # Figure 8: Monthly scatter & diagnostics
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5), dpi=160)
    samp = df.sample(n=min(8000, len(df)), random_state=42)
    for reg, col_c in [("Tight Months (1,2,3,6,9)", PALETTE[0]), ("Shifted Months (4,5,7,8,10)", PALETTE[3])]:
        sub = samp[samp["regime"] == reg]
        axes[0, 0].scatter(sub["rate_per_mile"].clip(upper=4.5), sub["quote_signal"], alpha=0.22, s=8, color=col_c, label=reg)
    lims = [0.7, 3.8]
    axes[0, 0].plot(lims, lims, "k--", linewidth=1.2, label="y = x (exact match)")
    axes[0, 0].set_title("quote_signal vs actual rate_per_mile by Month Regime")
    axes[0, 0].set_xlabel("Actual rate_per_mile ($/mi, clipped @ 4.5)")
    axes[0, 0].set_ylabel("quote_signal")
    axes[0, 0].legend()

    x_m = np.arange(len(m_df))
    axes[0, 1].bar(x_m, m_df["med_abs_err_rpm"], color=[PALETTE[0] if m in tight_months else PALETTE[3] for m in m_df["month"]])
    axes[0, 1].set_xticks(x_m)
    axes[0, 1].set_xticklabels(m_df["month"], rotation=35)
    axes[0, 1].set_title("Monthly Median |quote_signal - rate_per_mile|")
    axes[0, 1].set_ylabel("Median Abs Error ($/mi)")

    sns.histplot(df.loc[df["month"].isin(tight_months), "qs_resid"].clip(-1.5, 1.5), bins=60, color=PALETTE[0], alpha=0.5, label="Tight Months", stat="density", ax=axes[1, 0])
    sns.histplot(df.loc[~df["month"].isin(tight_months), "qs_resid"].clip(-1.5, 1.5), bins=60, color=PALETTE[3], alpha=0.5, label="Shifted Months", stat="density", ax=axes[1, 0])
    axes[1, 0].axvline(0, color="black", linestyle="--", linewidth=1)
    axes[1, 0].set_title("Residual Distribution: quote_signal - rate_per_mile")
    axes[1, 0].set_xlabel("quote_signal - rate_per_mile ($/mi)")
    axes[1, 0].legend()

    sns.kdeplot(df["quote_signal"], color=PALETTE[0], label="train_test (Jan-Oct)", linewidth=2, ax=axes[1, 1])
    sns.kdeplot(val_nov, color=PALETTE[1], label="validation Nov 2025", linewidth=2, ax=axes[1, 1])
    sns.kdeplot(val_dec, color=PALETTE[3], label="validation Dec 2025", linewidth=2, ax=axes[1, 1])
    axes[1, 1].set_title("quote_signal Distribution: Train vs Validation")
    axes[1, 1].set_xlabel("quote_signal")
    axes[1, 1].legend()

    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("quote_signal Leakage & Regime-Shift Investigation", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "08_quote_signal_investigation.png", bbox_inches="tight")
    plt.close(fig)


def analyze_market_index(train: pd.DataFrame, val: pd.DataFrame) -> None:
    """Section 10: market_index temporal trends, within-day variation, and shift."""
    section("9. MARKET INDEX DISTRIBUTION SHIFT & RELATIONSHIP TO RATES")
    tr_mi_daily = train.groupby("date_dt")["market_index"].agg(["mean", "std", "min", "max"])
    va_mi_daily = val.groupby("date_dt")["market_index"].agg(["mean", "std", "min", "max"])

    print(
        f"Train market_index: mean={train['market_index'].mean():.4f}, std={train['market_index'].std():.4f}, "
        f"within-day mean std={tr_mi_daily['std'].mean():.5f}"
    )
    print(
        f"Val   market_index: mean={val['market_index'].mean():.4f}, std={val['market_index'].std():.4f}, "
        f"within-day mean std={va_mi_daily['std'].mean():.5f}"
    )
    print("\nMonthly market_index summary (train & validation):")
    m_tr = train.groupby("month")["market_index"].agg(["count", "mean", "std", "min", "max"])
    m_va = val.groupby("month")["market_index"].agg(["count", "mean", "std", "min", "max"])
    print(pd.concat([m_tr, m_va]).round(4).to_string())

    # Check if within-day market_index variation relates to pickup/delivery coords or equipment
    tr_copy = train.dropna(subset=["market_index"]).copy()
    tr_copy["mi_within_day_dev"] = tr_copy["market_index"] - tr_copy.groupby("date_dt")["market_index"].transform("mean")
    print(
        "\nWithin-day market_index deviation correlations: "
        f"rate_per_mile={tr_copy['mi_within_day_dev'].corr(tr_copy['rate_per_mile']):.4f}, "
        f"pickup_lat={tr_copy['mi_within_day_dev'].corr(tr_copy['pickup_lat']):.4f}, "
        f"pickup_lon={tr_copy['mi_within_day_dev'].corr(tr_copy['pickup_lon']):.4f}, "
        f"distance={tr_copy['mi_within_day_dev'].corr(tr_copy['distance']):.4f}"
    )
    print("Within-day deviation mean by equipment:")
    print(tr_copy.groupby("equipment")["mi_within_day_dev"].agg(["mean", "std"]).round(5).to_string())

    # Distance-adjusted rate_per_mile vs market_index by equipment
    tr_copy["rpm_minus_eq_dist_med"] = tr_copy["rate_per_mile"] - tr_copy.groupby(
        ["equipment", pd.qcut(tr_copy["distance"], 10)], observed=False
    )["rate_per_mile"].transform("median")
    print(
        f"corr(market_index, distance+equipment-adjusted rate_per_mile) = "
        f"{tr_copy['market_index'].corr(tr_copy['rpm_minus_eq_dist_med']):.4f}"
    )

    # Figure 9
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), dpi=160)
    sns.kdeplot(train["market_index"].dropna(), color=PALETTE[0], fill=True, alpha=0.25, label="train_test (Jan–Oct)", ax=axes[0, 0])
    sns.kdeplot(val["market_index"].dropna(), color=PALETTE[1], fill=True, alpha=0.25, label="validation (Nov–Dec)", ax=axes[0, 0])
    axes[0, 0].set_title("market_index Distribution Shift")
    axes[0, 0].set_xlabel("market_index")
    axes[0, 0].legend()

    axes[0, 1].plot(tr_mi_daily.index, tr_mi_daily["mean"], color=PALETTE[0], label="train_test Daily Mean")
    axes[0, 1].plot(va_mi_daily.index, va_mi_daily["mean"], color=PALETTE[1], label="validation Daily Mean")
    axes[0, 1].set_title("Daily Mean market_index Across 2025")
    axes[0, 1].set_ylabel("market_index")
    axes[0, 1].legend()

    mi_q = pd.qcut(tr_copy["market_index"], q=12)
    for eq, col_c in zip(["Dry Van", "Reefer", "Flatbed"], [PALETTE[0], PALETTE[2], PALETTE[1]]):
        sub = tr_copy[tr_copy["equipment"] == eq]
        grp = sub.groupby(mi_q.loc[sub.index], observed=False)[["market_index", "rate_per_mile"]].median()
        axes[1, 0].plot(grp["market_index"], grp["rate_per_mile"], marker="o", markersize=4, color=col_c, label=eq)
    axes[1, 0].set_title("market_index vs Median rate_per_mile by Equipment")
    axes[1, 0].set_xlabel("market_index")
    axes[1, 0].set_ylabel("Median rate_per_mile ($/mi)")
    axes[1, 0].legend()

    sns.histplot(tr_copy["mi_within_day_dev"], bins=60, color=PALETTE[4], ax=axes[1, 1])
    axes[1, 1].set_title("Within-Day market_index Deviation (mi - daily_mean)")
    axes[1, 1].set_xlabel("Within-day deviation")

    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("market_index Shift & Rate Relationship", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "09_market_index_analysis.png", bbox_inches="tight")
    plt.close(fig)


def analyze_december_compatibility(train: pd.DataFrame, val: pd.DataFrame, dec: pd.DataFrame) -> None:
    """Section 11: Analyze historical Lexington->Fort Wayne Dry Van loads and schema gap."""
    section("10. DECEMBER PREDICTION COMPATIBILITY (Lexington -> Fort Wayne, Dry Van)")
    lane_tr = train[(train["pickup"] == "Lexington") & (train["delivery"] == "Fort Wayne")]
    lane_tr_dv = lane_tr[lane_tr["equipment"] == "Dry Van"]
    lane_va = val[(val["pickup"] == "Lexington") & (val["delivery"] == "Fort Wayne")]

    print(f"train_test Lexington->Fort Wayne loads: total={len(lane_tr)}, Dry Van={len(lane_tr_dv)}")
    print(f"validation Lexington->Fort Wayne loads: total={len(lane_va)}, Dry Van={(lane_va['equipment'] == 'Dry Van').sum()}")
    if len(lane_tr_dv) > 0:
        print(
            lane_tr_dv[["distance", "weight", "posted_rate", "rate_per_mile", "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]]
            .describe()
            .round(4)
            .to_string()
        )
    print("\nMissing columns in december_chart_inputs.csv compared to validation.csv:")
    print(sorted(set(val.columns) - set(dec.columns) - {"date_dt", "month", "dayofweek", "day_name", "is_weekend", "day_of_month"}))
    print(f"december_chart_inputs.csv weekday mix:\n{dec['day_name'].value_counts().to_string()}")


def main() -> int:
    """Run all Phase 2 EDA analyses and save figures."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    train, val, dec = load_data()
    analyze_target(train)
    analyze_missing_values(train, val)
    analyze_negative_weights(train, val)
    analyze_numerical_features(train)
    analyze_categorical_features(train)
    analyze_geography_and_cold_start(train, val)
    analyze_temporal_patterns(train, val)
    analyze_quote_signal(train, val)
    analyze_market_index(train, val)
    analyze_december_compatibility(train, val, dec)

    saved = sorted(p.name for p in FIGURES_DIR.glob("*.png"))
    section("11. GENERATED VISUALIZATIONS")
    for fname in saved:
        print(f"  - reports/figures/{fname}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
