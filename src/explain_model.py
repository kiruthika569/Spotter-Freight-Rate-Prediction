"""Explainability, SHAP tracing, December analysis, and sensitivity script.

Loads the already-trained unified CatBoost model and preprocessor from
``models/`` without retraining or modifying any submission files.

Generates:
- reports/figures/14_global_feature_importance.png
- reports/figures/15_individual_prediction_explanation.png
- reports/figures/16_prediction_sensitivity.png
"""

from __future__ import annotations

from pathlib import Path
import sys

from catboost import Pool
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.feature_engineering import build_features, get_feature_columns
from src.modeling import MIN_PREDICTED_RATE
from src.preprocessing import FreightPreprocessor


DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
FIGURES_DIR = ROOT_DIR / "reports" / "figures"

VAL_PATH = DATA_DIR / "validation.csv"
SUB_PATH = ROOT_DIR / "validation_predictions.csv"
DEC_PATH = DATA_DIR / "december_chart_inputs.csv"

PALETTE = ["#064A56", "#D97706", "#2563EB", "#DC2626", "#059669"]


def section(title: str) -> None:
    bar = "=" * 84
    print(f"\n{bar}\n{title}\n{bar}")


def load_model_and_data():
    prep = FreightPreprocessor.load(MODELS_DIR / "preprocessor.joblib")
    model = joblib.load(MODELS_DIR / "model_full.joblib")
    val_df = pd.read_csv(VAL_PATH)
    sub_df = pd.read_csv(SUB_PATH)
    dec_df = pd.read_csv(DEC_PATH)
    return prep, model, val_df, sub_df, dec_df


def compute_shap_breakdown(
    model,
    X: pd.DataFrame,
    distances: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute CatBoost SHAP values in rate-per-mile and verify exact additivity."""
    cat_cols = get_feature_columns(model.include_market_index)["categorical"]
    pool = Pool(X, cat_features=cat_cols)
    raw_shap = np.asarray(model.estimator.get_feature_importance(pool, type="ShapValues"), dtype=float)
    shap_rpm = raw_shap[:, :-1]
    base_rpm = raw_shap[:, -1]
    pred_rpm = np.asarray(model.estimator.predict(X), dtype=float)

    reconstructed_rpm = base_rpm + shap_rpm.sum(axis=1)
    max_diff = float(np.max(np.abs(reconstructed_rpm - pred_rpm)))
    assert max_diff < 1e-6, f"SHAP additivity failed! max_diff={max_diff}"

    pred_rate = np.maximum(pred_rpm * distances, MIN_PREDICTED_RATE)
    return base_rpm, shap_rpm, pred_rpm, pred_rate


def explain_global_importance(model) -> pd.DataFrame:
    section("1. GLOBAL FEATURE IMPORTANCE (CatBoost PredictionValuesChange)")
    feature_cols = get_feature_columns(model.include_market_index)["all"]
    importances = np.asarray(model.estimator.get_feature_importance(), dtype=float)
    imp_df = (
        pd.DataFrame({"feature": feature_cols, "importance": importances})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
    print(imp_df.round(4).to_string(index=False))

    top15 = imp_df.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9.5, 6.2), dpi=160)
    ax.barh(top15["feature"], top15["importance"], color=PALETTE[0])
    for idx, val in enumerate(top15["importance"]):
        ax.text(val + 0.3, idx, f"{val:.2f}%", va="center", fontsize=8.5)
    ax.set_xlim(0, top15["importance"].max() * 1.15)
    ax.set_xlabel("CatBoost Feature Importance (% PredictionValuesChange)")
    ax.set_title("Top 15 Global Feature Importances — Unified CatBoost (127 Trees)", fontsize=12, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "14_global_feature_importance.png", bbox_inches="tight")
    plt.close(fig)
    return imp_df


def trace_three_validation_loads(
    prep: FreightPreprocessor,
    model,
    val_df: pd.DataFrame,
    sub_df: pd.DataFrame,
) -> None:
    section("2. TRACING THREE ACTUAL VALIDATION PREDICTIONS & LOCAL SHAP")
    # Pick deterministic short, medium (missing weight), and long distance records
    short_id = val_df.loc[val_df["distance"] < 350, "load_id"].iloc[0]
    med_id = val_df.loc[(val_df["distance"].between(700, 1200)) & (val_df["weight"].isna()), "load_id"].iloc[0]
    long_id = val_df.loc[val_df["distance"] > 2500, "load_id"].iloc[0]
    selected_ids = [short_id, med_id, long_id]
    labels = ["Short-Distance Load", "Medium-Distance Load (Missing Weight)", "Long-Distance Load"]

    sample_raw = val_df.set_index("load_id").loc[selected_ids].reset_index()
    sample_clean = prep.transform(sample_raw, include_market_index=model.include_market_index)
    X_sample = build_features(sample_clean, include_market_index=model.include_market_index)
    distances = sample_raw["distance"].to_numpy(dtype=float)

    base_rpm, shap_rpm, pred_rpm, pred_rate = compute_shap_breakdown(model, X_sample, distances)
    sub_map = dict(zip(sub_df["load_id"].astype(str), sub_df["predicted_rate"].astype(float)))
    feature_cols = list(X_sample.columns)

    fig, axes = plt.subplots(1, 3, figsize=(17, 5.8), dpi=160)

    for idx, (lid, lbl) in enumerate(zip(selected_ids, labels)):
        saved_rate = sub_map[lid]
        diff = abs(pred_rate[idx] - saved_rate)
        assert diff < 1e-9, f"Mismatch for {lid}: calc={pred_rate[idx]} vs saved={saved_rate}"

        print(f"\n--- [{idx + 1}] {lbl}: {lid} ---")
        print("Original input:")
        print(sample_raw.iloc[idx].to_dict())
        print("Cleaned input:")
        print(sample_clean.iloc[idx].to_dict())
        print("All 33 engineered features:")
        print(X_sample.iloc[idx].to_dict())
        print(
            f"Prediction check -> base_rpm=${base_rpm[idx]:.5f}/mi | "
            f"sum(SHAP_rpm)={shap_rpm[idx].sum():+.5f}/mi | "
            f"pred_rpm=${pred_rpm[idx]:.5f}/mi | distance={distances[idx]:.1f} mi | "
            f"calc_rate=${pred_rate[idx]:.4f} | saved_rate=${saved_rate:.4f} (diff={diff:.2e})"
        )

        # Top positive and negative SHAP contributions
        s_df = pd.DataFrame(
            {
                "feature": feature_cols,
                "value": [X_sample.iloc[idx][c] for c in feature_cols],
                "shap_rpm": shap_rpm[idx],
                "shap_usd": shap_rpm[idx] * distances[idx],
            }
        )
        print("Top 5 positive SHAP contributors:")
        print(s_df.sort_values("shap_rpm", ascending=False).head(5).round(4).to_string(index=False))
        print("Top 5 negative SHAP contributors:")
        print(s_df.sort_values("shap_rpm", ascending=True).head(5).round(4).to_string(index=False))

        # Plot top 10 by |shap_rpm|
        top10 = s_df.assign(abs_s=s_df["shap_rpm"].abs()).sort_values("abs_s", ascending=False).head(10).iloc[::-1]
        colors = [PALETTE[0] if v >= 0 else PALETTE[3] for v in top10["shap_rpm"]]
        axes[idx].barh(top10["feature"], top10["shap_rpm"], color=colors)
        axes[idx].axvline(0, color="black", linewidth=1)
        axes[idx].set_title(
            f"{lid} ({sample_raw.iloc[idx]['pickup']}->{sample_raw.iloc[idx]['delivery']})\n"
            f"{distances[idx]:.0f} mi | {sample_raw.iloc[idx]['equipment']} | "
            f"RPM={pred_rpm[idx]:.3f}/mi -> {pred_rate[idx]:.2f} USD",
            fontsize=9.5,
        )
        axes[idx].set_xlabel("SHAP Contribution ($/mile)")
        axes[idx].spines[["top", "right"]].set_visible(False)
        axes[idx].grid(axis="x", alpha=0.3)

    fig.suptitle(
        f"Local CatBoost SHAP Explanations (Baseline E[RPM] = ${base_rpm[0]:.4f}/mi)",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "15_individual_prediction_explanation.png", bbox_inches="tight")
    plt.close(fig)


def explain_december_dates(prep: FreightPreprocessor, model, dec_df: pd.DataFrame) -> None:
    section("3. DECEMBER PREDICTIONS EXPLANATION (Dec 1, Dec 15, Dec 31)")
    target_dates = ["2025-12-01", "2025-12-15", "2025-12-31"]
    sub = dec_df[dec_df["date"].isin(target_dates)].copy().reset_index(drop=True)
    clean = prep.transform(sub, include_market_index=model.include_market_index, allow_same_date_market_impute=False)
    X_dec = build_features(clean, include_market_index=model.include_market_index)
    distances = sub["distance"].to_numpy(dtype=float)

    base_rpm, shap_rpm, pred_rpm, pred_rate = compute_shap_breakdown(model, X_dec, distances)
    feature_cols = list(X_dec.columns)
    date_cols = [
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

    print(
        f"Recovered coordinates -> Lexington: ({clean.loc[0, 'pickup_lat']:.5f}, {clean.loc[0, 'pickup_lon']:.5f}) | "
        f"Fort Wayne: ({clean.loc[0, 'delivery_lat']:.5f}, {clean.loc[0, 'delivery_lon']:.5f})"
    )
    print(f"Baseline E[RPM] = ${base_rpm[0]:.5f}/mi (${base_rpm[0] * 360:.2f} at 360 mi)")

    for idx, dt_str in enumerate(target_dates):
        day_name = pd.to_datetime(dt_str).day_name()
        print(f"\n--- {dt_str} ({day_name}) ---")
        print(
            f"Saved predicted_rate=${sub.loc[idx, 'predicted_rate']:.4f} | "
            f"Calc RPM=${pred_rpm[idx]:.5f}/mi | Calc Rate=${pred_rate[idx]:.4f}"
        )
        print("Date-derived features:")
        print({c: round(float(X_dec.loc[idx, c]), 5) for c in date_cols})
        s_df = pd.DataFrame({"feature": feature_cols, "shap_rpm": shap_rpm[idx], "shap_usd": shap_rpm[idx] * 360.0})
        print("Top 8 contributors by |SHAP|:")
        print(
            s_df.assign(abs_s=s_df["shap_rpm"].abs())
            .sort_values("abs_s", ascending=False)
            .head(8)
            .drop(columns=["abs_s"])
            .round(4)
            .to_string(index=False)
        )
        date_shap_sum = float(s_df.loc[s_df["feature"].isin(date_cols), "shap_usd"].sum())
        print(f"Net dollar SHAP contribution from date-derived features: ${date_shap_sum:+.2f}")


def run_sensitivity_analysis(prep: FreightPreprocessor, model, dec_df: pd.DataFrame) -> None:
    section("4. ONE-AT-A-TIME SENSITIVITY ANALYSIS (Base: Lexington->Fort Wayne, Dec 15)")
    base_row = dec_df[dec_df["date"] == "2025-12-15"].iloc[0].to_dict()

    def eval_scenarios(rows: list[dict], vary_col: str) -> pd.DataFrame:
        df_s = pd.DataFrame(rows)
        clean = prep.transform(df_s, include_market_index=model.include_market_index, allow_same_date_market_impute=False)
        X_s = build_features(clean, include_market_index=model.include_market_index)
        pred_rpm = np.asarray(model.estimator.predict(X_s), dtype=float)
        pred_rate = model.predict(X_s)
        return pd.DataFrame(
            {
                vary_col: df_s[vary_col],
                "pred_rpm": pred_rpm,
                "pred_rate": pred_rate,
            }
        )

    # 1. Synthetic Distance Sensitivity
    dist_vals = [100, 360, 500, 1000, 2000]
    dist_df = eval_scenarios([{**base_row, "distance": d} for d in dist_vals], "distance")
    print("\n[Synthetic Distance Sensitivity - fixed route coords]:")
    print(dist_df.round(4).to_string(index=False))

    # 2. Weight Sensitivity
    wt_vals = [10000, 20000, 32000, 45000]
    wt_df = eval_scenarios([{**base_row, "weight": w} for w in wt_vals], "weight")
    print("\n[Weight Sensitivity]:")
    print(wt_df.round(4).to_string(index=False))

    # 3. Equipment Sensitivity
    eq_vals = ["Dry Van", "Flatbed", "Reefer"]
    eq_df = eval_scenarios([{**base_row, "equipment": eq} for eq in eq_vals], "equipment")
    print("\n[Equipment Sensitivity]:")
    print(eq_df.round(4).to_string(index=False))

    # 4. Date Sensitivity (Week of Dec 15 Mon - Dec 21 Sun)
    week_dates = [f"2025-12-{d:02d}" for d in range(15, 22)]
    dt_df = eval_scenarios([{**base_row, "date": dt} for dt in week_dates], "date")
    dt_df["day_label"] = pd.to_datetime(dt_df["date"]).dt.strftime("%b %d (%a)")
    print("\n[Date Sensitivity (Mon Dec 15 - Sun Dec 21)]:")
    print(dt_df[["date", "day_label", "pred_rpm", "pred_rate"]].round(4).to_string(index=False))

    # Plot 2x2 figure
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9), dpi=160)

    ax_d = axes[0, 0]
    ax_d.plot(dist_df["distance"], dist_df["pred_rate"], marker="o", color=PALETTE[0], linewidth=2, label="Total Rate ($)")
    ax_d.set_title("Synthetic Distance Test (Fixed Route Coords)")
    ax_d.set_xlabel("Hypothetical Distance (miles)")
    ax_d.set_ylabel("Predicted Rate ($)", color=PALETTE[0])
    ax_d2 = ax_d.twinx()
    ax_d2.plot(dist_df["distance"], dist_df["pred_rpm"], marker="s", linestyle="--", color=PALETTE[1], label="RPM ($/mi)")
    ax_d2.set_ylabel("Predicted RPM ($/mile)", color=PALETTE[1])
    ax_d2.spines["top"].set_visible(False)

    axes[0, 1].plot(wt_df["weight"] / 1000.0, wt_df["pred_rate"], marker="o", color=PALETTE[2], linewidth=2)
    for _, r in wt_df.iterrows():
        axes[0, 1].annotate(f"${r['pred_rate']:.2f}", (r["weight"] / 1000.0, r["pred_rate"]), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=8.5)
    axes[0, 1].set_title("Weight Sensitivity (360 mi, Dry Van, Dec 15)")
    axes[0, 1].set_xlabel("Weight (1,000 lb)")
    axes[0, 1].set_ylabel("Predicted Rate ($)")
    axes[0, 1].set_ylim(wt_df["pred_rate"].min() - 10, wt_df["pred_rate"].max() + 15)

    axes[1, 0].bar(eq_df["equipment"], eq_df["pred_rate"], color=[PALETTE[0], PALETTE[1], PALETTE[2]])
    for idx, val in enumerate(eq_df["pred_rate"]):
        axes[1, 0].text(idx, val + 8, f"${val:.2f}\n(${eq_df.iloc[idx]['pred_rpm']:.2f}/mi)", ha="center", fontsize=8.5)
    axes[1, 0].set_title("Equipment Sensitivity (360 mi, 32,000 lb, Dec 15)")
    axes[1, 0].set_ylabel("Predicted Rate ($)")
    axes[1, 0].set_ylim(0, eq_df["pred_rate"].max() * 1.18)

    axes[1, 1].plot(dt_df["day_label"], dt_df["pred_rate"], marker="o", color=PALETTE[4], linewidth=2)
    axes[1, 1].tick_params(axis="x", rotation=25)
    axes[1, 1].set_title("Weekday vs Weekend Sensitivity (Dec 15–21, 2025)")
    axes[1, 1].set_ylabel("Predicted Rate ($)")
    axes[1, 1].set_ylim(dt_df["pred_rate"].min() - 5, dt_df["pred_rate"].max() + 5)

    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.3)

    fig.suptitle("One-at-a-Time Sensitivity Analysis (Base: Lexington → Fort Wayne)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "16_prediction_sensitivity.png", bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    prep, model, val_df, sub_df, dec_df = load_model_and_data()
    explain_global_importance(model)
    trace_three_validation_loads(prep, model, val_df, sub_df)
    explain_december_dates(prep, model, dec_df)
    run_sensitivity_analysis(prep, model, dec_df)
    print("\nSaved explainability figures in reports/figures/: 14, 15, 16.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
