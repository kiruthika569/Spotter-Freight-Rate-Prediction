"""Model evaluation metrics, stratified reporting, and diagnostic plots."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


PALETTE = ["#064A56", "#D97706", "#2563EB", "#DC2626", "#059669"]


def compute_regression_metrics(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
) -> dict[str, float]:
    """Compute MAE, RMSE, MAPE (%), and R^2 on finite predictions."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    if len(yt) == 0:
        return {"n": 0, "mae": np.nan, "rmse": np.nan, "mape_pct": np.nan, "r2": np.nan}

    mae = float(mean_absolute_error(yt, yp))
    rmse = float(np.sqrt(mean_squared_error(yt, yp)))
    mape = float(np.mean(np.abs((yt - yp) / np.maximum(np.abs(yt), 1e-6))) * 100.0)
    r2 = float(r2_score(yt, yp)) if len(yt) > 1 else np.nan
    return {"n": int(len(yt)), "mae": mae, "rmse": rmse, "mape_pct": mape, "r2": r2}


def evaluate_stratified(
    eval_df: pd.DataFrame,
    y_pred: np.ndarray | pd.Series,
    train_routes: set[tuple[str, str]] | None = None,
) -> dict[str, dict[str, float]]:
    """Evaluate predictions overall and across normal/extreme and route strata."""
    yt = eval_df["posted_rate"].to_numpy(dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    dist = eval_df["distance"].to_numpy(dtype=float)
    rpm = yt / dist

    normal_mask = (rpm >= 1.0) & (rpm <= 4.0)
    extreme_mask = ~normal_mask

    results: dict[str, dict[str, float]] = {
        "all": compute_regression_metrics(yt, yp),
        "normal_rate": compute_regression_metrics(yt[normal_mask], yp[normal_mask]),
        "extreme_rate": compute_regression_metrics(yt[extreme_mask], yp[extreme_mask]),
    }

    if train_routes is not None:
        routes = list(zip(eval_df["pickup"].astype(str), eval_df["delivery"].astype(str)))
        seen_mask = np.array([r in train_routes for r in routes], dtype=bool)
        results["seen_routes"] = compute_regression_metrics(yt[seen_mask], yp[seen_mask])
        results["unseen_routes"] = compute_regression_metrics(yt[~seen_mask], yp[~seen_mask])

    return results


def plot_model_comparison(comparison_df: pd.DataFrame, output_path: Path) -> None:
    """Save horizontal bar charts comparing validation MAE and RMSE across models."""
    diverged = comparison_df[comparison_df["all_mae"] > 1000]["model_label"].tolist()
    plot_df = comparison_df[comparison_df["all_mae"] <= 1000].sort_values("all_mae", ascending=True).copy()
    labels = plot_df["model_label"].tolist()
    y_pos = np.arange(len(labels))

    fig, axes = plt.subplots(1, 2, figsize=(14, max(4.8, 0.45 * len(labels) + 1.5)), dpi=160)
    axes[0].barh(y_pos, plot_df["all_mae"], color=PALETTE[0])
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(labels, fontsize=9)
    axes[0].set_xlabel("MAE ($)")
    axes[0].set_xlim(0, plot_df["all_mae"].max() * 1.18)
    axes[0].set_title("September Validation MAE (All Loads)")
    for idx, val in enumerate(plot_df["all_mae"]):
        axes[0].text(val + 3.0, idx, f"${val:.2f}", va="center", fontsize=8)

    axes[1].barh(y_pos, plot_df["all_rmse"], color=PALETTE[1])
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels([])
    axes[1].set_xlabel("RMSE ($)")
    axes[1].set_xlim(0, plot_df["all_rmse"].max() * 1.18)
    axes[1].set_title("September Validation RMSE (All Loads)")
    for idx, val in enumerate(plot_df["all_rmse"]):
        axes[1].text(val + 12.0, idx, f"${val:.2f}", va="center", fontsize=8)

    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", alpha=0.3)

    subtitle = (
        f"Note: {len(diverged)} diverged pseudohuber run(s) with MAE > $1,000 excluded from chart scale."
        if diverged
        else ""
    )
    fig.suptitle("Chronological Validation (September 2025) Model Comparison", fontsize=13, fontweight="bold")
    if subtitle:
        fig.text(0.5, 0.01, subtitle, ha="center", fontsize=8.5, color="#455A60")
    fig.tight_layout(rect=(0, 0.04 if subtitle else 0, 1, 0.97))
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_actual_vs_predicted(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    distances: np.ndarray | pd.Series,
    title: str,
    output_path: Path,
) -> None:
    """Save actual vs predicted scatter plot distinguishing normal vs extreme rates."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    rpm = yt / np.asarray(distances, dtype=float)
    normal = (rpm >= 1.0) & (rpm <= 4.0)

    fig, ax = plt.subplots(figsize=(7.5, 6.5), dpi=160)
    ax.scatter(yt[normal], yp[normal], alpha=0.25, s=10, color=PALETTE[0], label="Normal RPM [1-4 $/mi]")
    if (~normal).any():
        ax.scatter(yt[~normal], yp[~normal], alpha=0.65, s=22, color=PALETTE[3], marker="x", label="Extreme Outliers (<1 or >4 $/mi)")

    lim = max(float(np.percentile(yt, 99.5)), float(np.percentile(yp, 99.5))) * 1.05
    ax.plot([0, lim], [0, lim], "k--", linewidth=1.2, label="Ideal (y = x)")
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel("Actual posted_rate ($)")
    ax.set_ylabel("Predicted Rate ($)")
    ax.set_title(title)
    ax.legend()
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_residuals(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    distances: np.ndarray | pd.Series,
    title: str,
    output_path: Path,
) -> None:
    """Save residual distribution and residuals-vs-distance diagnostic plots."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    dist = np.asarray(distances, dtype=float)
    resid = yt - yp
    rpm = yt / dist
    normal = (rpm >= 1.0) & (rpm <= 4.0)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=160)
    axes[0].hist(np.clip(resid[normal], -500, 500), bins=60, color=PALETTE[0], alpha=0.8)
    axes[0].axvline(0, color="black", linestyle="--", linewidth=1.2)
    axes[0].set_title("Residual Distribution (Normal Rates, clipped ±$500)")
    axes[0].set_xlabel("Actual - Predicted ($)")
    axes[0].set_ylabel("Count")

    axes[1].scatter(dist[normal], resid[normal], alpha=0.22, s=8, color=PALETTE[2], label="Normal RPM")
    axes[1].axhline(0, color="black", linestyle="--", linewidth=1.2)
    axes[1].set_ylim(-600, 600)
    axes[1].set_title("Residuals vs Distance (Normal Rates)")
    axes[1].set_xlabel("Distance (miles)")
    axes[1].set_ylabel("Actual - Predicted ($)")

    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.3)

    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_feature_importance(
    feature_names: Iterable[str],
    importances: Iterable[float],
    title: str,
    output_path: Path,
    top_n: int = 20,
) -> None:
    """Save top-N feature importances as a horizontal bar chart."""
    imp_df = (
        pd.DataFrame({"feature": list(feature_names), "importance": list(importances)})
        .sort_values("importance", ascending=False)
        .head(top_n)
        .iloc[::-1]
    )

    fig, ax = plt.subplots(figsize=(9, max(4.5, 0.32 * len(imp_df) + 1.5)), dpi=160)
    ax.barh(imp_df["feature"], imp_df["importance"], color=PALETTE[0])
    ax.set_title(title)
    ax.set_xlabel("Feature Importance")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
