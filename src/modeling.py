"""Reusable model wrapper classes for Freight Rate Prediction.

Placed in a dedicated importable module so joblib-serialized models unpickle
cleanly from any script, test suite, or inference entrypoint.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from catboost import CatBoostRegressor
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

from src.feature_engineering import get_feature_columns


SEED = 42
MIN_PREDICTED_RATE = 1.0


class MedianRPMBaseline(BaseEstimator, RegressorMixin):
    """Equipment-grouped median rate-per-mile baseline."""

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "MedianRPMBaseline":
        rpm = np.asarray(y, dtype=float) / np.maximum(X["distance"].to_numpy(dtype=float), 1.0)
        self.global_rpm_ = float(np.median(rpm))
        self.eq_rpm_ = (
            pd.DataFrame({"equipment": X["equipment"].astype(str), "rpm": rpm})
            .groupby("equipment")["rpm"]
            .median()
            .to_dict()
        )
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        rpm_pred = (
            X["equipment"].astype(str).map(self.eq_rpm_).fillna(self.global_rpm_).to_numpy(dtype=float)
        )
        return np.maximum(rpm_pred * X["distance"].to_numpy(dtype=float), MIN_PREDICTED_RATE)


@dataclass
class FreightModelWrapper:
    """Unified wrapper supporting direct posted_rate or rate_per_mile modeling."""

    model_name: str
    family: str
    feature_mode: str  # "full" or "december_compatible"
    target_mode: str   # "rate_per_mile" or "posted_rate"
    params: dict[str, Any] = field(default_factory=dict)
    estimator: Any = None
    best_iteration: int | None = None
    category_levels: dict[str, list[str]] = field(default_factory=dict)

    @property
    def include_market_index(self) -> bool:
        return self.feature_mode == "full"

    def _compute_target(self, X: pd.DataFrame, y_rate: np.ndarray) -> np.ndarray:
        if self.target_mode == "rate_per_mile":
            return y_rate / np.maximum(X["distance"].to_numpy(dtype=float), 1.0)
        return y_rate

    def _to_total_rate(self, X: pd.DataFrame, raw_pred: np.ndarray) -> np.ndarray:
        if self.target_mode == "rate_per_mile":
            pred = raw_pred * X["distance"].to_numpy(dtype=float)
        else:
            pred = raw_pred
        return np.maximum(pred, MIN_PREDICTED_RATE)

    def _prepare_ridge_frame(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        eq = out["equipment"].astype(str)
        for eq_name in ("Reefer", "Flatbed"):
            flag = (eq == eq_name).astype(float)
            out[f"inter_{eq_name}_dist"] = flag * out["distance"]
            out[f"inter_{eq_name}_log_dist"] = flag * out["log1p_distance"]
            out[f"inter_{eq_name}_inv_dist"] = flag * out["inv_distance"]
            out[f"inter_{eq_name}_weight_k"] = flag * out["weight_k"]
            if "market_index" in out.columns:
                out[f"inter_{eq_name}_mi"] = flag * out["market_index"]
        return out

    def _prepare_xgb_frame(self, X: pd.DataFrame, fit: bool = False) -> pd.DataFrame:
        out = X.copy()
        cat_cols = get_feature_columns(self.include_market_index)["categorical"]
        for col in cat_cols:
            if fit:
                self.category_levels[col] = sorted(out[col].astype(str).unique().tolist())
            out[col] = pd.Categorical(out[col].astype(str), categories=self.category_levels[col])
        return out

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train_rate: np.ndarray,
        X_val: pd.DataFrame | None = None,
        y_val_rate: np.ndarray | None = None,
    ) -> "FreightModelWrapper":
        y_tr = self._compute_target(X_train, y_train_rate)
        y_va = (
            self._compute_target(X_val, y_val_rate)
            if (X_val is not None and y_val_rate is not None)
            else None
        )

        if self.family == "baseline":
            self.estimator = MedianRPMBaseline().fit(X_train, y_train_rate)
            return self

        if self.family == "ridge":
            X_tr_r = self._prepare_ridge_frame(X_train)
            cat_cols = get_feature_columns(self.include_market_index)["categorical"]
            num_cols = [c for c in X_tr_r.columns if c not in cat_cols]
            ct = ColumnTransformer(
                transformers=[
                    ("num", StandardScaler(), num_cols),
                    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
                ]
            )
            alpha = float(self.params.get("alpha", 15.0))
            self.estimator = Pipeline([("prep", ct), ("ridge", Ridge(alpha=alpha, random_state=SEED))])
            self.estimator.fit(X_tr_r, y_tr)
            return self

        if self.family == "catboost":
            cat_cols = get_feature_columns(self.include_market_index)["categorical"]
            cb_params = {
                "iterations": 1500,
                "learning_rate": 0.05,
                "depth": 6,
                "l2_leaf_reg": 5.0,
                "random_seed": SEED,
                "thread_count": -1,
                "verbose": 0,
                **self.params,
            }
            model = CatBoostRegressor(**cb_params)
            if X_val is not None and y_va is not None:
                model.fit(
                    X_train,
                    y_tr,
                    cat_features=cat_cols,
                    eval_set=(X_val, y_va),
                    early_stopping_rounds=100,
                    verbose=False,
                )
                best_iter = model.get_best_iteration()
                self.best_iteration = (int(best_iter) + 1) if best_iter is not None else cb_params["iterations"]
            else:
                model.fit(X_train, y_tr, cat_features=cat_cols, verbose=False)
            self.estimator = model
            return self

        if self.family == "xgboost":
            X_tr_x = self._prepare_xgb_frame(X_train, fit=True)
            xgb_params = {
                "n_estimators": 1500,
                "learning_rate": 0.05,
                "max_depth": 6,
                "subsample": 0.85,
                "colsample_bytree": 0.85,
                "reg_lambda": 5.0,
                "tree_method": "hist",
                "enable_categorical": True,
                "random_state": SEED,
                "n_jobs": -1,
                **self.params,
            }
            if X_val is not None and y_va is not None:
                X_va_x = self._prepare_xgb_frame(X_val, fit=False)
                model = XGBRegressor(**xgb_params, early_stopping_rounds=100)
                model.fit(X_tr_x, y_tr, eval_set=[(X_va_x, y_va)], verbose=False)
                self.best_iteration = int(getattr(model, "best_iteration", xgb_params["n_estimators"] - 1)) + 1
            else:
                model = XGBRegressor(**xgb_params)
                model.fit(X_tr_x, y_tr, verbose=False)
            self.estimator = model
            return self

        raise ValueError(f"Unsupported model family: {self.family}")

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.family == "baseline":
            return self.estimator.predict(X)
        if self.family == "ridge":
            raw = self.estimator.predict(self._prepare_ridge_frame(X))
            return self._to_total_rate(X, raw)
        if self.family == "catboost":
            raw = self.estimator.predict(X)
            return self._to_total_rate(X, raw)
        if self.family == "xgboost":
            raw = self.estimator.predict(self._prepare_xgb_frame(X, fit=False))
            return self._to_total_rate(X, raw)
        raise ValueError(f"Unsupported model family: {self.family}")

    def get_feature_importance(self, feature_names: list[str]) -> np.ndarray | None:
        if self.family == "catboost":
            return np.asarray(self.estimator.get_feature_importance(), dtype=float)
        if self.family == "xgboost":
            return np.asarray(self.estimator.feature_importances_, dtype=float)
        return None
