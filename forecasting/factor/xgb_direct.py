from __future__ import annotations

import json

import numpy as np
import pandas as pd
import xgboost as xgb

from forecasting.data import DERIVED_DIR, SERIES_COLS
from forecasting.evaluation.backtest import add_subperiod

CAT_COLS = ["region", "channel", "segment"]

DEFAULT_PARAMS = {
    "n_estimators": 300,
    "max_depth": 4,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 1.0,
    "tree_method": "hist",
    "enable_categorical": True,
    "random_state": 42,
    "objective": "reg:squarederror",
    "n_jobs": -1,
}


def load_allowlist() -> dict:
    with open(DERIVED_DIR / "feature_allowlist.json", encoding="utf-8") as handle:
        return json.load(handle)


def load_direct(stage: str) -> pd.DataFrame:
    return pd.read_csv(DERIVED_DIR / f"direct_horizon_{stage}.csv")


def transform_target(values, mode: str) -> np.ndarray:
    y = np.asarray(values, dtype=float)
    if mode == "raw":
        return y
    if mode == "log1p":
        return np.log1p(y)
    raise ValueError(f"Unknown target transform: {mode}")


def inverse_transform(values, mode: str) -> np.ndarray:
    p = np.asarray(values, dtype=float)
    if mode == "raw":
        out = p
    elif mode == "log1p":
        out = np.expm1(p)
    else:
        raise ValueError(f"Unknown target transform: {mode}")
    return np.clip(out, 0.0, None)


def prepare_design(
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    features: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    X_train = train_df[features].copy()
    X_eval = eval_df[features].copy()
    for col in CAT_COLS:
        if col in features:
            X_train[col] = X_train[col].astype("category")
            categories = X_train[col].cat.categories
            X_eval[col] = pd.Categorical(X_eval[col], categories=categories)
    return X_train, X_eval


def fit_xgb(
    train_df: pd.DataFrame,
    features: list[str],
    target_transform: str,
    params: dict | None = None,
):
    X_train, _ = prepare_design(train_df, train_df, features)
    y = transform_target(train_df["units_sold"], target_transform)

    model_params = dict(DEFAULT_PARAMS)
    model_params.update(params or {})

    model = xgb.XGBRegressor(**model_params)
    model.fit(X_train, y)
    return model


def predict_xgb(
    model,
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    features: list[str],
    target_transform: str,
) -> np.ndarray:
    _, X_eval = prepare_design(train_df, eval_df, features)
    preds = model.predict(X_eval)
    return inverse_transform(preds, target_transform)


def make_prediction_frame(
    eval_df: pd.DataFrame,
    prediction: np.ndarray,
    method: str,
) -> pd.DataFrame:
    out = eval_df[
        ["split", "origin_month", "year_month", "horizon", *SERIES_COLS, "units_sold"]
    ].copy()
    out["prediction"] = np.asarray(prediction, dtype=float)
    out["method"] = method
    out = add_subperiod(out)
    return out[
        [
            "split",
            "origin_month",
            "year_month",
            "horizon",
            *SERIES_COLS,
            "units_sold",
            "method",
            "prediction",
            "subperiod",
        ]
    ]