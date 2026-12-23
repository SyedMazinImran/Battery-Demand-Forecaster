"""Accuracy metrics for forecast evaluation."""
from __future__ import annotations

import numpy as np
import pandas as pd

Y_COL = "units_sold"
PRED_COL = "prediction"


def _check_inputs(df: pd.DataFrame) -> None:
    if df.empty:
        raise ValueError("Cannot compute metrics on an empty frame")
    if Y_COL not in df.columns or PRED_COL not in df.columns:
        raise KeyError(f"Expected columns {Y_COL!r} and {PRED_COL!r}")
    if df[Y_COL].isna().any():
        raise AssertionError("Actual target contains missing values")
    if df[PRED_COL].isna().any():
        raise AssertionError("Predictions contain missing values")


def compute_metrics(
    df: pd.DataFrame,
    *,
    y_col: str = Y_COL,
    pred_col: str = PRED_COL,
) -> dict[str, float | int]:
    """Return pooled metrics for a prediction frame."""
    _check_inputs(df)
    y = df[y_col].astype(float).to_numpy()
    p = df[pred_col].astype(float).to_numpy()
    err = p - y
    abs_err = np.abs(err)
    denom = np.abs(y).sum()
    result: dict[str, float | int] = {
        "n": int(len(df)),
        "wape_pct": float(100.0 * abs_err.sum() / denom) if denom else np.nan,
        "mae": float(abs_err.mean()),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "bias_pct": float(100.0 * err.sum() / denom) if denom else np.nan,
    }
    if "year_month" in df.columns:
        monthly = df.groupby("year_month")[[y_col, pred_col]].sum()
        denom_m = monthly[y_col].astype(float).abs().sum()
        num_m = (monthly[pred_col].astype(float) - monthly[y_col].astype(float)).abs().sum()
        result["monthly_aggregate_wape_pct"] = (
            float(100.0 * num_m / denom_m) if denom_m else np.nan
        )
    else:
        result["monthly_aggregate_wape_pct"] = np.nan
    return result


def metrics_by_group(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    """Compute metrics for each group combination."""
    _check_inputs(df)
    rows = []
    for keys, group in df.groupby(group_cols, dropna=False, sort=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        metrics = compute_metrics(group)
        rows.append({**dict(zip(group_cols, keys)), **metrics})
    return pd.DataFrame(rows)


def format_metrics_table(df: pd.DataFrame, digits: int = 2) -> str:
    view = df.copy()
    for col in ["wape_pct", "mae", "rmse", "bias_pct", "monthly_aggregate_wape_pct"]:
        if col in view.columns:
            view[col] = view[col].round(digits)
    return view.to_string(index=False)
