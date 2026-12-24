from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

from forecasting.data import SERIES_COLS


def monthly_index(year_months: pd.Series) -> pd.DatetimeIndex:
    periods = pd.PeriodIndex(year_months.astype(str), freq="M")
    return pd.DatetimeIndex(periods.to_timestamp(how="end"), freq="ME")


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


def series_exog(df: pd.DataFrame, exog_cols: list[str]):
    if not exog_cols:
        return None
    ex = df[exog_cols].astype(float).reset_index(drop=True)
    if ex.isna().any().any():
        raise AssertionError(f"Missing training exog values for columns: {exog_cols}")
    return ex


def future_exog(
    scenarios: pd.DataFrame,
    scenario_id: str,
    region: str,
    exog_cols: list[str],
    target_months: list[pd.Period],
):
    if not exog_cols:
        return None
    target_strs = [str(p) for p in target_months]
    sub = scenarios[
        (scenarios["scenario_id"] == scenario_id)
        & (scenarios["segment"] == "ALL")
        & (scenarios["region"] == region)
        & (scenarios["feature"].isin(exog_cols))
    ]
    pivot = sub.pivot(index="year_month", columns="feature", values="value")
    missing = [c for c in exog_cols if c not in pivot.columns]
    if missing:
        raise AssertionError(f"Missing scenario features {missing} for {scenario_id}/{region}")
    out = pivot.reindex(target_strs)[exog_cols].astype(float)
    if out.isna().any().any():
        raise AssertionError(
            f"Scenario exog has NaNs for scenario={scenario_id}, region={region}"
        )
    return out.reset_index(drop=True)


def fit_sarimax(
    train_df: pd.DataFrame,
    exog_cols: list[str],
    order: tuple[int, int, int],
    seasonal_order: tuple[int, int, int, int],
    target_transform: str,
    maxiter: int = 100,
    enforce_stationarity: bool = False,
    enforce_invertibility: bool = False,
):
    df = train_df.sort_values("year_month").reset_index(drop=True)
    idx = monthly_index(df["year_month"])
    y = pd.Series(
        transform_target(df["units_sold"], target_transform),
        index=idx,
    )
    exog = series_exog(df, exog_cols)
    if exog is not None:
        exog.index = idx

    model = SARIMAX(
        y,
        exog=exog,
        order=order,
        seasonal_order=seasonal_order,
        trend="c",
        enforce_stationarity=enforce_stationarity,
        enforce_invertibility=enforce_invertibility,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = model.fit(disp=False, maxiter=maxiter)

    converged = bool(result.mle_retvals.get("converged", False))
    warning_messages = [str(w.message) for w in caught]
    return result, converged, warning_messages


def select_and_fit(
    train_df: pd.DataFrame,
    exog_cols: list[str],
    target_transform: str,
    order_grid: list[tuple[tuple[int, int, int], tuple[int, int, int, int]]],
):
    """Select lowest-AICc converged candidate on training data only."""
    candidates = []
    errors = []

    for order, seasonal_order in order_grid:
        try:
            result, converged, ws = fit_sarimax(
                train_df,
                exog_cols=exog_cols,
                order=order,
                seasonal_order=seasonal_order,
                target_transform=target_transform,
            )
            if not converged:
                errors.append(
                    {
                        "order": list(order),
                        "seasonal_order": list(seasonal_order),
                        "error": "did_not_converge",
                        "warnings_count": len(ws),
                    }
                )
                continue

            aicc = float(result.aicc)
            if not np.isfinite(aicc):
                errors.append(
                    {
                        "order": list(order),
                        "seasonal_order": list(seasonal_order),
                        "error": "non_finite_aicc",
                    }
                )
                continue

            meta = {
                "order": list(order),
                "seasonal_order": list(seasonal_order),
                "aicc": aicc,
                "converged": True,
                "warnings_count": len(ws),
            }
            candidates.append((aicc, meta, result))
        except Exception as exc:
            errors.append(
                {
                    "order": list(order),
                    "seasonal_order": list(seasonal_order),
                    "error": str(exc),
                }
            )

    if not candidates:
        return None, None, errors

    _, meta, result = min(candidates, key=lambda item: item[0])
    return meta, result, errors


def forecast_result(
    result,
    target_months: list[pd.Period],
    scenario_exog,
    target_transform: str,
) -> np.ndarray:
    kwargs = {"steps": len(target_months)}
    if scenario_exog is not None:
        kwargs["exog"] = scenario_exog
    mean = np.asarray(result.get_forecast(**kwargs).predicted_mean, dtype=float)
    preds = inverse_transform(mean, target_transform)
    if not np.isfinite(preds).all():
        raise ValueError("SARIMAX forecast produced non-finite values")
    return preds


def seasonal_naive_values(target_df: pd.DataFrame, history_df: pd.DataFrame) -> np.ndarray:
    """Value at target month minus 12 for every target row."""
    lookup = history_df.set_index([*SERIES_COLS, "year_month"])["units_sold"].to_dict()
    preds = []
    for row in target_df[["year_month", *SERIES_COLS]].itertuples(index=False):
        target_p = pd.Period(row.year_month, freq="M")
        lag_month = str(target_p - 12)
        key = (row.region, row.channel, row.segment, lag_month)
        if key not in lookup:
            raise AssertionError(f"Seasonal-naive lookup missing: {key}")
        preds.append(float(lookup[key]))
    return np.asarray(preds, dtype=float)