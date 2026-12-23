"""Fixed-origin baselines and evaluation helpers.

Primary comparison protocol:
- validation: origin 2024-12, forecast 2025-01..2025-12
- test: origin 2025-12, forecast 2026-01..2026-11

Every baseline and model is evaluated on the same origin and horizons.
"""
from __future__ import annotations

import pandas as pd

from forecasting.data import PERIOD_COL, SERIES_COLS, TARGET, attach_period
from forecasting.evaluation.metrics import metrics_by_group

BASELINE_METHODS = {
    "previous_month": (
        "Fixed-origin persistence: last observed units_sold at origin month, "
        "held constant for all horizons (not a one-step actual lag_1 evaluation)."
    ),
    "seasonal_naive": (
        "Same month last year: actual units_sold at target month minus 12; "
        "always at or before origin for horizons <= 12."
    ),
    "trailing_3m_mean": (
        "Mean units_sold over the three months ending at the origin month, "
        "held constant for all horizons."
    ),
    "series_mean": (
        "Mean units_sold over all history up to and including the origin month."
    ),
}


def _month_diff(target: pd.Period, origin: pd.Period) -> int:
    return (target.year - origin.year) * 12 + (target.month - origin.month)


def add_subperiod(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    periods = pd.PeriodIndex(out["year_month"], freq="M")
    labels = []
    for split, period in zip(out["split"], periods):
        if split == "test":
            labels.append(
                "pre_duty_change" if period <= pd.Period("2026-06", freq="M") else "post_duty_change"
            )
        elif split == "val":
            labels.append("2025_H1" if period.month <= 6 else "2025_H2")
        else:
            labels.append(str(period.year))
    out["subperiod"] = labels
    return out


def fixed_origin_baselines(
    df: pd.DataFrame,
    origin: str | pd.Period,
    horizon_months: int,
    split_label: str,
) -> pd.DataFrame:
    """Generate baseline forecasts for a single fixed forecast origin."""
    if PERIOD_COL not in df.columns:
        df = attach_period(df)
    origin_p = pd.Period(origin, freq="M")
    if horizon_months > 12:
        raise ValueError("Seasonal-naive baseline requires horizon_months <= 12")

    hist = df.loc[df[PERIOD_COL] <= origin_p].sort_values([*SERIES_COLS, PERIOD_COL])
    if hist.empty:
        raise ValueError(f"No history at or before origin {origin_p}")
    counts = hist.groupby(SERIES_COLS).size()
    if (counts < 3).any():
        raise AssertionError("Every series needs at least 3 history months at origin")

    origin_values = (
        hist.loc[hist[PERIOD_COL] == origin_p, [*SERIES_COLS, TARGET]]
        .rename(columns={TARGET: "origin_units"})
    )
    n_series = df.groupby(SERIES_COLS).ngroups
    if len(origin_values) != n_series:
        raise AssertionError(
            f"Origin values missing for some series: {len(origin_values)} of {n_series}"
        )

    trailing = (
        hist.groupby(SERIES_COLS, sort=False)
        .tail(3)
        .groupby(SERIES_COLS)["units_sold"]
        .mean()
        .rename("trailing_3m_mean")
        .reset_index()
    )
    hist_mean = (
        hist.groupby(SERIES_COLS)["units_sold"]
        .mean()
        .rename("series_mean")
        .reset_index()
    )
    series_base = origin_values.merge(
        trailing, on=SERIES_COLS, how="left", validate="m:1"
    ).merge(hist_mean, on=SERIES_COLS, how="left", validate="m:1")

    targets = df.loc[
        (df[PERIOD_COL] > origin_p)
        & (df[PERIOD_COL] <= origin_p + horizon_months)
    ].copy()
    if targets.empty:
        raise AssertionError(f"No target rows after origin {origin_p}")
    targets["horizon"] = [
        _month_diff(p, origin_p) for p in targets[PERIOD_COL]
    ]
    targets["origin_month"] = str(origin_p)
    targets["split"] = split_label

    # Seasonal naive lookup: target month minus 12, per series.
    targets["lookup_period"] = [p - 12 for p in targets[PERIOD_COL]]
    if (targets["lookup_period"] > origin_p).any():
        raise AssertionError("Seasonal naive lookup would use future information")
    lookup = df.loc[
        :, [PERIOD_COL, *SERIES_COLS, TARGET]
    ].rename(columns={PERIOD_COL: "lookup_period", TARGET: "seasonal_naive"})
    targets = targets.merge(
        lookup,
        on=["lookup_period", *SERIES_COLS],
        how="left",
        validate="m:1",
    )
    if targets["seasonal_naive"].isna().any():
        raise AssertionError("Seasonal naive lookup missing for some target rows")

    targets = targets.merge(series_base, on=SERIES_COLS, how="left", validate="m:1")
    targets = targets.sort_values(["horizon", *SERIES_COLS])

    base_cols = [
        "split",
        "origin_month",
        "year_month",
        "horizon",
        *SERIES_COLS,
        TARGET,
    ]
    frames = []
    for method, value_col in [
        ("previous_month", "origin_units"),
        ("seasonal_naive", "seasonal_naive"),
        ("trailing_3m_mean", "trailing_3m_mean"),
        ("series_mean", "series_mean"),
    ]:
        part = targets[base_cols + [value_col]].copy()
        part = part.rename(columns={value_col: "prediction"})
        if part["prediction"].isna().any():
            raise AssertionError(f"Missing predictions for baseline {method}")
        part["method"] = method
        frames.append(part)

    preds = pd.concat(frames, ignore_index=True)
    preds = add_subperiod(preds)
    return preds[
        [
            "split",
            "origin_month",
            "year_month",
            "horizon",
            *SERIES_COLS,
            TARGET,
            "method",
            "prediction",
            "subperiod",
        ]
    ]


def evaluate_prediction_frame(pred_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Compute overall, subperiod, per-series, and per-horizon metrics."""
    required = {
        "split",
        "method",
        "year_month",
        "horizon",
        *SERIES_COLS,
        TARGET,
        "prediction",
    }
    missing = required - set(pred_df.columns)
    if missing:
        raise KeyError(f"Prediction frame missing columns: {sorted(missing)}")
    if "subperiod" not in pred_df.columns:
        pred_df = add_subperiod(pred_df)
    return {
        "overall": metrics_by_group(pred_df, ["split", "method"]),
        "by_subperiod": metrics_by_group(
            pred_df, ["split", "method", "subperiod"]
        ),
        "by_series": metrics_by_group(
            pred_df, ["split", "method", *SERIES_COLS]
        ),
        "by_horizon": metrics_by_group(
            pred_df, ["split", "method", "horizon"]
        ),
    }
