"""Post-evaluation production refit/forecast helpers.

These helpers never modify evaluation artifacts. They build a full-history
direct-horizon training table and an as-of-origin future feature table for the
production forecast origin (2026-11), reusing the exact operational feature
definitions from the validation/test pipeline.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from forecasting.data import DERIVED_DIR, PERIOD_END, SERIES_COLS
from forecasting.features import (
    SCENARIO_COLUMNS,
    _asof_pama_scenarios,
    _asof_region_month_scenarios,
    _build_direct_rows,
    _dump_scenario_rows,
    _duty_scenarios,
    _fca_scenario,
    _origin_snapshots,
    _scenario_wide,
    _validate_direct_table,
)

PRODUCTION_ORIGIN = pd.Period("2026-11", freq="M")
PRODUCTION_TARGET_START = "2026-12"
PRODUCTION_TARGET_END = "2027-11"
PRODUCTION_SCENARIO_ID = "production_2026_12_2027_11"
PRODUCTION_DIR = DERIVED_DIR / "forecasts" / "production_2026_12_2027_11"

PRODUCTION_FUTURE_COLUMNS = [
    "origin_month",
    "year_month",
    "horizon",
    "region",
    "channel",
    "segment",
    "month_sin",
    "month_cos",
    "units_origin",
    "units_trailing_3m_mean",
    "units_trailing_6m_mean",
    "units_lag_12",
    "avg_temp_c",
    "hot_days_gt_35c",
    "cold_days_lt_10c",
    "scheduled_hours_per_day",
    "pama_prod_lag_2",
    "pama_prod_rolling_3m_lag_2",
    "is_rabi_harvest",
    "is_kharif_harvest",
]


def production_target_periods() -> list[pd.Period]:
    return list(
        pd.period_range(
            PRODUCTION_TARGET_START,
            PRODUCTION_TARGET_END,
            freq="M",
        )
    )


def build_production_scenario_table(derived: pd.DataFrame) -> pd.DataFrame:
    origin = PRODUCTION_ORIGIN
    targets = production_target_periods()
    assumptions = {
        "avg_temp_c": "As-of-origin climatology by region and calendar month (data <= origin); scenario input, not realized weather.",
        "hot_days_gt_35c": "As-of-origin climatology by region and calendar month (data <= origin); scenario input, not realized weather.",
        "cold_days_lt_10c": "As-of-origin climatology by region and calendar month (data <= origin); scenario input, not realized weather.",
        "scheduled_hours_per_day": "As-of-origin scheduled-outage climatology by region and calendar month (data <= origin); Export remains structurally missing.",
        "pama_prod_lag_2": "Operational persistence of latest lag-2 PAMA production known at origin (source through origin-2); UPS / Solar and Export remain missing.",
        "pama_prod_rolling_3m_lag_2": "Operational persistence of latest lag-2 3-month PAMA production average known at origin.",
        "fca_rs_per_kwh": "Persistence of latest billed-month FCA at/before origin; excluded from primary models and billed-month keyed.",
        "customs_duty_pct": "Customs duty frozen at origin-month rate; scenario only, excluded from primary model features.",
    }
    region = _asof_region_month_scenarios(derived, origin, targets)
    pama = _asof_pama_scenarios(derived, origin, targets)
    duty = _duty_scenarios(derived, origin, targets, "frozen")
    fca = _fca_scenario(derived, origin, targets)
    combined = pd.concat([region, pama, duty, fca], ignore_index=True)
    combined = _dump_scenario_rows(combined, assumptions)
    combined.insert(0, "scenario_id", PRODUCTION_SCENARIO_ID)
    out = combined[SCENARIO_COLUMNS]
    if out.duplicated(["scenario_id", "year_month", "feature", "region", "segment"]).any():
        raise AssertionError("Duplicate keys in production scenario table")
    if out["scenario_id"].nunique() != 1:
        raise AssertionError("Production scenario table must contain one scenario")
    return out


def build_production_refit_table(derived: pd.DataFrame) -> pd.DataFrame:
    """Direct-horizon examples with origins 2022-12..2026-10, targets <= 2026-11."""
    snapshots = _origin_snapshots(derived)
    months = list(pd.period_range("2022-01", "2026-11", freq="M"))
    frames = []
    for origin in months:
        if origin < pd.Period("2022-12", freq="M") or origin >= PERIOD_END:
            continue
        max_horizon = min(12, (PERIOD_END - origin).n)
        targets = [origin + h for h in range(1, max_horizon + 1)]
        frames.append(
            _build_direct_rows(
                derived,
                snapshots,
                origin,
                targets,
                "production_refit",
            )
        )
    refit = pd.concat(frames, ignore_index=True)
    _validate_direct_table(refit, "direct_horizon_production_refit")
    target_max = pd.PeriodIndex(refit["year_month"], freq="M").max()
    if target_max > PERIOD_END:
        raise AssertionError(f"Production refit table leaked later targets: {target_max}")
    if pd.PeriodIndex(refit["origin_month"], freq="M").max() >= PERIOD_END:
        raise AssertionError("Production refit origins must stay before 2026-11")
    return refit


def _calendar_lookup(derived: pd.DataFrame) -> pd.DataFrame:
    cols = [
        "month_sin",
        "month_cos",
        "is_rabi_harvest",
        "is_kharif_harvest",
    ]
    cal = derived[["year_month", *cols]].drop_duplicates("year_month").copy()
    cal["month"] = pd.PeriodIndex(cal["year_month"], freq="M").month
    if (cal.groupby("month")[cols].nunique() > 1).any().any():
        raise AssertionError("Calendar features are not constant within month number")
    return cal.drop_duplicates("month").set_index("month")[cols]


def build_production_future_features(derived: pd.DataFrame) -> pd.DataFrame:
    origin = PRODUCTION_ORIGIN
    targets = production_target_periods()
    origin_str = str(origin)
    target_strs = [str(p) for p in targets]

    series = (
        derived[SERIES_COLS]
        .drop_duplicates()
        .sort_values(SERIES_COLS)
        .reset_index(drop=True)
    )
    if len(series) != 32:
        raise AssertionError(f"Expected 32 production series, got {len(series)}")

    snapshots = _origin_snapshots(derived)
    origin_snap = snapshots.loc[
        snapshots["year_month"] == origin_str,
        [*SERIES_COLS, "units_origin", "units_trailing_3m_mean", "units_trailing_6m_mean"],
    ]
    if len(origin_snap) != len(series):
        raise AssertionError("Origin snapshot does not cover all production series")
    if origin_snap.isna().any().any():
        raise AssertionError("Origin snapshot has missing trailing values")

    cal = _calendar_lookup(derived)
    frames = []
    for horizon, target in enumerate(targets, start=1):
        frame = series.copy()
        frame["origin_month"] = origin_str
        frame["year_month"] = str(target)
        frame["horizon"] = horizon
        for col in cal.columns:
            frame[col] = float(cal.loc[target.month, col])
        frames.append(frame)
    future = pd.concat(frames, ignore_index=True)

    future = future.merge(
        origin_snap,
        on=SERIES_COLS,
        how="left",
        validate="m:1",
    )

    lag = derived[[*SERIES_COLS, "year_month", "units_sold"]].copy()
    lag["year_month"] = (
        pd.PeriodIndex(lag["year_month"], freq="M") + 12
    ).astype(str)
    lag = lag.rename(columns={"units_sold": "units_lag_12"})
    future = future.merge(
        lag,
        on=["year_month", *SERIES_COLS],
        how="left",
        validate="one_to_one",
    )
    if future["units_lag_12"].isna().any():
        missing = future.loc[future["units_lag_12"].isna(), ["year_month", *SERIES_COLS]]
        raise AssertionError(
            "Missing 12-month lag actuals for production targets: "
            f"{missing.head(5).to_dict(orient='records')}"
        )

    region_scen = _asof_region_month_scenarios(derived, origin, targets)
    for feature in [
        "avg_temp_c",
        "hot_days_gt_35c",
        "cold_days_lt_10c",
        "scheduled_hours_per_day",
    ]:
        future = future.merge(
            _scenario_wide(region_scen, feature, "region"),
            on=["year_month", "region"],
            how="left",
            validate="m:1",
        )

    pama_scen = _asof_pama_scenarios(derived, origin, targets)
    for feature in ["pama_prod_lag_2", "pama_prod_rolling_3m_lag_2"]:
        future = future.merge(
            _scenario_wide(pama_scen, feature, "segment"),
            on=["year_month", "segment"],
            how="left",
            validate="m:1",
        )

    export = future["channel"] == "Export"
    no_pama = export | (future["segment"] == "UPS / Solar")
    future.loc[export, "scheduled_hours_per_day"] = np.nan
    for col in ["pama_prod_lag_2", "pama_prod_rolling_3m_lag_2"]:
        future.loc[no_pama, col] = np.nan

    future = future[PRODUCTION_FUTURE_COLUMNS].sort_values(
        ["horizon", "year_month", *SERIES_COLS]
    )
    future = future.reset_index(drop=True)
    validate_production_future_features(future, derived)
    return future


def validate_production_future_features(
    future: pd.DataFrame,
    derived: pd.DataFrame,
) -> None:
    origin = PRODUCTION_ORIGIN
    targets = production_target_periods()
    target_strs = [str(p) for p in targets]
    keys = ["origin_month", "year_month", *SERIES_COLS]

    expected_rows = 32 * len(targets)
    if len(future) != expected_rows:
        raise AssertionError(
            f"Production future feature table has {len(future)} rows; expected {expected_rows}"
        )
    if future.duplicated(keys).any():
        raise AssertionError("Duplicate keys in production future feature table")
    if set(future["year_month"]) != set(target_strs):
        raise AssertionError("Production future target months mismatch")
    if not (future["origin_month"] == str(origin)).all():
        raise AssertionError("Production future origin month mismatch")
    if not future["horizon"].between(1, 12).all():
        raise AssertionError("Invalid horizon in production future features")
    if future["horizon"].nunique() != len(targets):
        raise AssertionError("Production future horizon coverage mismatch")

    origin_p = pd.PeriodIndex(future["origin_month"], freq="M")
    target_p = pd.PeriodIndex(future["year_month"], freq="M")
    calc_h = (target_p.year - origin_p.year) * 12 + (target_p.month - origin_p.month)
    if not np.array_equal(calc_h, future["horizon"].to_numpy()):
        raise AssertionError("Production future horizon does not match origin/target month")

    required = [
        "month_sin",
        "month_cos",
        "units_origin",
        "units_trailing_3m_mean",
        "units_trailing_6m_mean",
        "units_lag_12",
        "avg_temp_c",
        "hot_days_gt_35c",
        "cold_days_lt_10c",
        "is_rabi_harvest",
        "is_kharif_harvest",
    ]
    if future[required].isna().any().any():
        bad = future[required].isna().sum()
        raise AssertionError(
            f"Production future features have missing values: {bad[bad > 0].to_dict()}"
        )

    export = future["channel"] == "Export"
    if future.loc[export, "scheduled_hours_per_day"].notna().any():
        raise AssertionError("Scheduled outages leaked to Export in production features")
    no_pama = export | (future["segment"] == "UPS / Solar")
    for col in ["pama_prod_lag_2", "pama_prod_rolling_3m_lag_2"]:
        if future.loc[no_pama, col].notna().any():
            raise AssertionError(f"{col} leaked to Export/UPS-Solar in production features")
    for col in ["pama_prod_lag_2", "pama_prod_rolling_3m_lag_2"]:
        if future.loc[~no_pama, col].isna().any():
            raise AssertionError(f"{col} unexpectedly missing for covered production rows")

    # Verify target calendar features against the historical month lookup.
    cal = _calendar_lookup(derived)
    for row in future[["year_month", "month_sin", "month_cos", "is_rabi_harvest", "is_kharif_harvest"]].drop_duplicates().itertuples(index=False):
        month = pd.Period(row.year_month, freq="M").month
        expected = cal.loc[month]
        if not np.allclose(
            [row.month_sin, row.month_cos, row.is_rabi_harvest, row.is_kharif_harvest],
            [expected["month_sin"], expected["month_cos"], expected["is_rabi_harvest"], expected["is_kharif_harvest"]],
        ):
            raise AssertionError(f"Calendar feature mismatch for {row.year_month}")

    forbidden = {"units_sold", "sales_value_pkr", "customs_duty_pct", "fca_rs_per_kwh"}
    leaked = set(future.columns) & forbidden
    if leaked:
        raise AssertionError(f"Forbidden columns in production features: {leaked}")
