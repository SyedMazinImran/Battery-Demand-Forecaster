"""Data contract, loading, validation, and split definitions for forecasting.

The raw modeling dataset is treated as immutable. All validation rules in this
module are deliberately strict so an unexpected change to the source CSV fails
loudly before any model or derived artifact is produced.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = (
    ROOT
    / "battery_data_collectors"
    / "data"
    / "synthetic"
    / "modeling_dataset_2022_2026.csv"
)
PAMA_SOURCE_CSV = (
    ROOT
    / "battery_data_collectors"
    / "data"
    / "external"
    / "pama_monthly_production_sales.csv"
)
DERIVED_DIR = ROOT / "data" / "derived"

TARGET = "units_sold"
KEY_COLS = ["year_month", "region", "channel", "segment"]
SERIES_COLS = ["region", "channel", "segment"]
ID_COLS = SERIES_COLS
PERIOD_COL = "period"

PERIOD_START = pd.Period("2022-01", freq="M")
PERIOD_END = pd.Period("2026-11", freq="M")
TRAIN_END = pd.Period("2024-12", freq="M")
VAL_END = pd.Period("2025-12", freq="M")

EXPECTED_COLUMNS = [
    "year_month",
    "region",
    "channel",
    "segment",
    "units_sold",
    "sales_value_pkr",
    "avg_temp_c",
    "max_temp_c",
    "min_temp_c",
    "rain_mm",
    "hot_days_gt_35c",
    "cold_days_lt_10c",
    "is_summer",
    "is_winter",
    "season",
    "month_sin",
    "month_cos",
    "scheduled_hours_per_day",
    "actual_outage_hours_per_day",
    "customs_duty_pct",
    "fca_rs_per_kwh",
    "pama_prod_lag_1",
    "pama_sales_lag_1",
    "pama_prod_rolling_3m_lag_1",
    "pama_sales_lag_12",
    "pama_tractors_lag_1",
    "is_rabi_harvest",
    "is_kharif_harvest",
    "units_lag_1",
    "units_lag_12",
]

EXPECTED_ROWS = 1888
EXPECTED_SERIES = 32
EXPECTED_MONTHS = 59
EXPECTED_ROWS_PER_MONTH = 32

EXPECTED_REGIONS = {"Central", "North", "South", "West"}
EXPECTED_CHANNELS = {"Dealer", "Export", "Institutional", "OEM"}
EXPECTED_SEGMENTS = {"Automotive", "Motorcycle", "Truck / Tractor", "UPS / Solar"}

EXPECTED_MISSING_COUNTS = {
    "scheduled_hours_per_day": 236,
    "actual_outage_hours_per_day": 236,
    "fca_rs_per_kwh": 936,
    "pama_prod_lag_1": 708,
    "pama_sales_lag_1": 708,
    "pama_prod_rolling_3m_lag_1": 708,
    "pama_sales_lag_12": 828,
    "pama_tractors_lag_1": 1652,
    "units_lag_1": 32,
    "units_lag_12": 384,
}

PAMA_COLS = [
    "pama_prod_lag_1",
    "pama_sales_lag_1",
    "pama_prod_rolling_3m_lag_1",
    "pama_sales_lag_12",
    "pama_tractors_lag_1",
]

# Tender / contract rows are excluded in the rebuilt CSV (Regular orders only).
TARGET_DEFINITION = (
    "Recorded monthly demand (units_sold), Regular orders only; 9 Tender / "
    "contract rows (~35,076 units, ~0.4%) are excluded and no stockout/returns "
    "adjustment is applied."
)

# Fixed-origin backtest windows used by every model.
ORIGINS = {
    "validation": {
        "origin": "2024-12",
        "target_start": "2025-01",
        "target_end": "2025-12",
        "horizon_months": 12,
    },
    "test": {
        "origin": "2025-12",
        "target_start": "2026-01",
        "target_end": "2026-11",
        "horizon_months": 11,
    },
}

# Columns that may never be used as model features in any mode.
ALWAYS_FORBIDDEN = {
    "units_sold": "target variable",
    "sales_value_pkr": "contemporaneous target leakage",
    "year_month": "raw time label; use only for splitting and calendar derivation",
    "customs_duty_pct": "unseen 25% level appears only in test period; scenario/ablation only",
    "fca_rs_per_kwh": "incomplete, global, billed-month keyed; excluded from primary models",
    "max_temp_c": "redundant with avg_temp_c (~0.98 correlation)",
    "min_temp_c": "redundant with avg_temp_c (~0.98 correlation)",
    "season": "redundant with month_sin/month_cos",
    "is_summer": "redundant with month_sin/month_cos",
    "is_winter": "redundant with month_sin/month_cos",
    "pama_sales_lag_1": "redundant with pama_prod_lag_1 (~0.999 correlation)",
    "pama_tractors_lag_1": "redundant with Truck/Tractor pama_prod_lag_1 (~0.98 correlation)",
    "lithium_ion_duty_pct": "removed from rebuilt dataset; was constant",
}


def compute_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_raw_csv(path: Path = RAW_CSV) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["year_month"] = df["year_month"].astype(str)
    return df


def attach_period(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out[PERIOD_COL] = pd.PeriodIndex(out["year_month"], freq="M")
    return out


def split_for_period(period: pd.Period) -> str:
    if period <= TRAIN_END:
        return "train"
    if period <= VAL_END:
        return "val"
    if period <= PERIOD_END:
        return "test"
    raise ValueError(f"Period {period} is outside dataset range")


def _pama_from_source() -> pd.DataFrame:
    """Rebuild the exact lagged PAMA features from the real source table."""
    pama = pd.read_csv(PAMA_SOURCE_CSV)
    cat_to_seg = {
        "passenger_cars": "Automotive",
        "jeeps_pickups": "Automotive",
        "two_three_wheelers": "Motorcycle",
        "trucks": "Truck / Tractor",
        "buses": "Truck / Tractor",
        "farm_tractors": "Truck / Tractor",
    }
    pama["segment"] = pama["category"].map(cat_to_seg)
    seg = (
        pama.dropna(subset=["segment"])
        .groupby(["year_month", "segment"], as_index=False)[
            ["production_units", "sales_units"]
        ]
        .sum()
        .sort_values(["segment", "year_month"])
    )
    grp = seg.groupby("segment")
    seg["pama_prod_lag_1"] = grp["production_units"].shift(1)
    seg["pama_sales_lag_1"] = grp["sales_units"].shift(1)
    seg["pama_prod_rolling_3m_lag_1"] = grp["production_units"].transform(
        lambda s: s.shift(1).rolling(3, min_periods=1).mean().round(1)
    )
    seg["pama_sales_lag_12"] = grp["sales_units"].shift(12)

    tractors = (
        pama[pama["category"] == "farm_tractors"][["year_month", "production_units"]]
        .sort_values("year_month")
        .copy()
    )
    tractors["pama_tractors_lag_1"] = tractors["production_units"].shift(1)
    tractors["segment"] = "Truck / Tractor"
    seg = seg.merge(
        tractors[["year_month", "segment", "pama_tractors_lag_1"]],
        on=["year_month", "segment"],
        how="left",
    )
    return seg[["year_month", "segment", *PAMA_COLS]]


def _validate_lags(df: pd.DataFrame) -> None:
    ordered = df.sort_values([*SERIES_COLS, PERIOD_COL])
    grp = ordered.groupby(SERIES_COLS, sort=False)
    exp_lag_1 = grp["units_sold"].shift(1)
    exp_lag_12 = grp["units_sold"].shift(12)
    if not np.allclose(
        ordered["units_lag_1"].to_numpy(dtype=float),
        exp_lag_1.to_numpy(dtype=float),
        equal_nan=True,
    ):
        raise AssertionError("units_lag_1 does not match per-series shift(1)")
    if not np.allclose(
        ordered["units_lag_12"].to_numpy(dtype=float),
        exp_lag_12.to_numpy(dtype=float),
        equal_nan=True,
    ):
        raise AssertionError("units_lag_12 does not match per-series shift(12)")


def _validate_pama(df: pd.DataFrame, verify_source: bool) -> None:
    covered = (df["channel"] != "Export") & (df["segment"] != "UPS / Solar")
    for col in PAMA_COLS:
        if df.loc[~covered, col].notna().any():
            raise AssertionError(f"{col} must be NaN for Export and UPS / Solar")
    if not verify_source:
        return
    if not PAMA_SOURCE_CSV.exists():
        raise AssertionError(f"Missing PAMA source for verification: {PAMA_SOURCE_CSV}")
    source = _pama_from_source()
    merged = df[["year_month", "channel", "segment"]].merge(
        source, on=["year_month", "segment"], how="left", validate="m:1"
    )
    mask = (merged["channel"] == "Export") | (merged["segment"] == "UPS / Solar")
    for col in PAMA_COLS:
        expected = merged[col].astype(float).to_numpy(copy=True)
        expected[mask.to_numpy()] = np.nan
        actual = df[col].astype(float).to_numpy(copy=True)
        if not np.allclose(actual, expected, equal_nan=True):
            raise AssertionError(f"{col} does not match source PAMA lag definition")


def _validate_structural_missingness(df: pd.DataFrame) -> None:
    export = df["channel"] == "Export"
    for col in [
        "scheduled_hours_per_day",
        "actual_outage_hours_per_day",
        "fca_rs_per_kwh",
        *PAMA_COLS,
    ]:
        if df.loc[export, col].notna().any():
            raise AssertionError(f"{col} must be NaN for Export rows")
    if df.loc[export, "customs_duty_pct"].isna().any():
        raise AssertionError("customs_duty_pct should be populated for every segment")


def validate_dataset(
    df: pd.DataFrame,
    *,
    verify_pama_source: bool = True,
    strict_missing_counts: bool = True,
) -> dict[str, Any]:
    """Validate the modeling dataset contract and return a JSON-ready report."""
    if list(df.columns) != EXPECTED_COLUMNS:
        missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
        extra = [c for c in df.columns if c not in EXPECTED_COLUMNS]
        raise AssertionError(
            f"Unexpected schema. missing={missing}, extra={extra}, order_ok={False}"
        )
    if len(df) != EXPECTED_ROWS:
        raise AssertionError(f"Expected {EXPECTED_ROWS} rows, found {len(df)}")

    work = attach_period(df.copy())
    work = work.sort_values([*KEY_COLS])
    if work.duplicated(KEY_COLS).any():
        raise AssertionError("Duplicate (year_month, region, channel, segment) keys")

    months = pd.PeriodIndex(sorted(work[PERIOD_COL].unique()), freq="M")
    if months.min() != PERIOD_START or months.max() != PERIOD_END:
        raise AssertionError(f"Unexpected period range: {months.min()}..{months.max()}")
    if len(months) != EXPECTED_MONTHS:
        raise AssertionError(f"Expected {EXPECTED_MONTHS} continuous months, got {len(months)}")
    if set(work["year_month"].unique()) != {str(p) for p in months}:
        raise AssertionError("year_month strings do not align with parsed periods")

    rows_per_month = work.groupby("year_month").size()
    if not (rows_per_month == EXPECTED_ROWS_PER_MONTH).all():
        raise AssertionError("Each month must have exactly 32 rows")

    series_counts = work.groupby(SERIES_COLS).size()
    if len(series_counts) != EXPECTED_SERIES:
        raise AssertionError(f"Expected {EXPECTED_SERIES} series, got {len(series_counts)}")
    if not (series_counts == EXPECTED_MONTHS).all():
        raise AssertionError("Each series must have exactly 59 continuous rows")

    if set(work["region"]) != EXPECTED_REGIONS:
        raise AssertionError("Unexpected region categories")
    if set(work["channel"]) != EXPECTED_CHANNELS:
        raise AssertionError("Unexpected channel categories")
    if set(work["segment"]) != EXPECTED_SEGMENTS:
        raise AssertionError("Unexpected segment categories")

    if work["units_sold"].isna().any():
        raise AssertionError("Target units_sold has missing values")
    if (work["units_sold"] <= 0).any():
        raise AssertionError("Target units_sold must be positive")

    missing_counts = work.drop(columns=[PERIOD_COL]).isna().sum()
    actual_missing = {k: int(v) for k, v in missing_counts.items() if v > 0}
    if strict_missing_counts and actual_missing != EXPECTED_MISSING_COUNTS:
        raise AssertionError(
            "Missing-value counts changed. "
            f"expected={EXPECTED_MISSING_COUNTS}, actual={actual_missing}"
        )

    _validate_lags(work)
    _validate_structural_missingness(work)
    _validate_pama(work, verify_source=verify_pama_source)

    # Duty schedule contract: old 35/20 before 2026-07; 25/20 from 2026-07.
    pre = work[work[PERIOD_COL] < pd.Period("2026-07", freq="M")]
    post = work[work[PERIOD_COL] >= pd.Period("2026-07", freq="M")]
    if set(pre["customs_duty_pct"].unique()) - {35.0, 20.0}:
        raise AssertionError("Unexpected customs duty before 2026-07")
    if set(post["customs_duty_pct"].unique()) - {25.0, 20.0}:
        raise AssertionError("Unexpected customs duty from 2026-07 onwards")

    split_counts = (
        work[PERIOD_COL]
        .map(split_for_period)
        .value_counts()
        .sort_index()
        .to_dict()
    )
    expected_splits = {"train": 1152, "val": 384, "test": 352}
    if split_counts != expected_splits:
        raise AssertionError(
            f"Split row counts changed: expected={expected_splits}, actual={split_counts}"
        )

    return {
        "rows": int(len(work)),
        "columns": int(len(df.columns)),
        "series": int(len(series_counts)),
        "months": int(len(months)),
        "period_start": str(months.min()),
        "period_end": str(months.max()),
        "rows_per_month": int(rows_per_month.iloc[0]),
        "missing_counts": actual_missing,
        "split_rows": {k: int(v) for k, v in split_counts.items()},
        "pama_source_verified": bool(verify_pama_source),
        "checks_passed": True,
    }


def load_modeling_dataset(
    path: Path = RAW_CSV,
    *,
    validate: bool = True,
    verify_pama_source: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    raw = load_raw_csv(path)
    report = (
        validate_dataset(raw, verify_pama_source=verify_pama_source)
        if validate
        else {"checks_passed": False}
    )
    df = attach_period(raw)
    df["split"] = df[PERIOD_COL].map(split_for_period)
    return df, report
