"""Derived feature views, operational scenarios, and direct-horizon tables.

All transformations here are built from the immutable raw dataset. The key
rules:
- operational PAMA features use lag-2 (strictly conservative publication rule);
- future scenarios use only information available at the forecast origin;
- structural missingness (Export / UPS-Solar) is preserved, never imputed;
- feature allowlists are explicit and exclude leakage/redundant columns.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from forecasting.data import (
    ALWAYS_FORBIDDEN,
    ID_COLS,
    ORIGINS,
    PAMA_SOURCE_CSV,
    PERIOD_COL,
    SERIES_COLS,
    TARGET,
    TARGET_DEFINITION,
    TRAIN_END,
    VAL_END,
    attach_period,
)

PAMA_CATEGORY_TO_SEGMENT = {
    "passenger_cars": "Automotive",
    "jeeps_pickups": "Automotive",
    "two_three_wheelers": "Motorcycle",
    "trucks": "Truck / Tractor",
    "buses": "Truck / Tractor",
    "farm_tractors": "Truck / Tractor",
}

SEGMENTS_WITH_PAMA = ["Automotive", "Motorcycle", "Truck / Tractor"]
REGIONS = ["Central", "North", "South", "West"]

PAMA_OPERATIONAL_COLS = [
    "pama_prod_lag_2",
    "pama_sales_lag_2",
    "pama_prod_rolling_3m_lag_2",
]

MONTH_VIEW_COLUMNS = [
    "year_month",
    "region",
    "channel",
    "segment",
    "split",
    "units_sold",
    "month_sin",
    "month_cos",
    "units_lag_1",
    "units_lag_12",
    "units_prev_3m_mean",
    "avg_temp_c",
    "hot_days_gt_35c",
    "cold_days_lt_10c",
    "scheduled_hours_per_day",
    "actual_outage_hours_per_day",
    "pama_prod_lag_2",
    "pama_prod_rolling_3m_lag_2",
    "pama_prod_lag_1",
    "pama_prod_rolling_3m_lag_1",
    "pama_sales_lag_12",
    "is_rabi_harvest",
    "is_kharif_harvest",
]

DIRECT_HORIZON_COLUMNS = [
    "split",
    "origin_month",
    "year_month",
    "horizon",
    "region",
    "channel",
    "segment",
    "units_sold",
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

SCENARIO_COLUMNS = [
    "scenario_id",
    "origin_month",
    "year_month",
    "feature",
    "region",
    "segment",
    "value",
    "source_or_assumption",
    "is_forecast",
]

# Forecast origins and target windows for the scenario table.
SCENARIOS = {
    "baseline_val_2025": {
        "split": "validation",
        "origin": ORIGINS["validation"]["origin"],
        "target_start": ORIGINS["validation"]["target_start"],
        "target_end": ORIGINS["validation"]["target_end"],
        "duty_mode": "scheduled",
    },
    "baseline_test_2026": {
        "split": "test",
        "origin": ORIGINS["test"]["origin"],
        "target_start": ORIGINS["test"]["target_start"],
        "target_end": ORIGINS["test"]["target_end"],
        "duty_mode": "scheduled",
    },
    "policy_duty_frozen_test_2026": {
        "split": "test",
        "origin": ORIGINS["test"]["origin"],
        "target_start": ORIGINS["test"]["target_start"],
        "target_end": ORIGINS["test"]["target_end"],
        "duty_mode": "frozen",
    },
}


def build_feature_allowlist() -> dict:
    core_operational = [
        *ID_COLS,
        "month_sin",
        "month_cos",
        "units_lag_1",
        "units_lag_12",
        "avg_temp_c",
        "hot_days_gt_35c",
        "cold_days_lt_10c",
        "scheduled_hours_per_day",
        "pama_prod_lag_2",
        "pama_prod_rolling_3m_lag_2",
    ]
    oracle_comparison = [
        *ID_COLS,
        "month_sin",
        "month_cos",
        "units_lag_1",
        "units_lag_12",
        "avg_temp_c",
        "hot_days_gt_35c",
        "cold_days_lt_10c",
        "scheduled_hours_per_day",
        "pama_prod_lag_1",
        "pama_prod_rolling_3m_lag_1",
    ]
    direct_operational = [
        *ID_COLS,
        "horizon",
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
    ]
    payload = {
        "target": TARGET,
        "time_column": "year_month",
        "target_definition": TARGET_DEFINITION,
        "id_columns": ID_COLS,
        "core_operational": core_operational,
        "oracle_comparison": oracle_comparison,
        "optional_ablation": [
            "is_rabi_harvest",
            "is_kharif_harvest",
            "actual_outage_hours_per_day",
            "pama_sales_lag_12",
        ],
        "direct_horizon_operational": direct_operational,
        "direct_horizon_optional_ablation": [
            "is_rabi_harvest",
            "is_kharif_harvest",
        ],
        "baseline_helpers": ["units_prev_3m_mean"],
        "scenario_only": {
            "customs_duty_pct": "Not learnable: 25% first appears inside the 2026 test period; scenario/ablation only.",
            "fca_rs_per_kwh": "Incomplete, global, billed-month keyed; excluded from primary models.",
        },
        "always_forbidden": ALWAYS_FORBIDDEN,
        "notes": [
            "Operational primary mode uses lag-2 PAMA, scheduled outages, and as-of-origin weather/outage climatology.",
            "Oracle comparison mode replaces lag-2 PAMA with realized lag-1 PAMA and uses observed future features.",
            "Direct-horizon tables contain only features known at the origin under the baseline scenario.",
            "Structural NaNs must be preserved; do not zero-impute PAMA, outage, or FCA across channels/segments.",
        ],
    }
    # Self-check: no allowed feature may be in the forbidden set.
    for key in [
        "core_operational",
        "oracle_comparison",
        "optional_ablation",
        "direct_horizon_operational",
        "direct_horizon_optional_ablation",
    ]:
        bad = set(payload[key]) & set(ALWAYS_FORBIDDEN)
        if bad:
            raise AssertionError(f"Allowlist {key} contains forbidden columns: {sorted(bad)}")
    return payload


def _pama_operational_from_source(path: Path = PAMA_SOURCE_CSV) -> pd.DataFrame:
    pama = pd.read_csv(path)
    pama["segment"] = pama["category"].map(PAMA_CATEGORY_TO_SEGMENT)
    seg = (
        pama.dropna(subset=["segment"])
        .groupby(["year_month", "segment"], as_index=False)[
            ["production_units", "sales_units"]
        ]
        .sum()
        .sort_values(["segment", "year_month"])
        .reset_index(drop=True)
    )
    grp = seg.groupby("segment", sort=False)
    seg["pama_prod_lag_2"] = grp["production_units"].shift(2)
    seg["pama_sales_lag_2"] = grp["sales_units"].shift(2)
    seg["pama_prod_rolling_3m_lag_2"] = grp["production_units"].transform(
        lambda s: s.shift(2).rolling(3, min_periods=3).mean().round(1)
    )
    return seg[["year_month", "segment", *PAMA_OPERATIONAL_COLS]]


def add_derived_month_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add operational PAMA lag-2 columns and prior-3-month target mean."""
    out = df.copy().reset_index(drop=True)
    out = attach_period(out)
    out = out.sort_values([*SERIES_COLS, PERIOD_COL]).reset_index(drop=True)

    grp = out.groupby(SERIES_COLS, sort=False)
    out["units_prev_3m_mean"] = grp["units_sold"].transform(
        lambda s: s.shift(1).rolling(3, min_periods=3).mean()
    )

    # Rebuild lag-2 from the source so 2022-01 is populated where the source
    # history permits (source starts 2021-07), then join and mask structurally.
    pama_lag2 = _pama_operational_from_source()
    merged = out[["year_month", "segment"]].merge(
        pama_lag2, on=["year_month", "segment"], how="left", validate="m:1"
    )
    covered = (out["channel"] != "Export") & (out["segment"] != "UPS / Solar")
    for col in PAMA_OPERATIONAL_COLS:
        out[col] = merged[col].where(covered).to_numpy()

    # Contract checks on derived operational PAMA.
    for col in PAMA_OPERATIONAL_COLS:
        if out.loc[~covered, col].notna().any():
            raise AssertionError(f"{col} must stay NaN for Export and UPS / Solar")
    # Covered segment-months must have populated lag-2 values across 2022-2026.
    covered_counts = out.loc[covered].groupby(["year_month", "segment"])[
        PAMA_OPERATIONAL_COLS
    ].nunique(dropna=False)
    if (covered_counts > 1).any().any():
        raise AssertionError("PAMA operational features must be identical within segment-month")
    if out.loc[covered, "pama_prod_lag_2"].isna().any():
        raise AssertionError("pama_prod_lag_2 unexpectedly missing for covered rows")
    if out.loc[covered, "pama_prod_rolling_3m_lag_2"].isna().any():
        raise AssertionError("pama_prod_rolling_3m_lag_2 unexpectedly missing for covered rows")

    # Cross-check lag-2 against the existing lag-1 column: for t >= 2022-02,
    # lag_2[t] should equal lag_1[t-1] within covered segment-months.
    seg_l1 = (
        out.loc[covered, ["year_month", "segment", "pama_prod_lag_1"]]
        .drop_duplicates()
        .assign(period=lambda x: pd.PeriodIndex(x["year_month"], freq="M"))
        .sort_values(["segment", "period"])
    )
    seg_l1["expected_lag2"] = seg_l1.groupby("segment")["pama_prod_lag_1"].shift(1)
    check = out.loc[covered, ["year_month", "segment", "pama_prod_lag_2"]].merge(
        seg_l1[["year_month", "segment", "expected_lag2"]],
        on=["year_month", "segment"],
        how="left",
        validate="m:1",
    )
    mask_expected = check["expected_lag2"].notna()
    if not np.allclose(
        check.loc[mask_expected, "pama_prod_lag_2"].astype(float),
        check.loc[mask_expected, "expected_lag2"].astype(float),
    ):
        raise AssertionError("pama_prod_lag_2 inconsistent with shifted lag-1 column")

    out["split"] = out[PERIOD_COL].map(
        lambda p: "train"
        if p <= TRAIN_END
        else ("val" if p <= VAL_END else "test")
    )
    return out


def build_month_views(derived: pd.DataFrame) -> dict[str, pd.DataFrame]:
    missing_cols = [c for c in MONTH_VIEW_COLUMNS if c not in derived.columns]
    if missing_cols:
        raise AssertionError(f"Missing month view columns: {missing_cols}")
    views = {}
    for split in ["train", "val", "test"]:
        view = (
            derived.loc[derived["split"] == split, MONTH_VIEW_COLUMNS]
            .sort_values(["year_month", *SERIES_COLS])
            .reset_index(drop=True)
        )
        bad = (set(view.columns) & set(ALWAYS_FORBIDDEN)) - {"year_month", TARGET}
        if bad:
            raise AssertionError(f"Forbidden columns leaked into {split} view: {bad}")
        views[split] = view
    return views


def _target_periods(start: str, end: str) -> list[pd.Period]:
    return list(pd.period_range(start, end, freq="M"))


def _asof_region_month_scenarios(
    derived: pd.DataFrame, origin: pd.Period, target_periods: list[pd.Period]
) -> pd.DataFrame:
    """Climatology by region and calendar month using data <= origin only."""
    hist = derived.loc[derived[PERIOD_COL] <= origin].copy()
    hist["_month"] = hist[PERIOD_COL].dt.month
    feature_cols = [
        "avg_temp_c",
        "hot_days_gt_35c",
        "cold_days_lt_10c",
        "scheduled_hours_per_day",
    ]
    clim = hist.groupby(["region", "_month"], as_index=False)[feature_cols].mean()
    rows = []
    for target in target_periods:
        for region in REGIONS:
            match = clim[
                (clim["region"] == region) & (clim["_month"] == target.month)
            ]
            if match.empty:
                raise AssertionError(
                    f"No as-of-origin climatology for region={region}, month={target.month}, origin={origin}"
                )
            for feature in feature_cols:
                rows.append(
                    {
                        "origin_month": str(origin),
                        "year_month": str(target),
                        "feature": feature,
                        "region": region,
                        "segment": "ALL",
                        "value": float(match.iloc[0][feature]),
                    }
                )
    return pd.DataFrame(rows)


def _asof_pama_scenarios(
    derived: pd.DataFrame, origin: pd.Period, target_periods: list[pd.Period]
) -> pd.DataFrame:
    log = derived.loc[
        (derived[PERIOD_COL] == origin)
        & (derived["channel"] != "Export")
        & (derived["segment"] != "UPS / Solar")
    ]
    vals = (
        log.groupby("segment")[["pama_prod_lag_2", "pama_prod_rolling_3m_lag_2"]]
        .first()
        .reindex(SEGMENTS_WITH_PAMA)
    )
    rows = []
    for target in target_periods:
        for segment in SEGMENTS_WITH_PAMA:
            for feature in ["pama_prod_lag_2", "pama_prod_rolling_3m_lag_2"]:
                value = vals.loc[segment, feature]
                rows.append(
                    {
                        "origin_month": str(origin),
                        "year_month": str(target),
                        "feature": feature,
                        "region": "ALL",
                        "segment": segment,
                        "value": float(value) if pd.notna(value) else np.nan,
                    }
                )
    return pd.DataFrame(rows)


def _duty_scenarios(
    derived: pd.DataFrame,
    origin: pd.Period,
    target_periods: list[pd.Period],
    duty_mode: str,
) -> pd.DataFrame:
    if duty_mode == "scheduled":
        lookup = (
            derived[["year_month", "segment", "customs_duty_pct"]]
            .drop_duplicates(["year_month", "segment"])
            .set_index(["year_month", "segment"])["customs_duty_pct"]
        )
    elif duty_mode == "frozen":
        rates = (
            derived.loc[derived[PERIOD_COL] == origin]
            .groupby("segment")["customs_duty_pct"]
            .first()
            .to_dict()
        )
        lookup = None
    else:
        raise ValueError(f"Unknown duty_mode: {duty_mode}")

    rows = []
    for target in target_periods:
        for segment in sorted(derived["segment"].unique()):
            if duty_mode == "scheduled":
                value = float(lookup.loc[(str(target), segment)])
            else:
                value = float(rates[segment])
            rows.append(
                {
                    "origin_month": str(origin),
                    "year_month": str(target),
                    "feature": "customs_duty_pct",
                    "region": "ALL",
                    "segment": segment,
                    "value": value,
                }
            )
    return pd.DataFrame(rows)


def _fca_scenario(
    derived: pd.DataFrame, origin: pd.Period, target_periods: list[pd.Period]
) -> pd.DataFrame:
    hist = (
        derived.loc[
            (derived[PERIOD_COL] <= origin) & derived["fca_rs_per_kwh"].notna(),
            [PERIOD_COL, "fca_rs_per_kwh"],
        ]
        .drop_duplicates(PERIOD_COL)
        .sort_values(PERIOD_COL)
    )
    if hist.empty:
        value = np.nan
    else:
        value = float(hist.iloc[-1]["fca_rs_per_kwh"])
    return pd.DataFrame(
        [
            {
                "origin_month": str(origin),
                "year_month": str(target),
                "feature": "fca_rs_per_kwh",
                "region": "ALL",
                "segment": "ALL",
                "value": value,
            }
            for target in target_periods
        ]
    )


def _dump_scenario_rows(df: pd.DataFrame, assumptions: dict[str, str]) -> pd.DataFrame:
    out = df.copy()
    out["source_or_assumption"] = out["feature"].map(assumptions)
    if out["source_or_assumption"].isna().any():
        missing = sorted(out.loc[out["source_or_assumption"].isna(), "feature"].unique())
        raise AssertionError(f"Missing scenario assumption text for: {missing}")
    out["is_forecast"] = True
    return out


def build_scenario_table(derived: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for scenario_id, spec in SCENARIOS.items():
        origin = pd.Period(spec["origin"], freq="M")
        targets = _target_periods(spec["target_start"], spec["target_end"])
        assumptions = {
            "avg_temp_c": "As-of-origin climatology by region and calendar month (data <= origin); scenario input, not realized weather.",
            "hot_days_gt_35c": "As-of-origin climatology by region and calendar month (data <= origin); scenario input, not realized weather.",
            "cold_days_lt_10c": "As-of-origin climatology by region and calendar month (data <= origin); scenario input, not realized weather.",
            "scheduled_hours_per_day": "As-of-origin scheduled-outage climatology by region and calendar month (data <= origin); Export remains structurally missing.",
            "pama_prod_lag_2": "Operational persistence of latest lag-2 PAMA production known at origin (source through origin-2); UPS / Solar and Export remain missing.",
            "pama_prod_rolling_3m_lag_2": "Operational persistence of latest lag-2 3-month PAMA production average known at origin.",
            "fca_rs_per_kwh": "Persistence of latest billed-month FCA at/before origin; excluded from primary models and billed-month keyed.",
            "customs_duty_pct": (
                "Scheduled FBR customs duty policy rate; scenario only, excluded from primary model features."
                if spec["duty_mode"] == "scheduled"
                else "Customs duty frozen at origin-month rate; scenario only, excluded from primary model features."
            ),
        }
        region = _asof_region_month_scenarios(derived, origin, targets)
        pama = _asof_pama_scenarios(derived, origin, targets)
        duty = _duty_scenarios(derived, origin, targets, spec["duty_mode"])
        fca = _fca_scenario(derived, origin, targets)
        combined = pd.concat([region, pama, duty, fca], ignore_index=True)
        combined = _dump_scenario_rows(combined, assumptions)
        combined.insert(0, "scenario_id", scenario_id)
        frames.append(combined)
    out = pd.concat(frames, ignore_index=True)[SCENARIO_COLUMNS]
    if out.duplicated(["scenario_id", "year_month", "feature", "region", "segment"]).any():
        raise AssertionError("Duplicate keys in scenario table")
    return out


def _origin_snapshots(derived: pd.DataFrame) -> pd.DataFrame:
    d = derived.sort_values([*SERIES_COLS, PERIOD_COL]).copy()
    grp = d.groupby(SERIES_COLS, sort=False)["units_sold"]
    d["units_origin"] = d["units_sold"]
    d["units_trailing_3m_mean"] = grp.transform(
        lambda s: s.rolling(3, min_periods=3).mean()
    )
    d["units_trailing_6m_mean"] = grp.transform(
        lambda s: s.rolling(6, min_periods=6).mean()
    )
    return d[
        [
            "year_month",
            *SERIES_COLS,
            "units_origin",
            "units_trailing_3m_mean",
            "units_trailing_6m_mean",
        ]
    ]


def _scenario_wide(scenarios: pd.DataFrame, feature: str, key: str) -> pd.DataFrame:
    sub = scenarios.loc[scenarios["feature"] == feature].copy()
    sub = sub.rename(columns={"value": feature})
    return sub[["year_month", key, feature]]


def _build_direct_rows(
    derived: pd.DataFrame,
    snapshots: pd.DataFrame,
    origin: pd.Period,
    target_periods: list[pd.Period],
    split: str,
) -> pd.DataFrame:
    if not target_periods:
        return pd.DataFrame(columns=DIRECT_HORIZON_COLUMNS)
    origin_str = str(origin)
    targets_str = [str(p) for p in target_periods]

    target_rows = derived.loc[
        derived["year_month"].isin(targets_str),
        [
            "year_month",
            *SERIES_COLS,
            "units_sold",
            "month_sin",
            "month_cos",
            "units_lag_12",
            "is_rabi_harvest",
            "is_kharif_harvest",
        ],
    ].copy()
    target_rows["horizon"] = target_rows["year_month"].map(
        {str(p): (p - origin).n for p in target_periods}
    )

    origin_snap = snapshots.loc[snapshots["year_month"] == origin_str].drop(
        columns=["year_month"]
    )
    target_rows = target_rows.merge(
        origin_snap, on=SERIES_COLS, how="left", validate="m:1"
    )

    # As-of-origin region/month scenario values for weather and outages.
    region_scen = _asof_region_month_scenarios(derived, origin, target_periods)
    for feature in [
        "avg_temp_c",
        "hot_days_gt_35c",
        "cold_days_lt_10c",
        "scheduled_hours_per_day",
    ]:
        target_rows = target_rows.merge(
            _scenario_wide(region_scen, feature, "region"),
            on=["year_month", "region"],
            how="left",
            validate="m:1",
        )

    # As-of-origin PAMA persistence by segment.
    pama_scen = _asof_pama_scenarios(derived, origin, target_periods)
    for feature in ["pama_prod_lag_2", "pama_prod_rolling_3m_lag_2"]:
        target_rows = target_rows.merge(
            _scenario_wide(pama_scen, feature, "segment"),
            on=["year_month", "segment"],
            how="left",
            validate="m:1",
        )

    export = target_rows["channel"] == "Export"
    no_pama = export | (target_rows["segment"] == "UPS / Solar")
    target_rows.loc[export, "scheduled_hours_per_day"] = np.nan
    for col in ["pama_prod_lag_2", "pama_prod_rolling_3m_lag_2"]:
        target_rows.loc[no_pama, col] = np.nan

    target_rows["origin_month"] = origin_str
    target_rows["split"] = split
    out = target_rows[DIRECT_HORIZON_COLUMNS].sort_values(
        ["horizon", "year_month", *SERIES_COLS]
    )
    return out.reset_index(drop=True)


def _validate_direct_table(df: pd.DataFrame, name: str) -> None:
    if df.empty:
        raise AssertionError(f"{name} is empty")
    keys = ["origin_month", "year_month", *SERIES_COLS]
    if df.duplicated(keys).any():
        raise AssertionError(f"Duplicate keys in {name}")
    if not df["horizon"].between(1, 12).all():
        raise AssertionError(f"Invalid horizon in {name}")
    if df["units_sold"].isna().any() or (df["units_sold"] <= 0).any():
        raise AssertionError(f"Invalid target in {name}")
    for col in [
        "units_origin",
        "units_trailing_3m_mean",
        "units_trailing_6m_mean",
        "units_lag_12",
        "avg_temp_c",
        "hot_days_gt_35c",
        "cold_days_lt_10c",
        "month_sin",
        "month_cos",
    ]:
        if df[col].isna().any():
            raise AssertionError(f"{name} has missing {col}")
    export = df["channel"] == "Export"
    if df.loc[export, "scheduled_hours_per_day"].notna().any():
        raise AssertionError(f"{name} scheduled outages leaked to Export")
    no_pama = export | (df["segment"] == "UPS / Solar")
    for col in ["pama_prod_lag_2", "pama_prod_rolling_3m_lag_2"]:
        if df.loc[no_pama, col].notna().any():
            raise AssertionError(f"{name} {col} leaked to Export/UPS-Solar")
    # Verify target month = origin month + horizon.
    origin_p = pd.PeriodIndex(df["origin_month"], freq="M")
    target_p = pd.PeriodIndex(df["year_month"], freq="M")
    calc_h = (target_p.year - origin_p.year) * 12 + (target_p.month - origin_p.month)
    if not np.array_equal(calc_h, df["horizon"].to_numpy()):
        raise AssertionError(f"{name} horizon does not match origin/target month")
    bad = (set(df.columns) & set(ALWAYS_FORBIDDEN)) - {"year_month", TARGET}
    if bad:
        raise AssertionError(f"{name} contains forbidden columns: {bad}")


def build_direct_horizon_tables(derived: pd.DataFrame) -> dict[str, pd.DataFrame]:
    snapshots = _origin_snapshots(derived)
    months = list(pd.period_range("2022-01", "2026-11", freq="M"))

    # Training examples: targets inside train, origins with >=12 months history.
    train_frames = []
    for origin in months:
        if origin < pd.Period("2022-12", freq="M") or origin >= TRAIN_END:
            continue
        max_horizon = min(12, (TRAIN_END - origin).n)
        targets = [origin + h for h in range(1, max_horizon + 1)]
        train_frames.append(
            _build_direct_rows(derived, snapshots, origin, targets, "train")
        )
    train = pd.concat(train_frames, ignore_index=True)

    val_origin = pd.Period(ORIGINS["validation"]["origin"], freq="M")
    val_targets = _target_periods(
        ORIGINS["validation"]["target_start"], ORIGINS["validation"]["target_end"]
    )
    val = _build_direct_rows(derived, snapshots, val_origin, val_targets, "val")

    test_origin = pd.Period(ORIGINS["test"]["origin"], freq="M")
    test_targets = _target_periods(
        ORIGINS["test"]["target_start"], ORIGINS["test"]["target_end"]
    )
    test = _build_direct_rows(derived, snapshots, test_origin, test_targets, "test")

    tables = {"train": train, "val": val, "test": test}
    for name, table in tables.items():
        _validate_direct_table(table, f"direct_horizon_{name}")
    return tables
