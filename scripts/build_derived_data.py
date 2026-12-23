r"""Build validation manifests, derived feature views, scenarios, and direct-horizon tables.

Run from project root:
    .\.venv\Scripts\python.exe scripts\build_derived_data.py
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from forecasting.data import (  # noqa: E402
    DERIVED_DIR,
    ORIGINS,
    RAW_CSV,
    TARGET_DEFINITION,
    compute_sha256,
    load_modeling_dataset,
)
from forecasting.features import (  # noqa: E402
    SCENARIOS,
    add_derived_month_columns,
    build_direct_horizon_tables,
    build_feature_allowlist,
    build_month_views,
    build_scenario_table,
)


def _json_ready(value):
    if isinstance(value, dict):
        return {str(k): _json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if np.isnan(value) else float(value)
    if isinstance(value, (pd.Period,)):
        return str(value)
    return value


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(_json_ready(payload), handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def build_split_manifest(derived: pd.DataFrame, raw_sha: str) -> dict:
    splits = {}
    for split in ["train", "val", "test"]:
        sub = derived.loc[derived["split"] == split]
        splits[split] = {
            "start": str(sub["period"].min()),
            "end": str(sub["period"].max()),
            "months": int(sub["period"].nunique()),
            "rows": int(len(sub)),
            "series": int(sub.groupby(["region", "channel", "segment"]).ngroups),
        }
    series = (
        derived[["region", "channel", "segment"]]
        .drop_duplicates()
        .sort_values(["region", "channel", "segment"])
        .to_dict(orient="records")
    )
    return {
        "source_csv": str(RAW_CSV.relative_to(ROOT)).replace("\\", "/"),
        "source_sha256": raw_sha,
        "grain": ["year_month", "region", "channel", "segment"],
        "months": [str(p) for p in pd.period_range("2022-01", "2026-11", freq="M")],
        "series": series,
        "splits": splits,
        "forecast_origins": ORIGINS,
        "test_subperiods": {
            "pre_duty_change": {
                "start": "2026-01",
                "end": "2026-06",
                "reason": "Customs duty still 35/20 before July 2026.",
            },
            "post_duty_change": {
                "start": "2026-07",
                "end": "2026-11",
                "reason": "Customs duty changes to 25/20 from July 2026.",
            },
        },
    }


def build_metadata(report: dict, raw_sha: str, source_path: Path) -> dict:
    packages = {}
    for name in ["pandas", "numpy", "scikit-learn", "xgboost", "statsmodels"]:
        try:
            module = __import__(name.replace("-", "_"))
            packages[name] = getattr(module, "__version__", "unknown")
        except Exception:
            packages[name] = "not-installed"
    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_csv": str(source_path.relative_to(ROOT)).replace("\\", "/"),
        "source_sha256": raw_sha,
        "source_size_bytes": int(source_path.stat().st_size),
        "validation_report": report,
        "target_definition": TARGET_DEFINITION,
        "decisions": {
            "tender_contract_rows": "Excluded; current Regular-only definition retained.",
            "primary_evaluation_mode": "Operational (lag-2 PAMA, scheduled outages, as-of-origin weather/outage climatology).",
            "oracle_comparison_mode": "Oracle uses realized target-month weather/outage and lag-1 PAMA for comparison only.",
            "split": "Chronological 2022-01..2024-12 train / 2025-01..2025-12 validation / 2026-01..2026-11 test.",
            "test_evaluation": "Single evaluation at origin 2025-12 after validation selection; report Jan-Jun and Jul-Nov separately.",
        },
        "derived_columns": {
            "pama_prod_lag_2": "PAMA production shifted 2 months within segment (source t-2), masked to Export/UPS-Solar NaN.",
            "pama_sales_lag_2": "PAMA sales shifted 2 months within segment (source t-2), masked to Export/UPS-Solar NaN.",
            "pama_prod_rolling_3m_lag_2": "Mean of PAMA production for source months t-2..t-4, masked to Export/UPS-Solar NaN.",
            "units_prev_3m_mean": "Per-series mean of prior 3 months (t-3..t-1), for baseline helper only.",
            "units_origin": "Per-series units_sold at forecast origin month (direct-horizon table).",
            "units_trailing_3m_mean": "Per-series mean of origin T-2..T (direct-horizon table).",
            "units_trailing_6m_mean": "Per-series mean of origin T-5..T (direct-horizon table).",
        },
        "scenarios": {k: v for k, v in SCENARIOS.items()},
        "artifact_notes": {
            "train_features.csv": "As-observed month-grain train view with realized historical feature values; fit/diagnostics and oracle comparison.",
            "val_features.csv": "As-observed month-grain validation view with realized values; oracle comparison and diagnostics.",
            "test_features.csv": "As-observed month-grain test view with realized values; single final oracle comparison only.",
            "scenario_exog.csv": "Operational as-of-origin scenario values for validation/test forecast origins; scenario assumptions and is_forecast=True.",
            "direct_horizon_train.csv": "Operational direct multi-horizon training examples (targets inside train, origins 2022-12..2024-11, features known at origin).",
            "direct_horizon_val.csv": "Operational direct multi-horizon validation examples at origin 2024-12 (horizons 1..12).",
            "direct_horizon_test.csv": "Operational direct multi-horizon test examples at origin 2025-12 (horizons 1..11).",
        },
        "base_dependencies": {
            "pyarrow": "not-installed; derived artifacts are written as CSV",
        },
        "package_versions": packages,
        "limitations": [
            "Sales and load-shedding are synthetic; import duties are backfilled before FY2025-26.",
            "Channel and segment are structurally confounded; structural missingness can act as an identifier proxy.",
            "PAMA is segment-month level and identical across regions; it cannot explain regional differences.",
            "Only 59 total months exist (36 training months), so seasonal models are data-limited.",
            "Post-test refit through 2026-11 is for production use after the single test evaluation, not for tuning.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=DERIVED_DIR)
    args = parser.parse_args()
    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Step 1: validating source dataset contract...")
    raw_sha = compute_sha256(RAW_CSV)
    df, report = load_modeling_dataset(RAW_CSV, validate=True, verify_pama_source=True)
    print(
        f"  validated {report['rows']} rows x {report['columns']} columns, "
        f"{report['series']} series, {report['months']} months; sha256={raw_sha[:16]}"
    )

    manifest = build_split_manifest(df, raw_sha)
    metadata = build_metadata(report, raw_sha, RAW_CSV)
    write_json(out_dir / "split_manifest.json", manifest)
    write_json(out_dir / "dataset_metadata.json", metadata)
    print("  wrote split_manifest.json and dataset_metadata.json")

    print("Step 2: building derived views, allowlist, scenarios, and direct-horizon tables...")
    derived = add_derived_month_columns(df)
    allowlist = build_feature_allowlist()
    write_json(out_dir / "feature_allowlist.json", allowlist)

    month_views = build_month_views(derived)
    for split, view in month_views.items():
        view.to_csv(out_dir / f"{split}_features.csv", index=False)
        print(f"  wrote {split}_features.csv ({len(view)} rows, {len(view.columns)} cols)")

    scenarios = build_scenario_table(derived)
    scenarios.to_csv(out_dir / "scenario_exog.csv", index=False)
    print(f"  wrote scenario_exog.csv ({len(scenarios)} rows)")

    direct = build_direct_horizon_tables(derived)
    for split, table in direct.items():
        table.to_csv(out_dir / f"direct_horizon_{split}.csv", index=False)
        print(
            f"  wrote direct_horizon_{split}.csv ({len(table)} rows, "
            f"origins={table['origin_month'].nunique()})"
        )

    # Cross-check direct operational features against baseline scenarios.
    baseline_map = {
        "val": "baseline_val_2025",
        "test": "baseline_test_2026",
    }
    for split, scenario_id in baseline_map.items():
        table = direct[split]
        scen = scenarios.loc[scenarios["scenario_id"] == scenario_id]
        for feature in [
            "avg_temp_c",
            "hot_days_gt_35c",
            "cold_days_lt_10c",
            "scheduled_hours_per_day",
        ]:
            sub = scen.loc[scen["feature"] == feature, ["year_month", "region", "value"]]
            check = table[["year_month", "region", feature, "channel"]].merge(
                sub, on=["year_month", "region"], how="left", validate="m:1"
            )
            mask = check["channel"] != "Export"
            if not np.allclose(
                check.loc[mask, feature].astype(float),
                check.loc[mask, "value"].astype(float),
            ):
                raise AssertionError(
                    f"direct_horizon_{split} {feature} differs from {scenario_id}"
                )
        for feature in ["pama_prod_lag_2", "pama_prod_rolling_3m_lag_2"]:
            sub = scen.loc[
                scen["feature"] == feature, ["year_month", "segment", "value"]
            ]
            check = table[
                ["year_month", "segment", feature, "channel"]
            ].merge(sub, on=["year_month", "segment"], how="left", validate="m:1")
            mask = (check["channel"] != "Export") & (check["segment"] != "UPS / Solar")
            if not np.allclose(
                check.loc[mask, feature].astype(float),
                check.loc[mask, "value"].astype(float),
            ):
                raise AssertionError(
                    f"direct_horizon_{split} {feature} differs from {scenario_id}"
                )
    print("  cross-checked direct-horizon scenarios against scenario_exog.csv")
    print("Done. Derived artifacts are in", out_dir)


if __name__ == "__main__":
    main()
