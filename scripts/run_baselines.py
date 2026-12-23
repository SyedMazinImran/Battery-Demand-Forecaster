r"""Run fixed-origin simple baselines for validation and test windows.

Run from project root:
    .\.venv\Scripts\python.exe scripts\run_baselines.py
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
    compute_sha256,
    load_modeling_dataset,
)
from forecasting.evaluation.backtest import (  # noqa: E402
    BASELINE_METHODS,
    evaluate_prediction_frame,
    fixed_origin_baselines,
)
from forecasting.evaluation.metrics import format_metrics_table  # noqa: E402


def _json_ready(value):
    if isinstance(value, dict):
        return {str(k): _json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if np.isnan(value) else float(value)
    return value


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=DERIVED_DIR)
    args = parser.parse_args()
    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_sha = compute_sha256(RAW_CSV)
    df, report = load_modeling_dataset(RAW_CSV, validate=True, verify_pama_source=True)
    if report["split_rows"] != {"train": 1152, "val": 384, "test": 352}:
        raise AssertionError("Unexpected split row counts while loading baselines")

    frames = []
    for origin_key, split_label in [("validation", "val"), ("test", "test")]:
        spec = ORIGINS[origin_key]
        preds = fixed_origin_baselines(
            df,
            origin=spec["origin"],
            horizon_months=spec["horizon_months"],
            split_label=split_label,
        )
        frames.append(preds)
        print(
            f"Built {split_label} baselines from origin {spec['origin']} "
            f"({spec['horizon_months']} months, {len(preds)} prediction rows)"
        )

    all_preds = pd.concat(frames, ignore_index=True)
    all_preds.to_csv(out_dir / "baseline_predictions.csv", index=False)

    metrics = evaluate_prediction_frame(all_preds)
    metrics["overall"].to_csv(out_dir / "baseline_metrics_overall.csv", index=False)
    metrics["by_subperiod"].to_csv(
        out_dir / "baseline_metrics_by_subperiod.csv", index=False
    )
    metrics["by_series"].to_csv(
        out_dir / "baseline_metrics_by_series.csv", index=False
    )
    metrics["by_horizon"].to_csv(
        out_dir / "baseline_metrics_by_horizon.csv", index=False
    )

    report_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_csv": str(RAW_CSV.relative_to(ROOT)).replace("\\", "/"),
        "source_sha256": raw_sha,
        "protocol": {
            key: value
            for key, value in ORIGINS.items()
        },
        "method_definitions": BASELINE_METHODS,
        "notes": [
            "All baselines are fixed-origin multi-step forecasts, matching the model evaluation protocol.",
            "The earlier ~7% previous-month WAPE was a rolling one-step diagnostic; fixed-origin multi-step errors can be higher and are the proper benchmark here.",
            "Test results are split into pre-duty-change (2026-01..2026-06) and post-duty-change (2026-07..2026-11) periods.",
            "No test-period information is used to fit or select baselines.",
        ],
        "outputs": [
            "baseline_predictions.csv",
            "baseline_metrics_overall.csv",
            "baseline_metrics_by_subperiod.csv",
            "baseline_metrics_by_series.csv",
            "baseline_metrics_by_horizon.csv",
        ],
    }
    with open(out_dir / "baseline_report.json", "w", encoding="utf-8") as handle:
        json.dump(_json_ready(report_payload), handle, indent=2, ensure_ascii=False)
        handle.write("\n")

    overall = metrics["overall"].sort_values(["split", "method"])
    print("\nOverall fixed-origin baseline metrics:")
    print(
        format_metrics_table(
            overall[
                [
                    "split",
                    "method",
                    "n",
                    "wape_pct",
                    "mae",
                    "rmse",
                    "bias_pct",
                    "monthly_aggregate_wape_pct",
                ]
            ]
        )
    )

    sub = metrics["by_subperiod"]
    test_sub = sub.loc[sub["split"] == "test", ["method", "subperiod", "wape_pct"]]
    print("\nTest WAPE by subperiod (%):")
    print(test_sub.pivot(index="method", columns="subperiod", values="wape_pct").round(2).to_string())

    print("\nWrote baseline outputs to", out_dir)


if __name__ == "__main__":
    main()
