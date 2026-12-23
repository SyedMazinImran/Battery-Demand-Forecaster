from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from forecasting.data import DERIVED_DIR, ORIGINS, SERIES_COLS  # noqa: E402
from forecasting.evaluation.backtest import (  # noqa: E402
    add_subperiod,
    evaluate_prediction_frame,
)
from forecasting.evaluation.metrics import format_metrics_table  # noqa: E402
from forecasting.trend.sarimax_model import (  # noqa: E402
    forecast_result,
    future_exog,
    seasonal_naive_values,
    select_and_fit,
)

ORDER_GRID = [
    ((1, 1, 1), (0, 1, 1, 12)),
    ((0, 1, 1), (0, 1, 1, 12)),
    ((1, 1, 0), (0, 1, 1, 12)),
    ((0, 1, 1), (1, 0, 0, 12)),
]

EXPERIMENTS = {
    "sarimax_no_exog_raw": {"target_transform": "raw", "exog": []},
    "sarimax_no_exog_log": {"target_transform": "log1p", "exog": []},
    "sarimax_temp_raw": {"target_transform": "raw", "exog": ["avg_temp_c"]},
    "sarimax_temp_log": {"target_transform": "log1p", "exog": ["avg_temp_c"]},
    "sarimax_temp_heatcold_raw": {
        "target_transform": "raw",
        "exog": ["avg_temp_c", "hot_days_gt_35c", "cold_days_lt_10c"],
    },
}


def _json_ready(value):
    if isinstance(value, dict):
        return {str(k): _json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if np.isnan(value) else float(value)
    if isinstance(value, float):
        return None if np.isnan(value) else value
    return value


def run_experiment(
    method: str,
    cfg: dict,
    train: pd.DataFrame,
    val: pd.DataFrame,
    scenarios: pd.DataFrame,
    target_periods: list[pd.Period],
    order_grid,
):
    target_strs = [str(p) for p in target_periods]
    horizon_map = {month: h for h, month in enumerate(target_strs, start=1)}

    rows = []
    selection = {}

    for key, tr in train.groupby(SERIES_COLS, sort=True):
        region, channel, segment = key
        key_str = "|".join(key)

        va = val[
            (val["region"] == region)
            & (val["channel"] == channel)
            & (val["segment"] == segment)
        ].sort_values("year_month").reset_index(drop=True)

        if list(va["year_month"]) != target_strs:
            raise AssertionError(f"Validation months mismatch for series {key}")

        meta, result, errors = select_and_fit(
            tr,
            exog_cols=cfg["exog"],
            target_transform=cfg["target_transform"],
            order_grid=order_grid,
        )

        fallback = False
        if meta is None or result is None:
            fallback = True
            preds = seasonal_naive_values(va, train)
            meta = {
                "order": None,
                "seasonal_order": None,
                "aicc": None,
                "converged": False,
            }
        else:
            try:
                fx = future_exog(
                    scenarios,
                    scenario_id="baseline_val_2025",
                    region=region,
                    exog_cols=cfg["exog"],
                    target_months=target_periods,
                )
                preds = forecast_result(
                    result,
                    target_months=target_periods,
                    scenario_exog=fx,
                    target_transform=cfg["target_transform"],
                )
            except Exception as exc:
                fallback = True
                errors.append({"error": f"forecast_failed: {exc}"})
                preds = seasonal_naive_values(va, train)

        meta = {**meta, "fallback": fallback, "errors": errors}
        selection[key_str] = meta

        for row, pred in zip(va.itertuples(index=False), preds):
            rows.append(
                {
                    "split": "val",
                    "origin_month": ORIGINS["validation"]["origin"],
                    "year_month": row.year_month,
                    "horizon": horizon_map[row.year_month],
                    "region": region,
                    "channel": channel,
                    "segment": segment,
                    "units_sold": float(row.units_sold),
                    "method": method,
                    "prediction": float(pred),
                }
            )

    pred_df = pd.DataFrame(rows)
    pred_df = add_subperiod(pred_df)
    return pred_df, selection


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--methods", nargs="*", default=list(EXPERIMENTS.keys()))
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Use only the first candidate order instead of the full grid.",
    )
    args = parser.parse_args()

    unknown = [m for m in args.methods if m not in EXPERIMENTS]
    if unknown:
        raise ValueError(f"Unknown methods: {unknown}")

    train = pd.read_csv(DERIVED_DIR / "train_features.csv")
    val = pd.read_csv(DERIVED_DIR / "val_features.csv")
    scenarios = pd.read_csv(DERIVED_DIR / "scenario_exog.csv")

    target_periods = list(
        pd.period_range(
            ORIGINS["validation"]["target_start"],
            ORIGINS["validation"]["target_end"],
            freq="M",
        )
    )
    order_grid = [ORDER_GRID[0]] if args.fast else ORDER_GRID

    out_dir = DERIVED_DIR / "experiments" / "sarimax"
    out_dir.mkdir(parents=True, exist_ok=True)

    all_preds = []
    all_selections = {}
    selection_meta = {}

    for method in args.methods:
        cfg = EXPERIMENTS[method]
        print(f"Running {method} ...")
        pred_df, selection = run_experiment(
            method=method,
            cfg=cfg,
            train=train,
            val=val,
            scenarios=scenarios,
            target_periods=target_periods,
            order_grid=order_grid,
        )
        pred_df.to_csv(out_dir / f"val_predictions_{method}.csv", index=False)
        with open(
            out_dir / f"selection_{method}.json", "w", encoding="utf-8"
        ) as handle:
            json.dump(_json_ready(selection), handle, indent=2)
        all_preds.append(pred_df)
        all_selections[method] = selection
        selection_meta[method] = {
            "method": method,
            "target_transform": cfg["target_transform"],
            "exog": cfg["exog"],
            "series": selection,
        }
        fallback_count = sum(1 for v in selection.values() if v["fallback"])
        print(f"  fallback series: {fallback_count} / {len(selection)}")

    combined = pd.concat(all_preds, ignore_index=True)
    combined.to_csv(out_dir / "all_val_predictions.csv", index=False)

    metrics = evaluate_prediction_frame(combined)
    metrics["overall"].to_csv(out_dir / "validation_metrics_overall.csv", index=False)
    metrics["by_subperiod"].to_csv(
        out_dir / "validation_metrics_by_subperiod.csv", index=False
    )
    metrics["by_series"].to_csv(
        out_dir / "validation_metrics_by_series.csv", index=False
    )
    metrics["by_horizon"].to_csv(
        out_dir / "validation_metrics_by_horizon.csv", index=False
    )

    overall = metrics["overall"].sort_values("wape_pct").reset_index(drop=True)
    overall.to_csv(out_dir / "validation_summary.csv", index=False)
    best_method = str(overall.iloc[0]["method"])
    best_metrics = overall.iloc[0].to_dict()

    best_config = {
        **selection_meta[best_method],
        "best_method": best_method,
        "validation_metrics": best_metrics,
    }
    with open(out_dir / "sarimax_best_config.json", "w", encoding="utf-8") as handle:
        json.dump(_json_ready(best_config), handle, indent=2)

    print("\nSARIMAX validation results:")
    print(
        format_metrics_table(
            overall[
                [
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
    print(f"\nBest SARIMAX method on validation: {best_method}")


if __name__ == "__main__":
    main()