from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from forecasting.data import DERIVED_DIR  # noqa: E402
from forecasting.evaluation.backtest import (  # noqa: E402
    add_subperiod,
    evaluate_prediction_frame,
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
    if isinstance(value, float):
        return None if np.isnan(value) else value
    return value


def main() -> None:
    exp_dir = DERIVED_DIR / "experiments"
    sar_dir = exp_dir / "sarimax"
    xgb_dir = exp_dir / "xgboost"
    final_dir = exp_dir / "final_test"
    final_dir.mkdir(parents=True, exist_ok=True)

    with open(exp_dir / "ensemble_config.json", encoding="utf-8") as handle:
        config = json.load(handle)

    sar = pd.read_csv(sar_dir / "sarimax_test_predictions.csv")
    xgb = pd.read_csv(xgb_dir / "xgb_test_predictions.csv")

    keys = ["origin_month", "year_month", "horizon", "region", "channel", "segment"]
    left = sar[keys + ["units_sold", "prediction"]].rename(
        columns={"units_sold": "units_sold_sarimax", "prediction": "prediction_sarimax"}
    )
    right = xgb[keys + ["units_sold", "prediction"]].rename(
        columns={"units_sold": "units_sold_xgboost", "prediction": "prediction_xgboost"}
    )
    merged = left.merge(
        right,
        on=keys,
        how="outer",
        validate="one_to_one",
        indicator=True,
    )
    if not (merged["_merge"] == "both").all():
        raise AssertionError("Test prediction rows do not align between SARIMAX and XGBoost")
    if not np.allclose(merged["units_sold_sarimax"], merged["units_sold_xgboost"]):
        raise AssertionError("Test actuals differ between SARIMAX and XGBoost frames")

    selected = config["selected_model"]
    if selected == "ensemble":
        weight = float(config["weight_sarimax"])
        prediction = (
            weight * merged["prediction_sarimax"]
            + (1.0 - weight) * merged["prediction_xgboost"]
        )
        method = "ensemble_final"
    elif selected == "sarimax":
        prediction = merged["prediction_sarimax"]
        method = config["sarimax_method"]
    elif selected == "xgboost":
        prediction = merged["prediction_xgboost"]
        method = config["xgboost_method"]
    else:
        raise ValueError(f"Unknown selected model: {selected}")

    final = merged[keys].copy()
    final["split"] = "test"
    final["units_sold"] = merged["units_sold_sarimax"]
    final["method"] = method
    final["prediction"] = np.asarray(prediction, dtype=float)
    final = add_subperiod(final)
    final = final[
        [
            "split",
            "origin_month",
            "year_month",
            "horizon",
            "region",
            "channel",
            "segment",
            "units_sold",
            "method",
            "prediction",
            "subperiod",
        ]
    ]
    final.to_csv(final_dir / "final_test_predictions.csv", index=False)

    metrics = evaluate_prediction_frame(final)
    metrics["overall"].to_csv(final_dir / "final_test_metrics_overall.csv", index=False)
    metrics["by_subperiod"].to_csv(
        final_dir / "final_test_metrics_by_subperiod.csv", index=False
    )
    metrics["by_series"].to_csv(
        final_dir / "final_test_metrics_by_series.csv", index=False
    )
    metrics["by_horizon"].to_csv(
        final_dir / "final_test_metrics_by_horizon.csv", index=False
    )

    baseline_path = DERIVED_DIR / "baseline_metrics_overall.csv"
    baseline_test = pd.read_csv(baseline_path)
    baseline_test = baseline_test[baseline_test["split"] == "test"]

    report = {
        "selected_model": selected,
        "selected_method": method,
        "ensemble_config": config,
        "test_metrics": metrics["overall"].to_dict(orient="records"),
        "baseline_test_metrics": baseline_test.to_dict(orient="records"),
        "note": "Single final test evaluation. Do not tune after viewing these results.",
    }
    with open(final_dir / "final_test_report.json", "w", encoding="utf-8") as handle:
        json.dump(_json_ready(report), handle, indent=2)

    print("\nFinal test metrics:")
    print(
        format_metrics_table(
            metrics["overall"][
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
    print("\nFinal test metrics by subperiod:")
    print(
        format_metrics_table(
            metrics["by_subperiod"][
                ["method", "subperiod", "n", "wape_pct", "mae", "bias_pct"]
            ]
        )
    )
    print("\nBaseline test metrics for reference:")
    print(
        format_metrics_table(
            baseline_test[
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


if __name__ == "__main__":
    main()