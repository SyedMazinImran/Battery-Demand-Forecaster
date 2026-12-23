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
from forecasting.evaluation.backtest import evaluate_prediction_frame  # noqa: E402
from forecasting.evaluation.metrics import format_metrics_table  # noqa: E402
from forecasting.factor.xgb_direct import (  # noqa: E402
    DEFAULT_PARAMS,
    fit_xgb,
    load_allowlist,
    load_direct,
    make_prediction_frame,
    predict_xgb,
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
    if isinstance(value, float):
        return None if np.isnan(value) else value
    return value


def main() -> None:
    allow = load_allowlist()
    core = allow["direct_horizon_operational"]
    harvest = allow["direct_horizon_optional_ablation"]
    no_pama = [c for c in core if not c.startswith("pama_")]

    params = {
        key: value
        for key, value in DEFAULT_PARAMS.items()
        if key
        not in {
            "tree_method",
            "enable_categorical",
            "random_state",
            "objective",
            "n_jobs",
        }
    }

    experiments = {
        "xgb_raw_core": {
            "target_transform": "raw",
            "features": core,
            "params": params,
        },
        "xgb_log_core": {
            "target_transform": "log1p",
            "features": core,
            "params": params,
        },
        "xgb_raw_core_harvest": {
            "target_transform": "raw",
            "features": core + harvest,
            "params": params,
        },
        "xgb_log_core_harvest": {
            "target_transform": "log1p",
            "features": core + harvest,
            "params": params,
        },
        "xgb_log_core_no_pama": {
            "target_transform": "log1p",
            "features": no_pama,
            "params": params,
        },
    }

    train = load_direct("train")
    val = load_direct("val")

    out_dir = DERIVED_DIR / "experiments" / "xgboost"
    out_dir.mkdir(parents=True, exist_ok=True)

    all_preds = []
    validation_summary = []

    for method, cfg in experiments.items():
        print(f"Running {method} ...")
        features = cfg["features"]
        missing = [c for c in features if c not in train.columns or c not in val.columns]
        if missing:
            raise AssertionError(f"{method} missing feature columns: {missing}")

        model = fit_xgb(
            train,
            features=features,
            target_transform=cfg["target_transform"],
            params=cfg["params"],
        )
        preds = predict_xgb(
            model,
            train_df=train,
            eval_df=val,
            features=features,
            target_transform=cfg["target_transform"],
        )
        frame = make_prediction_frame(val, preds, method=method)
        frame.to_csv(out_dir / f"val_predictions_{method}.csv", index=False)
        all_preds.append(frame)

        importance = pd.DataFrame(
            {"feature": features, "importance": model.feature_importances_}
        ).sort_values("importance", ascending=False)
        importance.to_csv(
            out_dir / f"feature_importance_{method}.csv", index=False
        )

        wape = (
            100.0
            * np.abs(frame["prediction"] - frame["units_sold"]).sum()
            / frame["units_sold"].abs().sum()
        )
        validation_summary.append(
            {
                "method": method,
                "target_transform": cfg["target_transform"],
                "features": features,
                "val_wape_pct": float(wape),
            }
        )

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
    best_cfg = experiments[best_method]

    best_config = {
        "best_method": best_method,
        "target_transform": best_cfg["target_transform"],
        "features": best_cfg["features"],
        "params": best_cfg["params"],
        "validation_metrics": overall.iloc[0].to_dict(),
    }
    with open(out_dir / "xgboost_best_config.json", "w", encoding="utf-8") as handle:
        json.dump(_json_ready(best_config), handle, indent=2)

    print("\nXGBoost validation results:")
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
    print(f"\nBest XGBoost method on validation: {best_method}")


if __name__ == "__main__":
    main()