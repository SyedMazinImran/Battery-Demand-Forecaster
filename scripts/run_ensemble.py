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
from forecasting.evaluation.backtest import add_subperiod  # noqa: E402
from forecasting.evaluation.metrics import compute_metrics  # noqa: E402


def main() -> None:
    exp_dir = DERIVED_DIR / "experiments"
    sar_dir = exp_dir / "sarimax"
    xgb_dir = exp_dir / "xgboost"

    with open(sar_dir / "sarimax_best_config.json", encoding="utf-8") as handle:
        sar_cfg = json.load(handle)
    with open(xgb_dir / "xgboost_best_config.json", encoding="utf-8") as handle:
        xgb_cfg = json.load(handle)

    sar_all = pd.read_csv(sar_dir / "all_val_predictions.csv")
    xgb_all = pd.read_csv(xgb_dir / "all_val_predictions.csv")

    sar = sar_all[sar_all["method"] == sar_cfg["best_method"]].copy()
    xgb = xgb_all[xgb_all["method"] == xgb_cfg["best_method"]].copy()
    if sar.empty or xgb.empty:
        raise AssertionError("Best-method validation predictions are missing")

    keys = ["origin_month", "year_month", "horizon", "region", "channel", "segment"]
    left = sar[keys + ["units_sold", "prediction"]].rename(
        columns={"prediction": "prediction_sarimax"}
    )
    right = xgb[keys + ["units_sold", "prediction"]].rename(
        columns={"units_sold": "units_sold_xgb", "prediction": "prediction_xgboost"}
    )
    merged = left.merge(
        right,
        on=keys,
        how="outer",
        validate="one_to_one",
        indicator=True,
    )
    if not (merged["_merge"] == "both").all():
        raise AssertionError("SARIMAX and XGBoost validation rows do not align exactly")
    if not np.allclose(merged["units_sold"], merged["units_sold_xgb"]):
        raise AssertionError("Validation actuals differ between SARIMAX and XGBoost frames")

    y = merged["units_sold"].to_numpy(dtype=float)
    sar_wape = 100.0 * np.abs(merged["prediction_sarimax"] - y).sum() / np.abs(y).sum()
    xgb_wape = 100.0 * np.abs(merged["prediction_xgboost"] - y).sum() / np.abs(y).sum()

    grid_rows = []
    best = None
    for weight in np.round(np.linspace(0.0, 1.0, 21), 2):
        pred = (
            weight * merged["prediction_sarimax"]
            + (1.0 - weight) * merged["prediction_xgboost"]
        )
        wape = 100.0 * np.abs(pred - y).sum() / np.abs(y).sum()
        grid_rows.append({"weight_sarimax": float(weight), "wape_pct": float(wape)})
        if best is None or wape < best["wape_pct"]:
            best = {
                "weight_sarimax": float(weight),
                "wape_pct": float(wape),
                "prediction": pred.to_numpy(),
            }

    grid_df = pd.DataFrame(grid_rows)
    grid_df.to_csv(exp_dir / "ensemble_weight_grid.csv", index=False)

    ensemble_frame = merged[keys + ["units_sold"]].copy()
    ensemble_frame["split"] = "val"
    ensemble_frame["method"] = "ensemble"
    ensemble_frame["prediction"] = best["prediction"]
    ensemble_frame = add_subperiod(ensemble_frame)
    ensemble_frame.to_csv(exp_dir / "ensemble_val_predictions.csv", index=False)

    if best["wape_pct"] < min(sar_wape, xgb_wape):
        selected_model = "ensemble"
        weight_sarimax = best["weight_sarimax"]
    elif sar_wape <= xgb_wape:
        selected_model = "sarimax"
        weight_sarimax = None
    else:
        selected_model = "xgboost"
        weight_sarimax = None

    config = {
        "selected_model": selected_model,
        "sarimax_method": sar_cfg["best_method"],
        "xgboost_method": xgb_cfg["best_method"],
        "weight_sarimax": weight_sarimax,
        "weight_xgboost": None if weight_sarimax is None else 1.0 - weight_sarimax,
        "validation_wape": {
            "sarimax": float(sar_wape),
            "xgboost": float(xgb_wape),
            "ensemble_best": float(best["wape_pct"]),
        },
        "ensemble_best_weight_sarimax": best["weight_sarimax"],
    }
    with open(exp_dir / "ensemble_config.json", "w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2)

    print(
        pd.DataFrame(
            [
                {"model": "sarimax", "val_wape_pct": sar_wape},
                {"model": "xgboost", "val_wape_pct": xgb_wape},
                {"model": "ensemble_best_weight", "val_wape_pct": best["wape_pct"]},
            ]
        ).round(2).to_string(index=False)
    )
    print(
        f"\nBest ensemble weight: sarimax={best['weight_sarimax']:.2f}, "
        f"xgboost={1.0 - best['weight_sarimax']:.2f}"
    )
    print(f"Selected model for final test: {selected_model}")


if __name__ == "__main__":
    main()