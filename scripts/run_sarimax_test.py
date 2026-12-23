from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from forecasting.data import DERIVED_DIR, ORIGINS, SERIES_COLS  # noqa: E402
from forecasting.evaluation.backtest import add_subperiod  # noqa: E402
from forecasting.trend.sarimax_model import (  # noqa: E402
    fit_sarimax,
    forecast_result,
    future_exog,
    seasonal_naive_values,
)


def main() -> None:
    exp_dir = DERIVED_DIR / "experiments" / "sarimax"
    with open(exp_dir / "sarimax_best_config.json", encoding="utf-8") as handle:
        config = json.load(handle)

    train = pd.read_csv(DERIVED_DIR / "train_features.csv")
    val = pd.read_csv(DERIVED_DIR / "val_features.csv")
    test = pd.read_csv(DERIVED_DIR / "test_features.csv")
    scenarios = pd.read_csv(DERIVED_DIR / "scenario_exog.csv")

    history = pd.concat([train, val], ignore_index=True)

    target_months = [
        pd.Period(m, freq="M") for m in sorted(test["year_month"].unique())
    ]
    target_strs = [str(p) for p in target_months]
    horizon_map = {month: h for h, month in enumerate(target_strs, start=1)}
    origin = ORIGINS["test"]["origin"]

    rows = []
    fit_log = {}
    fallback_count = 0

    for key, hist_series in history.groupby(SERIES_COLS, sort=True):
        region, channel, segment = key
        key_str = "|".join(key)
        cfg = config["series"].get(key_str)
        if cfg is None:
            raise AssertionError(f"Missing SARIMAX config for series {key}")

        test_series = test[
            (test["region"] == region)
            & (test["channel"] == channel)
            & (test["segment"] == segment)
        ].sort_values("year_month").reset_index(drop=True)
        if list(test_series["year_month"]) != target_strs:
            raise AssertionError(f"Test months mismatch for series {key}")

        fallback = bool(cfg.get("fallback", False))
        reason = "validation_fallback" if fallback else None
        preds = None

        if not fallback:
            try:
                order = tuple(cfg["order"])
                seasonal_order = tuple(cfg["seasonal_order"])
                result, converged, ws = fit_sarimax(
                    hist_series,
                    exog_cols=config["exog"],
                    order=order,
                    seasonal_order=seasonal_order,
                    target_transform=config["target_transform"],
                    maxiter=100,
                )
                if not converged:
                    raise RuntimeError("refit did not converge")
                fx = future_exog(
                    scenarios,
                    scenario_id="baseline_test_2026",
                    region=region,
                    exog_cols=config["exog"],
                    target_months=target_months,
                )
                preds = forecast_result(
                    result,
                    target_months=target_months,
                    scenario_exog=fx,
                    target_transform=config["target_transform"],
                )
            except Exception as exc:
                fallback = True
                reason = f"refit_failed: {exc}"

        if fallback:
            fallback_count += 1
            preds = seasonal_naive_values(test_series, history)

        fit_log[key_str] = {
            "fallback": fallback,
            "reason": reason,
            "order": cfg.get("order"),
            "seasonal_order": cfg.get("seasonal_order"),
        }

        for row, pred in zip(test_series.itertuples(index=False), preds):
            rows.append(
                {
                    "split": "test",
                    "origin_month": origin,
                    "year_month": row.year_month,
                    "horizon": horizon_map[row.year_month],
                    "region": region,
                    "channel": channel,
                    "segment": segment,
                    "units_sold": float(row.units_sold),
                    "method": config["best_method"],
                    "prediction": float(pred),
                }
            )

    out = add_subperiod(pd.DataFrame(rows))
    out.to_csv(exp_dir / "sarimax_test_predictions.csv", index=False)
    with open(
        exp_dir / "sarimax_test_fit_log.json", "w", encoding="utf-8"
    ) as handle:
        json.dump(fit_log, handle, indent=2)

    print(
        f"Wrote {len(out)} SARIMAX test prediction rows; "
        f"fallback series: {fallback_count} / {len(fit_log)}"
    )


if __name__ == "__main__":
    main()