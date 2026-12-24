from __future__ import annotations

import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from forecasting.data import DERIVED_DIR, RAW_CSV, SERIES_COLS, load_modeling_dataset  # noqa: E402
from forecasting.factor.xgb_direct import fit_xgb, predict_xgb  # noqa: E402
from forecasting.features import add_derived_month_columns  # noqa: E402
from forecasting.production import (  # noqa: E402
    PRODUCTION_DIR,
    PRODUCTION_ORIGIN,
    PRODUCTION_SCENARIO_ID,
    PRODUCTION_TARGET_END,
    PRODUCTION_TARGET_START,
    build_production_future_features,
    build_production_refit_table,
    build_production_scenario_table,
    production_target_periods,
)
from forecasting.trend.sarimax_model import (  # noqa: E402
    fit_sarimax,
    forecast_result,
    future_exog,
    seasonal_naive_values,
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
    if isinstance(value, (pd.Period,)):
        return str(value)
    return value


def _write_json(path: Path, payload: dict) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(_json_ready(payload), handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def main() -> None:
    out_dir = PRODUCTION_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    exp_dir = DERIVED_DIR / "experiments"
    with open(exp_dir / "sarimax" / "sarimax_best_config.json", encoding="utf-8") as handle:
        sar_cfg = json.load(handle)
    with open(exp_dir / "xgboost" / "xgboost_best_config.json", encoding="utf-8") as handle:
        xgb_cfg = json.load(handle)
    with open(exp_dir / "ensemble_config.json", encoding="utf-8") as handle:
        ens_cfg = json.load(handle)

    if ens_cfg.get("selected_model") != "ensemble":
        raise AssertionError(
            f"Production runner expects the frozen ensemble; got {ens_cfg.get('selected_model')}"
        )
    weight_sarimax = float(ens_cfg["weight_sarimax"])
    weight_xgboost = float(ens_cfg["weight_xgboost"])
    if not np.isclose(weight_sarimax + weight_xgboost, 1.0):
        raise AssertionError("Frozen ensemble weights must sum to 1")

    df, report = load_modeling_dataset(RAW_CSV, validate=True, verify_pama_source=True)
    derived = add_derived_month_columns(df)
    if str(derived["period"].max()) != "2026-11":
        raise AssertionError(f"Unexpected last observed month: {derived['period'].max()}")

    target_periods = production_target_periods()
    target_strs = [str(p) for p in target_periods]

    # Build and save the separate production artifacts.
    scenarios = build_production_scenario_table(derived)
    scenarios.to_csv(out_dir / "scenario_exog_production.csv", index=False)

    refit = build_production_refit_table(derived)
    refit.to_csv(out_dir / "direct_horizon_refit_full.csv", index=False)

    future = build_production_future_features(derived)
    future.to_csv(out_dir / "direct_horizon_future.csv", index=False)

    history = derived.sort_values([*SERIES_COLS, "year_month"]).reset_index(drop=True)

    # 1) Refit the frozen SARIMAX specification on full history (59 months).
    sar_pred_by_key: dict[tuple[str, str, str, str], float] = {}
    fit_log: dict[str, dict] = {}
    fallback_series: list[str] = []

    for key, hist_series in history.groupby(SERIES_COLS, sort=True):
        region, channel, segment = key
        key_str = "|".join(key)
        cfg = sar_cfg["series"].get(key_str)
        if cfg is None:
            raise AssertionError(f"Missing frozen SARIMAX config for series {key}")

        target_df = (
            future[
                (future["region"] == region)
                & (future["channel"] == channel)
                & (future["segment"] == segment)
            ]
            .sort_values("horizon")
            .reset_index(drop=True)
        )
        if list(target_df["year_month"]) != target_strs:
            raise AssertionError(f"Production target months mismatch for series {key}")

        fallback = bool(cfg.get("fallback", False))
        reason = "validation_fallback" if fallback else None
        converged = False
        warnings_count = None
        preds = None

        if not fallback:
            try:
                order = tuple(cfg["order"])
                seasonal_order = tuple(cfg["seasonal_order"])
                result, converged, ws = fit_sarimax(
                    hist_series,
                    exog_cols=sar_cfg["exog"],
                    order=order,
                    seasonal_order=seasonal_order,
                    target_transform=sar_cfg["target_transform"],
                    maxiter=100,
                    enforce_invertibility=True,
                )
                warnings_count = len(ws)
                if not converged:
                    raise RuntimeError("production refit did not converge")
                fx = future_exog(
                    scenarios,
                    scenario_id=PRODUCTION_SCENARIO_ID,
                    region=region,
                    exog_cols=sar_cfg["exog"],
                    target_months=target_periods,
                )
                preds = forecast_result(
                    result,
                    target_months=target_periods,
                    scenario_exog=fx,
                    target_transform=sar_cfg["target_transform"],
                )
            except Exception as exc:
                fallback = True
                reason = f"production_refit_failed: {exc}"

        if fallback:
            fallback_series.append(key_str)
            converged = False
            preds = seasonal_naive_values(target_df, history)

        if len(preds) != len(target_df) or not np.isfinite(preds).all():
            raise AssertionError(f"Invalid SARIMAX production predictions for series {key}")

        fit_log[key_str] = {
            "fallback": fallback,
            "reason": reason,
            "order": cfg.get("order"),
            "seasonal_order": cfg.get("seasonal_order"),
            "converged": bool(converged),
            "warnings_count": warnings_count,
        }
        for row, pred in zip(target_df.itertuples(index=False), preds):
            sar_pred_by_key[(row.year_month, row.region, row.channel, row.segment)] = float(pred)

    _write_json(out_dir / "sarimax_production_fit_log.json", fit_log)

    # 2) Retrain the frozen XGBoost specification on the full refit table.
    features = xgb_cfg["features"]
    missing = [
        col
        for col in features
        if col not in refit.columns or col not in future.columns
    ]
    if missing:
        raise AssertionError(f"Missing frozen XGBoost features for production: {missing}")

    model = fit_xgb(
        refit,
        features=features,
        target_transform=xgb_cfg["target_transform"],
        params=xgb_cfg["params"],
    )
    xgb_preds = predict_xgb(
        model,
        train_df=refit,
        eval_df=future,
        features=features,
        target_transform=xgb_cfg["target_transform"],
    )
    if len(xgb_preds) != len(future) or not np.isfinite(xgb_preds).all():
        raise AssertionError("Invalid XGBoost production predictions")

    importance = pd.DataFrame(
        {"feature": features, "importance": model.feature_importances_}
    ).sort_values("importance", ascending=False)
    importance.to_csv(out_dir / "xgboost_production_feature_importance.csv", index=False)

    # 3) Assemble the frozen ensemble forecast and a seasonal-naive benchmark.
    seasonal_naive_preds = seasonal_naive_values(future, history)

    forecast = future[
        ["origin_month", "year_month", "horizon", *SERIES_COLS]
    ].copy()
    keys = list(
        zip(
            forecast["year_month"],
            forecast["region"],
            forecast["channel"],
            forecast["segment"],
        )
    )
    forecast["prediction_sarimax"] = [sar_pred_by_key[k] for k in keys]
    forecast["prediction_xgboost"] = np.asarray(xgb_preds, dtype=float)
    forecast["prediction_ensemble"] = (
        weight_sarimax * forecast["prediction_sarimax"]
        + weight_xgboost * forecast["prediction_xgboost"]
    )
    forecast["prediction_seasonal_naive"] = np.asarray(seasonal_naive_preds, dtype=float)

    pred_cols = [
        "prediction_ensemble",
        "prediction_sarimax",
        "prediction_xgboost",
        "prediction_seasonal_naive",
    ]
    forecast.to_csv(out_dir / "production_forecasts.csv", index=False)

    monthly = (
        forecast.groupby(["year_month", "horizon"], as_index=False)[pred_cols]
        .sum()
        .rename(
            columns={
                "prediction_ensemble": "ensemble_total",
                "prediction_sarimax": "sarimax_total",
                "prediction_xgboost": "xgboost_total",
                "prediction_seasonal_naive": "seasonal_naive_total",
            }
        )
        .sort_values(["year_month", "horizon"])
        .reset_index(drop=True)
    )
    monthly.to_csv(out_dir / "production_forecast_monthly_summary.csv", index=False)

    series_summary = (
        forecast.groupby(SERIES_COLS, as_index=False)[pred_cols]
        .sum()
        .rename(
            columns={
                "prediction_ensemble": "ensemble_total_12m",
                "prediction_sarimax": "sarimax_total_12m",
                "prediction_xgboost": "xgboost_total_12m",
                "prediction_seasonal_naive": "seasonal_naive_total_12m",
            }
        )
        .sort_values(["ensemble_total_12m"], ascending=False)
        .reset_index(drop=True)
    )
    series_summary.to_csv(out_dir / "production_forecast_series_summary.csv", index=False)

    order_counts = Counter(
        (tuple(v["order"]), tuple(v["seasonal_order"]))
        for v in fit_log.values()
        if not v["fallback"]
    )
    metadata = {
        "status": "production_forecast_not_evaluation",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "forecast_origin": str(PRODUCTION_ORIGIN),
        "target_start": PRODUCTION_TARGET_START,
        "target_end": PRODUCTION_TARGET_END,
        "horizon_months": len(target_periods),
        "forecast_rows": int(len(forecast)),
        "series": int(forecast.groupby(SERIES_COLS).ngroups),
        "frozen_config": {
            "selected_model": ens_cfg["selected_model"],
            "sarimax_method": ens_cfg["sarimax_method"],
            "xgboost_method": ens_cfg["xgboost_method"],
            "weight_sarimax": weight_sarimax,
            "weight_xgboost": weight_xgboost,
            "sarimax_target_transform": sar_cfg["target_transform"],
            "sarimax_exog": sar_cfg["exog"],
            "sarimax_selected_order_counts": {
                f"{order} x {seasonal}": int(count)
                for (order, seasonal), count in order_counts.items()
            },
            "xgboost_target_transform": xgb_cfg["target_transform"],
            "xgboost_features": features,
            "xgboost_params": xgb_cfg["params"],
        },
        "training_data": {
            "source_sha256": metadata_source_sha(),
            "source_validation_passed": bool(report["checks_passed"]),
            "sarimax_history_start": str(history["year_month"].min()),
            "sarimax_history_end": str(history["year_month"].max()),
            "sarimax_history_months": int(history["year_month"].nunique()),
            "xgboost_refit_rows": int(len(refit)),
            "xgboost_refit_origins": int(refit["origin_month"].nunique()),
            "xgboost_refit_origin_start": str(refit["origin_month"].min()),
            "xgboost_refit_origin_end": str(refit["origin_month"].max()),
            "xgboost_refit_target_end": str(refit["year_month"].max()),
        },
        "scenario": {
            "scenario_id": PRODUCTION_SCENARIO_ID,
            "file": "scenario_exog_production.csv",
            "policy": "Operational as-of-origin assumptions using data <= 2026-11; no realized future values.",
            "weather_and_outage": "Region/calendar climatology computed from data <= origin; Export outages remain NaN.",
            "pama": "Persistence of latest lag-2 PAMA production values known at origin; UPS / Solar and Export remain NaN.",
            "duty": "Customs duty frozen at origin-month rate; scenario only and not a model feature.",
        },
        "sarimax_fit": {
            "maxiter": 100,
            "enforce_stationarity": False,
            "enforce_invertibility": True,
            "numerical_safeguard_reason": "Unconstrained refit on the 59-month history hit non-invertible boundary solutions for most series; invertibility is enforced for production only. Evaluation fits keep their original unconstrained settings.",
            "fallback_series_count": int(len(fallback_series)),
            "fallback_series": fallback_series,
            "fit_log_file": "sarimax_production_fit_log.json",
        },
        "artifacts": {
            "scenario_exog_production.csv": int(len(scenarios)),
            "direct_horizon_refit_full.csv": int(len(refit)),
            "direct_horizon_future.csv": int(len(future)),
            "production_forecasts.csv": int(len(forecast)),
            "production_forecast_monthly_summary.csv": int(len(monthly)),
            "production_forecast_series_summary.csv": int(len(series_summary)),
            "xgboost_production_feature_importance.csv": int(len(importance)),
        },
        "caveats": [
            "This is a production refit for forward use, not an evaluation; it uses 2026 actuals including the test period.",
            "It does not change the frozen 2026 test metrics in data/derived/experiments/final_test/.",
            "The frozen validation-selected ensemble underperformed seasonal_naive on the 2026 test, especially post-duty; seasonal_naive is included here as a benchmark only.",
            "Forecast target range is 2026-12..2027-11 so all frozen 12-month lag features are available from observed history through 2026-11.",
        ],
    }
    _write_json(out_dir / "production_forecast_metadata.json", metadata)

    print("Production forecast (post-evaluation; NOT a test metric)")
    print(
        f"Origin {PRODUCTION_ORIGIN} -> targets {PRODUCTION_TARGET_START}..{PRODUCTION_TARGET_END} "
        f"({len(target_periods)} months, {len(forecast)} rows)"
    )
    print(
        f"Refit table: {len(refit)} rows, origins {refit['origin_month'].min()}..{refit['origin_month'].max()}; "
        f"SARIMAX history: {history['year_month'].nunique()} months"
    )
    print(f"SARIMAX fallback series: {len(fallback_series)} / {len(fit_log)}")
    print("\nMonthly aggregate production forecast:")
    display = monthly[
        ["year_month", "horizon", "ensemble_total", "seasonal_naive_total"]
    ].copy()
    for col in ["ensemble_total", "seasonal_naive_total"]:
        display[col] = display[col].round(1)
    print(display.to_string(index=False))
    print(f"\nWrote production artifacts to {out_dir}")


def metadata_source_sha() -> str:
    from forecasting.data import RAW_CSV, compute_sha256

    return compute_sha256(RAW_CSV)


if __name__ == "__main__":
    main()
