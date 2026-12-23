from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from forecasting.data import DERIVED_DIR, SERIES_COLS  # noqa: E402
from forecasting.evaluation.metrics import compute_metrics  # noqa: E402
from forecasting.trend.sarimax_model import (  # noqa: E402
    fit_sarimax,
    forecast_result,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--region", default="Central")
    parser.add_argument("--channel", default="Dealer")
    parser.add_argument("--segment", default="Automotive")
    args = parser.parse_args()

    train = pd.read_csv(DERIVED_DIR / "train_features.csv")
    val = pd.read_csv(DERIVED_DIR / "val_features.csv")

    def filter_series(df: pd.DataFrame) -> pd.DataFrame:
        mask = (
            (df["region"] == args.region)
            & (df["channel"] == args.channel)
            & (df["segment"] == args.segment)
        )
        return df.loc[mask].sort_values("year_month").reset_index(drop=True)

    tr = filter_series(train)
    va = filter_series(val)

    result, converged, warnings = fit_sarimax(
        tr,
        exog_cols=[],
        order=(1, 1, 1),
        seasonal_order=(0, 1, 1, 12),
        target_transform="raw",
    )
    target_months = list(pd.PeriodIndex(va["year_month"], freq="M"))
    preds = forecast_result(
        result,
        target_months=target_months,
        scenario_exog=None,
        target_transform="raw",
    )

    out = va[["year_month", *SERIES_COLS, "units_sold"]].copy()
    out["horizon"] = range(1, len(out) + 1)
    out["prediction"] = preds
    metrics = compute_metrics(out)

    out_dir = DERIVED_DIR / "experiments" / "sarimax"
    out_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_dir / "pilot_sarimax_predictions.csv", index=False)
    with open(out_dir / "pilot_sarimax_metrics.json", "w", encoding="utf-8") as handle:
        json.dump(
            {
                "region": args.region,
                "channel": args.channel,
                "segment": args.segment,
                "order": [1, 1, 1],
                "seasonal_order": [0, 1, 1, 12],
                "converged": converged,
                "warnings_count": len(warnings),
                "metrics": metrics,
            },
            handle,
            indent=2,
        )

    print(f"Converged: {converged}; warnings: {len(warnings)}")
    print(out[["year_month", "units_sold", "prediction"]].round(1).to_string(index=False))
    print(f"WAPE: {metrics['wape_pct']:.2f}% | MAE: {metrics['mae']:.1f}")


if __name__ == "__main__":
    main()