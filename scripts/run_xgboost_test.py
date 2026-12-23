from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from forecasting.data import DERIVED_DIR  # noqa: E402
from forecasting.factor.xgb_direct import (  # noqa: E402
    fit_xgb,
    load_direct,
    make_prediction_frame,
    predict_xgb,
)


def main() -> None:
    exp_dir = DERIVED_DIR / "experiments" / "xgboost"
    with open(exp_dir / "xgboost_best_config.json", encoding="utf-8") as handle:
        config = json.load(handle)

    refit = load_direct("refit")
    test = load_direct("test")

    if pd.PeriodIndex(refit["year_month"], freq="M").max() > pd.Period("2025-12", freq="M"):
        raise AssertionError("Refit table contains target months after 2025-12")

    features = config["features"]
    missing = [c for c in features if c not in refit.columns or c not in test.columns]
    if missing:
        raise AssertionError(f"Missing features for test refit: {missing}")

    model = fit_xgb(
        refit,
        features=features,
        target_transform=config["target_transform"],
        params=config["params"],
    )
    preds = predict_xgb(
        model,
        train_df=refit,
        eval_df=test,
        features=features,
        target_transform=config["target_transform"],
    )
    out = make_prediction_frame(test, preds, method=config["best_method"])
    out.to_csv(exp_dir / "xgb_test_predictions.csv", index=False)

    importance = pd.DataFrame(
        {"feature": features, "importance": model.feature_importances_}
    ).sort_values("importance", ascending=False)
    importance.to_csv(exp_dir / "xgb_test_feature_importance.csv", index=False)

    print(f"Wrote {len(out)} XGBoost test prediction rows")


if __name__ == "__main__":
    main()