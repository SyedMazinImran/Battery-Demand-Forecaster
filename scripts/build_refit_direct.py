from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from forecasting.data import DERIVED_DIR, RAW_CSV, load_modeling_dataset  # noqa: E402
from forecasting.features import (  # noqa: E402
    _build_direct_rows,
    _origin_snapshots,
    _validate_direct_table,
    add_derived_month_columns,
)


def main() -> None:
    df, report = load_modeling_dataset(RAW_CSV, validate=True, verify_pama_source=True)
    derived = add_derived_month_columns(df)
    snapshots = _origin_snapshots(derived)

    months = list(pd.period_range("2022-01", "2026-11", freq="M"))
    target_end = pd.Period("2025-12", freq="M")
    frames = []

    for origin in months:
        if origin < pd.Period("2022-12", freq="M") or origin >= target_end:
            continue
        max_horizon = min(12, (target_end - origin).n)
        targets = [origin + h for h in range(1, max_horizon + 1)]
        frames.append(
            _build_direct_rows(derived, snapshots, origin, targets, "refit")
        )

    refit = pd.concat(frames, ignore_index=True)
    _validate_direct_table(refit, "direct_horizon_refit")

    target_max = pd.PeriodIndex(refit["year_month"], freq="M").max()
    if target_max > target_end:
        raise AssertionError(f"Refit table leaked later targets: {target_max}")

    out_path = DERIVED_DIR / "direct_horizon_refit.csv"
    refit.to_csv(out_path, index=False)
    print(
        f"Wrote {out_path} with {len(refit)} rows, "
        f"origins {refit['origin_month'].min()}..{refit['origin_month'].max()}, "
        f"targets through {target_max}"
    )


if __name__ == "__main__":
    main()