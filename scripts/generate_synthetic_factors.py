"""Generate 2024-2026 monthly FBR customs duty and load-shedding datasets.

Grounded in the real Stage 1 external tables under
`battery_data_collectors/data/external/`:
  - `fbr_battery_import_duties.csv` (real FY2025-26 & FY2026-27 rates)
  - `loadshedding_summary.csv` & `loadshedding_combined.csv` (2026 DISCO snapshots)
  - `weather_daily.csv` (real 2024-01..2026-11 city temperatures)

Run from the project root:
    python scripts/generate_synthetic_factors.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
MONTHS = pd.period_range("2024-01", "2026-12", freq="M")

REGION_TO_DISCO = {
    "Karachi": "K-Electric",
    "Lahore": "LESCO",
    "Islamabad": "IESCO",
    "Peshawar": "PESCO",
    "Quetta": "QESCO",
}

# Seasonal grid-stress multiplier relative to annual baseline (1.0 = neutral)
# Peak summer (May-Aug) raises grid load & outages; mild spring/autumn lowers it.
GRID_SEASON_FACTOR = {
    1: 1.03,
    2: 0.90,
    3: 0.85,
    4: 0.95,
    5: 1.15,
    6: 1.25,
    7: 1.22,
    8: 1.16,
    9: 1.02,
    10: 0.88,
    11: 0.86,
    12: 1.02,
}


def fiscal_year_for_month(period: pd.Period) -> str:
    """Return Pakistan fiscal year label (Jul-Jun), e.g. '2024-25'."""
    start_year = period.year if period.month >= 7 else period.year - 1
    end_short = str((start_year + 1) % 100).zfill(2)
    return f"{start_year}-{end_short}"


def generate_fbr_monthly(ext_dir: Path) -> pd.DataFrame:
    """Build 2024-01..2026-12 monthly FBR customs duty table.

    Preserves real FY2025-26 and FY2026-27 rates verbatim (`is_synthetic=False`)
    and backfills FY2023-24 (2024-01..2024-06) and FY2024-25 (2024-07..2025-06)
    from the FY2025-26 baseline (`is_synthetic=True`).
    """
    fbr_path = ext_dir / "fbr_battery_import_duties.csv"
    fbr = pd.read_csv(fbr_path, dtype={"pct_code": str, "hs_heading": str})

    fy25_26 = fbr[fbr["fiscal_year"] == "2025-26"].copy()
    fy26_27 = fbr[fbr["fiscal_year"] == "2026-27"].copy()
    if fy25_26.empty or fy26_27.empty:
        raise ValueError("Expected both 2025-26 and 2026-27 in fbr_battery_import_duties.csv")

    rate_by_fy = {
        "2025-26": fy25_26.set_index("pct_code")["customs_duty_pct"].to_dict(),
        "2026-27": fy26_27.set_index("pct_code")["customs_duty_pct"].to_dict(),
    }
    meta = fy25_26[["hs_heading", "pct_code", "description"]].drop_duplicates("pct_code")

    rows: list[dict] = []
    for m in MONTHS:
        fy = fiscal_year_for_month(m)
        is_real = fy in rate_by_fy
        rates = rate_by_fy[fy] if is_real else rate_by_fy["2025-26"]
        source = (
            "fbr_first_schedule_official"
            if is_real
            else "synthetic_backfill_from_fy2025_26"
        )
        for _, r in meta.iterrows():
            pct = r["pct_code"]
            rows.append(
                {
                    "year_month": str(m),
                    "fiscal_year": fy,
                    "hs_heading": r["hs_heading"],
                    "pct_code": pct,
                    "description": r["description"],
                    "customs_duty_pct": float(rates[pct]),
                    "is_synthetic": not is_real,
                    "data_source": source,
                }
            )

    return pd.DataFrame(rows)


def generate_loadshedding_monthly(ext_dir: Path, seed: int) -> pd.DataFrame:
    """Build 2024-01..2026-12 monthly regional load-shedding series.

    Anchors each region/DISCO to the observed distribution in
    `loadshedding_summary.csv` and `loadshedding_combined.csv`, modulated by
    real monthly city temperatures from `weather_daily.csv` and seasonal grid stress.
    """
    rng = np.random.default_rng(seed)

    ls_sum = pd.read_csv(ext_dir / "loadshedding_summary.csv").set_index("utility")
    ls_comb = pd.read_csv(ext_dir / "loadshedding_combined.csv")
    means = ls_comb.groupby("utility")["computed_hours"].mean().to_dict()

    weather = pd.read_csv(ext_dir / "weather_daily.csv")
    weather["month"] = pd.to_datetime(weather["date"]).dt.to_period("M")
    w_mon = (
        weather.groupby(["city", "month"])["avg_temp"]
        .mean()
        .unstack("month")
    )
    # Fill 2026-12 using mean of prior Decembers (2024-12, 2025-12) so all 36 months exist
    dec_cols = [c for c in w_mon.columns if c.month == 12]
    dec_2026 = pd.Period("2026-12", freq="M")
    if dec_2026 not in w_mon.columns and dec_cols:
        w_mon[dec_2026] = w_mon[dec_cols].mean(axis=1)

    rows: list[dict] = []
    for region, disco in REGION_TO_DISCO.items():
        summary_row = ls_sum.loc[disco]
        min_h = float(summary_row["min_hours"])
        max_h = float(summary_row["max_hours"])
        # Use observed mean (with small floor for LESCO so summer peaks appear)
        base_h = max(float(means[disco]), 0.6 if disco == "LESCO" else 1.0)
        city_temps = w_mon.loc[region]
        mean_city_temp = float(city_temps[[m for m in MONTHS]].mean())

        for m in MONTHS:
            temp = float(city_temps[m])
            temp_anomaly = temp - mean_city_temp
            season_mult = GRID_SEASON_FACTOR[m.month]

            # Temperature effect: +2% per °C above city mean
            temp_mult = 1.0 + 0.02 * temp_anomaly
            noise = rng.normal(0.0, 0.08 * max(base_h, 1.0))

            scheduled = float(np.clip(base_h * season_mult * temp_mult + noise, min_h, max_h))
            # Actual outages typically exceed scheduled due to feeder tripping/faults
            extra_outage = abs(rng.normal(0.6, 0.35)) * (1.2 if m.month in (5, 6, 7, 8) else 0.8)
            actual = float(np.clip(scheduled + extra_outage, scheduled, 24.0))

            rows.append(
                {
                    "year_month": str(m),
                    "region": region,
                    "disco": disco,
                    "scheduled_hours_per_day": round(scheduled, 2),
                    "actual_outage_hours_per_day": round(actual, 2),
                    "avg_temp_c": round(temp, 2),
                    "is_synthetic": True,
                    "data_source": "synthetic_anchored_to_2026_disco_snapshots",
                }
            )

    return pd.DataFrame(rows)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--ext-dir",
        type=Path,
        default=root / "battery_data_collectors" / "data" / "external",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=root / "data" / "synthetic",
    )
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    fbr_df = generate_fbr_monthly(args.ext_dir)
    fbr_out = args.out_dir / "fbr_battery_import_duties_2024_2026_synthetic.csv"
    fbr_df.to_csv(fbr_out, index=False)

    ls_df = generate_loadshedding_monthly(args.ext_dir, args.seed)
    ls_out = args.out_dir / "loadshedding_monthly_2024_2026_synthetic.csv"
    ls_df.to_csv(ls_out, index=False)

    print("=== FBR Monthly Duties (2024-01 .. 2026-12) ===")
    print(f"Rows: {len(fbr_df):,} | PCT codes: {fbr_df['pct_code'].nunique()} | Months: {fbr_df['year_month'].nunique()}")
    print("Real vs Synthetic rows:\n" + fbr_df["is_synthetic"].value_counts().to_string())
    print(f"Saved: {fbr_out}\n")

    print("=== Load-Shedding Monthly (2024-01 .. 2026-12) ===")
    print(f"Rows: {len(ls_df):,} | Regions: {ls_df['region'].nunique()} | Months: {ls_df['year_month'].nunique()}")
    print(
        ls_df.groupby(["region", "disco"])[["scheduled_hours_per_day", "actual_outage_hours_per_day"]]
        .agg(["min", "mean", "max"])
        .round(2)
        .to_string()
    )
    print(f"\nSaved: {ls_out}")


if __name__ == "__main__":
    main()
