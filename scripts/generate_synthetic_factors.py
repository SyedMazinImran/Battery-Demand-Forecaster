"""Generate 2022-01..2026-11 factor datasets aligned to Dummy_sales_data.xlsx.

Reads:
  - data/synthetic/Dummy_sales_data.xlsx (`Sales data` sheet)
  - battery_data_collectors/data/external/weather_daily.csv
  - battery_data_collectors/data/external/loadshedding_summary.csv
  - battery_data_collectors/data/external/loadshedding_combined.csv
  - battery_data_collectors/data/external/fbr_battery_import_duties.csv
  - battery_data_collectors/data/external/nepra_fca.csv

Writes to data/synthetic/:
  - weather_regional_2022_2026.csv          (real weather mapped to Central/North/South/West)
  - loadshedding_regional_2022_2026_synthetic.csv
  - fbr_segment_duties_2022_2026_synthetic.csv
  - modeling_dataset_2022_2026.csv          (Regular sales joined with all features)

Run from project root:
    python scripts/generate_synthetic_factors.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
MONTHS = pd.period_range("2022-01", "2026-11", freq="M")

# Map Dummy_sales_data.xlsx regions -> weather cities & DISCO utilities
REGION_CITIES = {
    "Central": ["Lahore"],
    "North": ["Islamabad", "Peshawar"],
    "South": ["Karachi"],
    "West": ["Quetta"],
}
REGION_DISCOS = {
    "Central": ["LESCO"],
    "North": ["IESCO", "PESCO"],
    "South": ["K-Electric"],
    "West": ["QESCO"],
}

# Map Dummy_sales_data.xlsx Segment -> FBR PCT code (8-digit/7-digit as stored in CSV)
SEGMENT_PCT = {
    "Automotive": "8507.1010",
    "Motorcycle": "8507.1010",
    "Truck / Tractor": "8507.1020",
    "UPS / Solar": "8507.2000",
}

GRID_SEASON_FACTOR = {
    1: 1.03, 2: 0.90, 3: 0.85, 4: 0.95,
    5: 1.15, 6: 1.25, 7: 1.22, 8: 1.16,
    9: 1.02, 10: 0.88, 11: 0.86, 12: 1.02,
}


def fiscal_year_for_month(period: pd.Period) -> str:
    """Return Pakistan fiscal year label (Jul-Jun), e.g. '2024-25'."""
    start_year = period.year if period.month >= 7 else period.year - 1
    return f"{start_year}-{str((start_year + 1) % 100).zfill(2)}"


def season_label(month: int) -> str:
    if month in (12, 1, 2):
        return "winter"
    if month in (3, 4):
        return "spring"
    if month in (5, 6, 7, 8):
        return "summer"
    return "autumn"


def build_regional_weather(ext_dir: Path) -> pd.DataFrame:
    """Aggregate real weather_daily.csv to 2022-01..2026-11 x 4 sales regions."""
    w = pd.read_csv(ext_dir / "weather_daily.csv")
    w["month"] = pd.to_datetime(w["date"]).dt.to_period("M")
    w = w[w["month"].isin(MONTHS)].copy()
    w["hot_day"] = (w["max_temp"] > 35.0).astype(int)
    w["cold_day"] = (w["min_temp"] < 10.0).astype(int)

    city_mon = w.groupby(["city", "month"]).agg(
        avg_temp_c=("avg_temp", "mean"),
        max_temp_c=("max_temp", "mean"),
        min_temp_c=("min_temp", "mean"),
        rain_mm=("rain_mm", "sum"),
        hot_days_gt_35c=("hot_day", "sum"),
        cold_days_lt_10c=("cold_day", "sum"),
    ).reset_index()

    rows: list[pd.DataFrame] = []
    for region, cities in REGION_CITIES.items():
        sub = city_mon[city_mon["city"].isin(cities)]
        reg = sub.groupby("month", as_index=False).mean(numeric_only=True)
        reg["region"] = region
        rows.append(reg)

    out = pd.concat(rows, ignore_index=True)
    m_num = out["month"].dt.month
    out["year_month"] = out["month"].astype(str)
    out["is_summer"] = m_num.isin([5, 6, 7, 8]).astype(int)
    out["is_winter"] = m_num.isin([12, 1, 2]).astype(int)
    out["season"] = m_num.map(season_label)
    out["month_sin"] = np.sin(2 * np.pi * m_num / 12.0).round(6)
    out["month_cos"] = np.cos(2 * np.pi * m_num / 12.0).round(6)

    num_cols = ["avg_temp_c", "max_temp_c", "min_temp_c", "rain_mm",
                "hot_days_gt_35c", "cold_days_lt_10c"]
    out[num_cols] = out[num_cols].round(2)
    out["is_synthetic"] = False

    cols = [
        "year_month", "region", "avg_temp_c", "max_temp_c", "min_temp_c",
        "rain_mm", "hot_days_gt_35c", "cold_days_lt_10c",
        "is_summer", "is_winter", "season", "month_sin", "month_cos", "is_synthetic",
    ]
    return out[cols].sort_values(["year_month", "region"]).reset_index(drop=True)


def build_regional_loadshedding(ext_dir: Path, weather_reg: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Synthesize 2022-01..2026-11 regional load-shedding anchored to 2026 DISCO data."""
    rng = np.random.default_rng(seed)
    ls_sum = pd.read_csv(ext_dir / "loadshedding_summary.csv").set_index("utility")
    ls_comb = pd.read_csv(ext_dir / "loadshedding_combined.csv")
    disco_means = ls_comb.groupby("utility")["computed_hours"].mean().to_dict()

    w_lookup = weather_reg.set_index(["region", "year_month"])["avg_temp_c"]
    reg_mean_temp = weather_reg.groupby("region")["avg_temp_c"].mean().to_dict()

    rows: list[dict] = []
    for region, discos in REGION_DISCOS.items():
        min_h = float(np.mean([ls_sum.loc[d, "min_hours"] for d in discos]))
        max_h = float(np.mean([ls_sum.loc[d, "max_hours"] for d in discos]))
        raw_mean = float(np.mean([disco_means[d] for d in discos]))
        base_h = max(raw_mean, 0.6 if region == "Central" else 1.0)
        mean_t = reg_mean_temp[region]

        for m in MONTHS:
            ym = str(m)
            temp = float(w_lookup.loc[(region, ym)])
            temp_mult = 1.0 + 0.02 * (temp - mean_t)
            season_mult = GRID_SEASON_FACTOR[m.month]
            noise = rng.normal(0.0, 0.08 * max(base_h, 1.0))

            scheduled = float(np.clip(base_h * season_mult * temp_mult + noise, min_h, max_h))
            extra = abs(rng.normal(0.6, 0.35)) * (1.2 if m.month in (5, 6, 7, 8) else 0.8)
            actual = float(np.clip(scheduled + extra, scheduled, 24.0))

            rows.append({
                "year_month": ym,
                "region": region,
                "discos": "+".join(discos),
                "scheduled_hours_per_day": round(scheduled, 2),
                "actual_outage_hours_per_day": round(actual, 2),
                "is_synthetic": True,
                "data_source": "synthetic_anchored_to_2026_disco_snapshots",
            })

    return pd.DataFrame(rows)


def build_fbr_segment_duties(ext_dir: Path) -> pd.DataFrame:
    """Build 2022-01..2026-11 FBR customs duty table mapped to Dummy_sales_data segments."""
    fbr = pd.read_csv(ext_dir / "fbr_battery_import_duties.csv", dtype={"pct_code": str})
    fy25_26 = fbr[fbr["fiscal_year"] == "2025-26"].set_index("pct_code")["customs_duty_pct"].to_dict()
    fy26_27 = fbr[fbr["fiscal_year"] == "2026-27"].set_index("pct_code")["customs_duty_pct"].to_dict()
    rate_by_fy = {"2025-26": fy25_26, "2026-27": fy26_27}

    rows: list[dict] = []
    for m in MONTHS:
        fy = fiscal_year_for_month(m)
        is_real = fy in rate_by_fy
        rates = rate_by_fy[fy] if is_real else rate_by_fy["2025-26"]
        li_duty = float(rates["8507.6000"])

        for seg, pct in SEGMENT_PCT.items():
            rows.append({
                "year_month": str(m),
                "fiscal_year": fy,
                "segment": seg,
                "pct_code": pct,
                "customs_duty_pct": float(rates[pct]),
                "lithium_ion_duty_pct": li_duty,
                "is_synthetic": not is_real,
                "data_source": "fbr_first_schedule_official" if is_real else "synthetic_backfill_from_fy2025_26",
            })

    return pd.DataFrame(rows)


def build_pama_segment_features(ext_dir: Path) -> pd.DataFrame:
    """Map real PAMA vehicle production & sales to battery sales segments."""
    pama_path = ext_dir / "pama_monthly_production_sales.csv"
    if not pama_path.exists():
        raise FileNotFoundError(f"Missing {pama_path}. Run scripts/collect_pama_real.py first.")

    pama = pd.read_csv(pama_path)
    cat_to_seg = {
        "passenger_cars": "Automotive",
        "jeeps_pickups": "Automotive",
        "two_three_wheelers": "Motorcycle",
        "trucks": "Truck / Tractor",
        "buses": "Truck / Tractor",
        "farm_tractors": "Truck / Tractor",
    }
    pama["segment"] = pama["category"].map(cat_to_seg)
    seg_df = (
        pama.dropna(subset=["segment"])
        .groupby(["year_month", "segment"], as_index=False)[["production_units", "sales_units"]]
        .sum()
        .rename(columns={"production_units": "pama_prod_units", "sales_units": "pama_sales_units"})
        .sort_values(["segment", "year_month"])
    )

    grp = seg_df.groupby("segment")
    seg_df["pama_prod_lag_1"] = grp["pama_prod_units"].shift(1)
    seg_df["pama_sales_lag_1"] = grp["pama_sales_units"].shift(1)
    seg_df["pama_prod_rolling_3m_lag_1"] = grp["pama_prod_units"].transform(
        lambda s: s.shift(1).rolling(3, min_periods=1).mean().round(1)
    )
    seg_df["pama_sales_lag_12"] = grp["pama_sales_units"].shift(12)

    tractors = (
        pama[pama["category"] == "farm_tractors"][["year_month", "production_units"]]
        .sort_values("year_month")
    )
    tractors["pama_tractors_lag_1"] = tractors["production_units"].shift(1)
    tractors["segment"] = "Truck / Tractor"
    seg_df = seg_df.merge(
        tractors[["year_month", "segment", "pama_tractors_lag_1"]],
        on=["year_month", "segment"],
        how="left",
    )
    return seg_df[[
        "year_month", "segment", "pama_prod_lag_1", "pama_sales_lag_1",
        "pama_prod_rolling_3m_lag_1", "pama_sales_lag_12", "pama_tractors_lag_1",
    ]]


def build_modeling_table(
    sales_path: Path,
    ext_dir: Path,
    weather_reg: pd.DataFrame,
    ls_reg: pd.DataFrame,
    fbr_seg: pd.DataFrame,
) -> pd.DataFrame:
    """Join Regular sales from Dummy_sales_data.xlsx with all regional/segment factors."""
    sales = pd.read_excel(sales_path, sheet_name="Sales data")
    sales = sales[sales["Order type"] == "Regular"].copy()
    sales = sales.rename(columns={
        "Month (YYYY-MM)": "year_month",
        "Channel": "channel",
        "Segment": "segment",
        "Region": "region",
        "Units sold": "units_sold",
        "Sales value (PKR)": "sales_value_pkr",
    })

    # Real NEPRA FCA by billed month (available 2024-01..2026-12; NaN for 2022-2023)
    fca = pd.read_csv(ext_dir / "nepra_fca.csv")
    fca_m = (
        fca.groupby("billed_in_iso", as_index=False)["fca_rs_per_kwh"]
        .mean()
        .rename(columns={"billed_in_iso": "year_month"})
    )
    pama_seg = build_pama_segment_features(ext_dir)

    df = (
        sales[["year_month", "region", "channel", "segment", "units_sold", "sales_value_pkr"]]
        .merge(weather_reg.drop(columns=["is_synthetic"]), on=["year_month", "region"], how="left")
        .merge(ls_reg[["year_month", "region", "scheduled_hours_per_day", "actual_outage_hours_per_day"]],
               on=["year_month", "region"], how="left")
        .merge(fbr_seg[["year_month", "segment", "customs_duty_pct"]],
               on=["year_month", "segment"], how="left")
        .merge(fca_m, on="year_month", how="left")
        .merge(pama_seg, on=["year_month", "segment"], how="left")
    )

    # Export channel is driven by foreign demand, not domestic grid outages, FCA, or domestic PAMA
    is_export = df["channel"] == "Export"
    domestic_cols = [
        "scheduled_hours_per_day", "actual_outage_hours_per_day", "fca_rs_per_kwh",
        "pama_prod_lag_1", "pama_sales_lag_1", "pama_prod_rolling_3m_lag_1",
        "pama_sales_lag_12", "pama_tractors_lag_1",
    ]
    df.loc[is_export, domestic_cols] = np.nan

    # Pakistan agricultural harvest calendar flags (Rabi wheat: Apr-May, Kharif: Oct-Nov)
    month_num = df["year_month"].str[-2:].astype(int)
    df["is_rabi_harvest"] = month_num.isin([4, 5]).astype(int)
    df["is_kharif_harvest"] = month_num.isin([10, 11]).astype(int)

    df = df.sort_values(["region", "channel", "segment", "year_month"]).reset_index(drop=True)
    grp = df.groupby(["region", "channel", "segment"])["units_sold"]
    df["units_lag_1"] = grp.shift(1)
    df["units_lag_12"] = grp.shift(12)
    return df


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ext-dir", type=Path, default=root / "battery_data_collectors" / "data" / "external")
    parser.add_argument("--sales-xlsx", type=Path, default=root / "battery_data_collectors" / "data" / "synthetic" / "Dummy_sales_data.xlsx")
    parser.add_argument("--out-dir", type=Path, default=root / "battery_data_collectors" / "data" / "synthetic")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    weather_reg = build_regional_weather(args.ext_dir)
    ls_reg = build_regional_loadshedding(args.ext_dir, weather_reg, args.seed)
    fbr_seg = build_fbr_segment_duties(args.ext_dir)
    model_df = build_modeling_table(args.sales_xlsx, args.ext_dir, weather_reg, ls_reg, fbr_seg)

    weather_out = args.out_dir / "weather_regional_2022_2026.csv"
    ls_out = args.out_dir / "loadshedding_regional_2022_2026_synthetic.csv"
    fbr_out = args.out_dir / "fbr_segment_duties_2022_2026_synthetic.csv"
    model_out = args.out_dir / "modeling_dataset_2022_2026.csv"

    weather_reg.to_csv(weather_out, index=False)
    ls_reg.to_csv(ls_out, index=False)
    fbr_seg.to_csv(fbr_out, index=False)
    model_df.to_csv(model_out, index=False)

    print(f"Weather regional:      {len(weather_reg):,} rows -> {weather_out}")
    print(f"Load-shedding reg:     {len(ls_reg):,} rows -> {ls_out}")
    print(f"FBR segment duties:    {len(fbr_seg):,} rows -> {fbr_out}")
    print(f"Modeling dataset:      {len(model_df):,} rows ({model_df['year_month'].min()}..{model_df['year_month'].max()}) -> {model_out}")


if __name__ == "__main__":
    main()
