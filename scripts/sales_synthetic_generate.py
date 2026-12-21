"""Generate synthetic monthly battery sales from real external-factor CSVs.

Run from the project root:
    python scripts/generate_synthetic_sales.py

All sales figures are invented. The effect sizes below are assumptions, not
estimates of the Pakistani market.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
MONTHS = pd.period_range("2024-01", "2026-11", freq="M")

# ---------------------------------------------------------------- assumptions
# Total units per region per month at the start of the window
REGION_BASE = {"Karachi": 4000, "Lahore": 4200, "Islamabad": 2300,
               "Peshawar": 2000, "Quetta": 1100}
UTILITY = {"Karachi": "KELECTRIC", "Lahore": "LESCO", "Islamabad": "IESCO",
           "Peshawar": "PESCO", "Quetta": "QESCO"}

# share: unit mix | growth: per year | season/heat/fca/shed: demand sensitivity
# price: PKR at 2024-01 | hs: PCT/HS prefix used to look up customs duty
PRODUCTS = {
    "lead_acid_tubular": dict(share=0.45, growth=0.02, season=1.0, heat=0.020,
                              fca=0.020, shed=0.035, price=45_000, hs="850720"),
    "lithium_ion_lfp": dict(share=0.15, growth=0.22, season=0.8, heat=0.015,
                            fca=0.025, shed=0.030, price=180_000, hs="850760"),
    "automotive_starter": dict(share=0.40, growth=0.04, season=0.4, heat=0.008,
                               fca=0.000, shed=0.005, price=16_000, hs="850710"),
}
ONLINE_SHARE_START = 0.16
ONLINE_EXTRA_GROWTH = 0.15            # on top of the category growth
ONLINE_PRICE_FACTOR = 0.98

SEASON = {1: 1.07, 2: 0.92, 3: 0.89, 4: 0.98, 5: 1.17, 6: 1.27,
          7: 1.25, 8: 1.18, 9: 1.02, 10: 0.89, 11: 0.91, 12: 1.06}
PEAK_MONTHS = [5, 6, 7, 8]

PRICE_INFLATION = 0.08                # annual
EASED_INFLATION = 0.05                # lead-acid and automotive from EASING_START
EASING_START = pd.Period("2025-07", freq="M")
DUTY_PASS_THROUGH = 0.5               # share of a duty change that reaches price

SHARED_NOISE, CELL_NOISE = 0.05, 0.11  # lognormal sigmas
STOCKOUT_RATE = 0.075                  # share of peak-summer rows
STOCKOUT_CAP = (0.70, 0.90)            # fraction of demand that could be supplied


# -------------------------------------------------------------------- loading
def read_csv(path: Path, required: list[str], **kwargs) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing input file: {path}")
    df = pd.read_csv(path, **kwargs)
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f"{path.name} is missing columns: {sorted(missing)}")
    return df


def load_weather(data_dir: Path) -> pd.DataFrame:
    df = read_csv(data_dir / "weather_daily.csv",
                  ["date", "city", "avg_temp", "max_temp"])
    df["month"] = pd.to_datetime(df["date"]).dt.to_period("M")
    df = df[df["month"].isin(MONTHS)].drop_duplicates(["date", "city"])
    monthly = df.groupby(["city", "month"]).agg(
        avg_temp=("avg_temp", "mean"), max_temp=("max_temp", "mean"),
        days=("avg_temp", "count"))

    full = pd.MultiIndex.from_product([REGION_BASE, MONTHS], names=["city", "month"])
    monthly = monthly.reindex(full)
    expected = full.get_level_values("month").days_in_month
    short = monthly["days"].fillna(0).to_numpy() < 0.9 * expected.to_numpy()
    if short.any():
        raise ValueError(f"Weather coverage too thin for: {list(full[short][:10])}")
    return monthly[["avg_temp", "max_temp"]]


def to_bool(series: pd.Series) -> pd.Series:
    mapping = {"true": True, "1": True, "1.0": True, "yes": True,
               "false": False, "0": False, "0.0": False, "no": False}
    out = series.astype(str).str.strip().str.lower().map(mapping)
    if out.isna().any():
        bad = series[out.isna()].unique().tolist()
        raise ValueError(f"Unrecognised applies_to_ke values: {bad}")
    return out.astype(bool)


def load_fca(data_dir: Path) -> pd.DataFrame:
    """FCA by billed month. Columns: fca (XWDISCO) and ke_applies."""
    df = read_csv(data_dir / "nepra_fca.csv",
                  ["consumption_month_iso", "billed_in_iso",
                   "fca_rs_per_kwh", "applies_to_ke"])
    df = df.dropna(subset=["billed_in_iso", "fca_rs_per_kwh"]).copy()
    df["month"] = pd.to_datetime(df["billed_in_iso"]).dt.to_period("M")
    df["ke"] = to_bool(df["applies_to_ke"])

    # Repeated rows for one consumption month are averaged. Different consumption
    # months billed together are added, as both would appear on the bill.
    per_pair = df.groupby(["month", "consumption_month_iso"]).agg(
        fca=("fca_rs_per_kwh", "mean"), ke=("ke", "max"))
    billed = per_pair.groupby("month").agg(fca=("fca", "sum"), ke=("ke", "max"))

    full = pd.period_range(min(billed.index.min(), MONTHS[0]),
                           max(billed.index.max(), MONTHS[-1]), freq="M")
    billed = billed.reindex(full).astype(float)
    filled = billed.interpolate(limit_area="inside").loc[MONTHS]
    if filled.isna().any().any():
        gaps = filled.index[filled["fca"].isna()].astype(str).tolist()
        raise ValueError(f"FCA missing at the edge of the window: {gaps}")
    gaps = billed.loc[MONTHS, "fca"].isna()
    if gaps.any():
        print(f"Note: interpolated FCA for billed months {MONTHS[gaps].astype(str).tolist()}")

    # An interpolated month applies to KE only if both neighbours do
    return pd.DataFrame({"fca": filled["fca"], "ke_applies": filled["ke"] >= 1})


def load_shedding(data_dir: Path) -> dict[str, float]:
    df = read_csv(data_dir / "loadshedding_summary.csv", ["utility", "median_hours"])
    key = df["utility"].astype(str).str.upper().str.replace(r"[^A-Z]", "", regex=True)
    hours = df.groupby(key.replace({"KE": "KELECTRIC"}))["median_hours"].mean()
    missing = set(UTILITY.values()) - set(hours.dropna().index)
    if missing:
        raise ValueError(f"No load-shedding hours for: {sorted(missing)}")
    return {region: float(hours[u]) for region, u in UTILITY.items()}


def load_duties(data_dir: Path) -> dict[str, dict[str, float]]:
    """Return {category: {fiscal_year: duty_pct}}."""
    df = read_csv(data_dir / "fbr_battery_import_duties.csv",
                  ["fiscal_year", "pct_code", "customs_duty_pct"],
                  dtype={"pct_code": str, "fiscal_year": str})
    code = df["pct_code"].str.replace(r"\D", "", regex=True)
    out = {}
    for name, spec in PRODUCTS.items():
        rows = df[code.str.startswith(spec["hs"])]
        if rows.empty:
            raise ValueError(f"No duty rows for {name} (HS {spec['hs']}). "
                             f"Codes found: {sorted(df['pct_code'].unique())}")
        out[name] = rows.groupby("fiscal_year")["customs_duty_pct"].mean().to_dict()
        print(f"Customs duty used for {name}: {out[name]}")
    return out


# ----------------------------------------------------------------- generation
def price_path(category: str, duties: dict[str, float]) -> np.ndarray:
    """Monthly offline list price: inflation, easing, then duty changes."""
    eased = category != "lithium_ion_lfp"
    annual = np.where(eased & (MONTHS >= EASING_START), EASED_INFLATION, PRICE_INFLATION)
    steps = (1 + annual) ** (1 / 12)
    steps[0] = 1.0
    price = PRODUCTS[category]["price"] * np.cumprod(steps)

    # Level change at July 2026 if the FY2026-27 rate differs from FY2025-26
    old, new = duties.get("2025-26"), duties.get("2026-27")
    if old is None or new is None:
        raise ValueError(f"Need FY '2025-26' and '2026-27' rows, found {list(duties)}")
    ratio = (100 + new) / (100 + old)
    after = MONTHS >= pd.Period("2026-07", freq="M")
    return price * np.where(after, 1 + DUTY_PASS_THROUGH * (ratio - 1), 1.0)


def build_grid() -> pd.DataFrame:
    idx = pd.MultiIndex.from_product(
        [MONTHS, REGION_BASE, PRODUCTS, ["offline", "online"]],
        names=["month", "region", "product_category", "channel"])
    return idx.to_frame(index=False)


def generate(data_dir: Path, seed: int = SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (sales, drivers). Drivers are kept only for the validation report."""
    rng = np.random.default_rng(seed)
    weather, fca = load_weather(data_dir), load_fca(data_dir)
    shed, duties = load_shedding(data_dir), load_duties(data_dir)

    df = build_grid()
    df = df.join(weather, on=["region", "month"]).join(fca, on="month")
    spec = pd.DataFrame(PRODUCTS).T.loc[df["product_category"]].reset_index(drop=True)
    num = {c: spec[c].to_numpy(dtype=float) for c in
           ["share", "growth", "season", "heat", "fca", "shed"]}

    online = (df["channel"] == "online").to_numpy()
    years = np.array([(m - MONTHS[0]).n for m in df["month"]]) / 12
    month_no = df["month"].dt.month

    # Karachi gets the XWDISCO FCA only when the file says it applies to KE
    neutral = (df["region"] == "Karachi") & ~df["ke_applies"]
    df["fca_effective"] = df["fca"].mask(neutral, 0.0)

    season = month_no.map(SEASON).to_numpy() ** num["season"]
    winter_car = np.where((df["product_category"] == "automotive_starter")
                          & month_no.isin([12, 1]), 1.08, 1.0)
    heat = 1 + num["heat"] * np.clip(df["avg_temp"] - 30, 0, None)
    tariff = 1 + num["fca"] * np.clip(df["fca_effective"], -5, 5)
    outage = 1 + num["shed"] * np.clip(df["region"].map(shed), 0, 12)

    mean = (df["region"].map(REGION_BASE) * num["share"]
            * np.where(online, ONLINE_SHARE_START, 1 - ONLINE_SHARE_START)
            * (1 + num["growth"]) ** years
            * np.where(online, (1 + ONLINE_EXTRA_GROWTH) ** years, 1.0)
            * season * winter_car * heat * tariff * outage)

    # Noise: a shock shared by each region-month plus one per row
    group = df.groupby(["month", "region"], sort=False).ngroup().to_numpy()
    shared = rng.normal(0, SHARED_NOISE, group.max() + 1)[group]
    log_noise = shared + rng.normal(0, CELL_NOISE, len(df))
    demand = mean * np.exp(log_noise - (SHARED_NOISE**2 + CELL_NOISE**2) / 2)

    # Stockouts: supply falls short of demand in a sample of peak-summer rows
    peak = np.flatnonzero(month_no.isin(PEAK_MONTHS))
    hit = rng.choice(peak, size=round(STOCKOUT_RATE * len(peak)), replace=False)
    df["is_stockout"] = False
    df.loc[hit, "is_stockout"] = True
    supply = np.ones(len(df))
    supply[hit] = rng.uniform(*STOCKOUT_CAP, len(hit))

    df["quantity_sold"] = np.floor(demand * supply).astype(int)

    prices = {c: pd.Series(price_path(c, duties[c]), index=MONTHS) for c in PRODUCTS}
    base_price = np.array([prices[c][m] for c, m in
                           zip(df["product_category"], df["month"])])
    jitter = rng.normal(1, 0.01, len(df))
    factor = np.where(online, ONLINE_PRICE_FACTOR, 1.0)
    df["unit_price_pkr"] = (np.round(base_price * factor * jitter / 50) * 50).astype(int)
    df["revenue_pkr"] = df["quantity_sold"] * df["unit_price_pkr"]
    df["returns_units"] = np.rint(
        df["quantity_sold"] * rng.uniform(0.01, 0.03, len(df))).astype(int)
    df["is_synthetic"] = True
    df["year_month"] = df["month"].astype(str)

    columns = ["year_month", "region", "product_category", "channel",
               "quantity_sold", "unit_price_pkr", "revenue_pkr",
               "returns_units", "is_stockout", "is_synthetic"]
    return df[columns], df[["avg_temp", "fca_effective"]]


# ----------------------------------------------------------------- validation
def validate(sales: pd.DataFrame) -> None:
    keys = ["year_month", "region", "product_category", "channel"]
    expected = len(MONTHS) * len(REGION_BASE) * len(PRODUCTS) * 2
    assert len(sales) == expected, "unexpected row count"
    assert not sales.duplicated(keys).any(), "duplicate grain"
    assert not sales.isna().any().any(), "missing values"
    assert (sales["quantity_sold"] >= 0).all(), "negative quantity"
    assert (sales["returns_units"] <= sales["quantity_sold"]).all(), "returns > sales"
    assert (sales["revenue_pkr"]
            == sales["quantity_sold"] * sales["unit_price_pkr"]).all(), "bad revenue"


def report(sales: pd.DataFrame, drivers: pd.DataFrame) -> None:
    print("\n=== Synthetic sales summary ===")
    print(f"Rows: {len(sales):,}")
    print(f"Range: {sales['year_month'].min()} to {sales['year_month'].max()}")
    for col in ["region", "channel", "product_category"]:
        print(f"\nUnits by {col}:")
        print(sales.groupby(col)["quantity_sold"].sum()
              .sort_values(ascending=False).to_string())

    year = sales["year_month"].str[:4]
    print("\nUnits by year and channel (2026 has 11 months):")
    print(sales.groupby([year, "channel"])["quantity_sold"].sum().unstack().to_string())
    online = sales.loc[sales["channel"] == "online", "quantity_sold"].sum()
    print(f"Online share: {online / sales['quantity_sold'].sum():.1%}")
    print(f"Returns rate: {sales['returns_units'].sum() / sales['quantity_sold'].sum():.2%}")

    peak = sales["year_month"].str[-2:].astype(int).isin(PEAK_MONTHS)
    n = int(sales["is_stockout"].sum())
    print(f"Stockout rows: {n} ({n / peak.sum():.1%} of peak-summer rows)")

    # Compare within each series so region/product size does not swamp the signal
    data = sales[["region", "product_category", "channel"]].join(drivers)
    data["log_qty"] = np.log1p(sales["quantity_sold"])
    series = ["region", "product_category", "channel"]
    cal = data.assign(cal=sales["year_month"].str[-2:])

    def corr(frame: pd.DataFrame, by: list[str], col: str) -> float:
        g = frame.groupby(by)
        return (frame[col] - g[col].transform("mean")).corr(
            frame["log_qty"] - g["log_qty"].transform("mean"))

    print("\nCorrelation with log(units):")
    print(f"  avg_temp, within series:                 {corr(data, series, 'avg_temp'):+.2f}")
    print(f"  FCA, within series:                      {corr(data, series, 'fca_effective'):+.2f}")
    print(f"  FCA, within series and calendar month:   {corr(cal, series + ['cal'], 'fca_effective'):+.2f}")


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path,
                        default=root / "battery_data_collectors" / "data" / "external")
    parser.add_argument("--out", type=Path,
                        default=root / "data" / "synthetic" / "sales_monthly_synthetic.csv")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    sales, drivers = generate(args.data_dir, args.seed)
    validate(sales)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sales.to_csv(args.out, index=False)
    report(sales, drivers)
    print(f"\nSaved: {args.out}")


if __name__ == "__main__":
    main()