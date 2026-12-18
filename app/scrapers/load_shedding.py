"""Load-shedding schedule & outage data collector / template generator.

Per Section 4.6 of the architecture, Pakistan DISCOs (LESCO, IESCO, MEPCO,
FESCO, GEPCO, PESCO, HESCO, SEPCO, QESCO, TESCO, and K-Electric) do not
expose a unified public REST API for historical feeder-wise outages.
This module:
1. Generates a standardized CSV template (`data/external/load_shedding_template.csv`)
   for regional monthly/daily scheduled vs. actual outage hours.
2. Validates and normalizes uploaded Excel/CSV load-shedding files into
   `data/processed/load_shedding_monthly.csv`.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

REGION_TO_DISCO = {
    "Karachi": "K-Electric",
    "Lahore": "LESCO",
    "Islamabad": "IESCO",
    "Peshawar": "PESCO",
    "Quetta": "QESCO",
}

REQUIRED_COLUMNS = [
    "year_month",
    "region",
    "disco",
    "scheduled_hours_per_day",
    "actual_outage_hours_per_day",
    "source",
]


def create_load_shedding_template(
    output_path: Path | str = Path("data/external/load_shedding_template.csv"),
) -> Path:
    """Create a starter CSV template with the 5 target regions and DISCO mappings."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        return out

    rows = [
        {
            "year_month": "2026-01",
            "region": region,
            "disco": disco,
            "scheduled_hours_per_day": None,
            "actual_outage_hours_per_day": None,
            "source": "Manual / DISCO Schedule",
        }
        for region, disco in REGION_TO_DISCO.items()
    ]
    pd.DataFrame(rows, columns=REQUIRED_COLUMNS).to_csv(out, index=False)
    logger.info("Created load-shedding template at %s", out)
    return out


def normalize_load_shedding_file(
    input_path: Path | str,
    processed_dir: Path | str = Path("data/processed"),
) -> pd.DataFrame:
    """Validate and normalize a user-supplied CSV/Excel load-shedding file."""
    src = Path(input_path)
    if not src.exists():
        raise FileNotFoundError(f"Load-shedding file not found: {src}")

    if src.suffix.lower() in (".xlsx", ".xls"):
        df = pd.read_excel(src)
    else:
        df = pd.read_csv(src)

    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in {src.name}: {missing}")

    df = df.copy()
    df["year_month"] = pd.to_datetime(df["year_month"]).dt.to_period("M").astype(str)
    df["scheduled_hours_per_day"] = pd.to_numeric(
        df["scheduled_hours_per_day"], errors="coerce"
    )
    df["actual_outage_hours_per_day"] = pd.to_numeric(
        df["actual_outage_hours_per_day"], errors="coerce"
    )

    out_dir = Path(processed_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "load_shedding_monthly.csv"
    df.to_csv(out_csv, index=False)
    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    tpl = create_load_shedding_template()
    print(f"Load-shedding template ready at: {tpl}")
