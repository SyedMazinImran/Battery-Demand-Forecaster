"""Unified data collection orchestrator for all external sources."""

from __future__ import annotations

import logging
from typing import Any

from app.scrapers.fbr import collect_fbr_data
from app.scrapers.load_shedding import create_load_shedding_template
from app.scrapers.nepra import collect_nepra_data
from app.scrapers.weather import collect_weather_data

logger = logging.getLogger(__name__)


def run_all_collectors(
    weather_start_date: str = "2022-01-01",
    nepra_max_pdfs: int = 25,
    fbr_max_pdfs: int = 4,
) -> dict[str, Any]:
    """Run all external data collectors and return summary counts."""
    summary: dict[str, Any] = {}

    logger.info("1/4 Collecting historical weather data (Open-Meteo)...")
    daily_weather, monthly_weather = collect_weather_data(start_date=weather_start_date)
    summary["weather_daily_rows"] = len(daily_weather)
    summary["weather_monthly_rows"] = len(monthly_weather)

    logger.info("2/4 Collecting NEPRA tariff/FCA PDFs...")
    nepra_df = collect_nepra_data(max_pdfs=nepra_max_pdfs)
    summary["nepra_documents"] = len(nepra_df)

    logger.info("3/4 Collecting FBR Pakistan Customs Tariff battery duties...")
    fbr_df = collect_fbr_data(max_pdfs=fbr_max_pdfs)
    summary["fbr_tariff_rows"] = len(fbr_df)

    logger.info("4/4 Ensuring load-shedding upload template exists...")
    tpl_path = create_load_shedding_template()
    summary["load_shedding_template"] = str(tpl_path)

    return summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    results = run_all_collectors()
    print("=== Data Collection Summary ===")
    for key, val in results.items():
        print(f"  {key}: {val}")
