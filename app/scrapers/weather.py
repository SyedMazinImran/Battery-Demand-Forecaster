"""Historical weather data collector using the Open-Meteo Archive API."""

from __future__ import annotations

import json
import logging
import time
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests

logger = logging.getLogger(__name__)

OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"

PAKISTAN_CITIES: dict[str, dict[str, float]] = {
    "Karachi": {"latitude": 24.86, "longitude": 67.00},
    "Lahore": {"latitude": 31.52, "longitude": 74.35},
    "Islamabad": {"latitude": 33.69, "longitude": 73.04},
    "Peshawar": {"latitude": 34.01, "longitude": 71.58},
    "Quetta": {"latitude": 30.18, "longitude": 66.97},
}

DAILY_VARIABLES = [
    "temperature_2m_mean",
    "temperature_2m_max",
    "temperature_2m_min",
    "precipitation_sum",
    "relative_humidity_2m_mean",
]


def fetch_city_weather(
    city: str,
    latitude: float,
    longitude: float,
    start_date: str,
    end_date: str,
    timeout: int = 30,
    max_retries: int = 3,
) -> dict[str, Any]:
    """Fetch daily historical weather JSON from Open-Meteo for one city."""
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": start_date,
        "end_date": end_date,
        "daily": ",".join(DAILY_VARIABLES),
        "timezone": "Asia/Karachi",
    }

    last_exc: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            resp = requests.get(OPEN_METEO_ARCHIVE_URL, params=params, timeout=timeout)
            resp.raise_for_status()
            payload = resp.json()
            if "daily" not in payload or "time" not in payload["daily"]:
                raise ValueError(f"Unexpected Open-Meteo response schema for {city}: {list(payload.keys())}")
            return payload
        except (requests.RequestException, ValueError) as exc:
            last_exc = exc
            logger.warning("Attempt %d/%d failed for %s: %s", attempt, max_retries, city, exc)
            if attempt < max_retries:
                time.sleep(2**attempt)

    raise RuntimeError(f"Failed to fetch weather data for {city} after {max_retries} attempts") from last_exc


def collect_weather_data(
    start_date: str = "2022-01-01",
    end_date: str | None = None,
    cities: dict[str, dict[str, float]] | None = None,
    raw_dir: Path | str = Path("data/raw/weather"),
    processed_dir: Path | str = Path("data/processed"),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Collect daily weather for Pakistani cities and export daily + monthly CSVs."""
    if end_date is None:
        end_date = date.today().isoformat()

    target_cities = cities or PAKISTAN_CITIES
    raw_path = Path(raw_dir)
    processed_path = Path(processed_dir)
    raw_path.mkdir(parents=True, exist_ok=True)
    processed_path.mkdir(parents=True, exist_ok=True)

    collected_at = datetime.now(timezone.utc).isoformat()
    frames: list[pd.DataFrame] = []
    manifest_records: list[dict[str, Any]] = []

    for city, coords in target_cities.items():
        payload = fetch_city_weather(
            city=city,
            latitude=coords["latitude"],
            longitude=coords["longitude"],
            start_date=start_date,
            end_date=end_date,
        )

        raw_file = raw_path / f"{city.lower()}_{start_date}_{end_date}.json"
        raw_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        daily = payload["daily"]
        df_city = pd.DataFrame(
            {
                "date": pd.to_datetime(daily["time"]),
                "region": city,
                "latitude": coords["latitude"],
                "longitude": coords["longitude"],
                "avg_temp_c": daily.get("temperature_2m_mean"),
                "max_temp_c": daily.get("temperature_2m_max"),
                "min_temp_c": daily.get("temperature_2m_min"),
                "rainfall_mm": daily.get("precipitation_sum"),
                "humidity_pct": daily.get("relative_humidity_2m_mean"),
                "collected_at": collected_at,
            }
        )
        frames.append(df_city)
        manifest_records.append(
            {
                "source": "Open-Meteo Archive API",
                "url": OPEN_METEO_ARCHIVE_URL,
                "region": city,
                "start_date": start_date,
                "end_date": end_date,
                "rows": len(df_city),
                "raw_file": str(raw_file),
                "collected_at": collected_at,
            }
        )

    daily_df = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["region", "date"])
    daily_df = daily_df.sort_values(["region", "date"]).reset_index(drop=True)

    daily_csv = processed_path / "weather_daily.csv"
    daily_df.to_csv(daily_csv, index=False)

    # Monthly aggregation for SARIMAX / XGBoost
    daily_df["year_month"] = daily_df["date"].dt.to_period("M").astype(str)
    monthly_df = (
        daily_df.groupby(["region", "year_month"], as_index=False)
        .agg(
            avg_temp_c=("avg_temp_c", "mean"),
            max_temp_c=("max_temp_c", "max"),
            min_temp_c=("min_temp_c", "min"),
            total_rainfall_mm=("rainfall_mm", "sum"),
            avg_humidity_pct=("humidity_pct", "mean"),
            days_count=("date", "count"),
        )
        .round(2)
    )
    monthly_csv = processed_path / "weather_monthly.csv"
    monthly_df.to_csv(monthly_csv, index=False)

    manifest_file = raw_path / "weather_manifest.json"
    manifest_file.write_text(json.dumps(manifest_records, indent=2), encoding="utf-8")

    return daily_df, monthly_df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    d_df, m_df = collect_weather_data()
    print(f"Collected {len(d_df)} daily rows and {len(m_df)} monthly rows.")
    print(m_df.head(10).to_string(index=False))
