"""Daily weather from Open-Meteo, cross-checked against NASA POWER.

Open-Meteo's free API is for NON-COMMERCIAL use only (CC BY 4.0, attribution needed).
A company deployment needs a paid plan.
"""
import time

import pandas as pd

from .common import OUT, fetch, save_raw, write_csv

CITIES = {"Karachi": (24.86, 67.00), "Lahore": (31.52, 74.35), "Islamabad": (33.69, 73.04),
          "Peshawar": (34.01, 71.58), "Quetta": (30.18, 66.97)}
START, END = "2022-01-01", "2026-11-30"


def open_meteo(city, lat, lon):
    r = fetch("https://archive-api.open-meteo.com/v1/archive", {
        "latitude": lat, "longitude": lon, "start_date": START, "end_date": END,
        "daily": "temperature_2m_mean,temperature_2m_max,temperature_2m_min,precipitation_sum",
        "timezone": "Asia/Karachi"})
    save_raw(f"openmeteo_{city}.json", r)
    d = r.json()["daily"]
    return pd.DataFrame({"date": pd.to_datetime(d["time"]), "city": city,
                         "avg_temp": d["temperature_2m_mean"], "max_temp": d["temperature_2m_max"],
                         "min_temp": d["temperature_2m_min"], "rain_mm": d["precipitation_sum"]})


def nasa_power(city, lat, lon):
    r = fetch("https://power.larc.nasa.gov/api/temporal/daily/point", {
        "parameters": "T2M", "community": "RE", "latitude": lat, "longitude": lon,
        "start": START.replace("-", ""), "end": END.replace("-", ""), "format": "JSON"})
    save_raw(f"nasapower_{city}.json", r)
    s = pd.Series(r.json()["properties"]["parameter"]["T2M"], dtype=float)
    s.index = pd.to_datetime(s.index, format="%Y%m%d")
    return s[s > -900]  # -999 means missing


def main():
    daily, checks = [], []
    for city, (lat, lon) in CITIES.items():
        df = open_meteo(city, lat, lon)
        daily.append(df)
        a = df.set_index("date")["avg_temp"].astype(float)
        both = pd.concat([a, nasa_power(city, lat, lon)], axis=1, keys=["om", "nasa"]).dropna()
        for month, g in both.groupby(both.index.to_period("M")):
            diff = g["om"].mean() - g["nasa"].mean()
            checks.append({"city": city, "month": str(month), "open_meteo": round(g["om"].mean(), 2),
                           "nasa_power": round(g["nasa"].mean(), 2), "diff_c": round(diff, 2),
                           "flag": "REVIEW" if abs(diff) > 2 else "ok"})
        time.sleep(1)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.concat(daily).to_csv(OUT / "weather_daily.csv", index=False)
    write_csv("weather_crosscheck.csv", checks)


if __name__ == "__main__":
    main()
