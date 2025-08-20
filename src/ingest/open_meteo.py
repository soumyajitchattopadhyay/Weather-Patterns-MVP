from __future__ import annotations
import httpx, pandas as pd
from pathlib import Path
from src.utils.io import to_parquet

BASE_URL = "https://api.open-meteo.com/v1/forecast"

def fetch_open_meteo(lat: float, lon: float, hours: int = 168) -> pd.DataFrame:
    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": ",".join(["temperature_2m","wind_speed_10m","wind_direction_10m","relative_humidity_2m","precipitation","surface_pressure"]),
        "forecast_days": max(1, hours // 24),
        "timezone": "UTC",
    }
    with httpx.Client(timeout=30) as c:
        r = c.get(BASE_URL, params=params)
        r.raise_for_status()
        js = r.json()
    times = js["hourly"]["time"]
    df = pd.DataFrame({"time": pd.to_datetime(times, utc=True)})
    for k, v in js["hourly"].items():
        if k == "time":
            continue
        df[k] = v
    df["lat"] = lat
    df["lon"] = lon
    return df

def save(df: pd.DataFrame, path: str | Path):
    to_parquet(df, Path(path))
