from __future__ import annotations
import pandas as pd
from meteostat import Point, Hourly
from datetime import datetime
from pathlib import Path
from src.utils.io import to_parquet

def fetch_meteostat(lat: float, lon: float, start: str, end: str) -> pd.DataFrame:
    start_dt = datetime.fromisoformat(start)
    end_dt = datetime.fromisoformat(end)
    location = Point(lat, lon)
    data = Hourly(location, start_dt, end_dt).fetch()
    data = data.reset_index().rename(columns={"time": "time"})
    data["lat"] = lat
    data["lon"] = lon
    return data

def save(df: pd.DataFrame, path: str | Path):
    to_parquet(df, Path(path))
