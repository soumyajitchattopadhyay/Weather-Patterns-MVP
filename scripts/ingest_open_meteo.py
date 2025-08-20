# scripts/ingest_open_meteo.py
import argparse
import pandas as pd
import httpx
from datetime import datetime, date

def fetch_archive(lat: float, lon: float, start: str, end: str) -> pd.DataFrame:
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start,
        "end_date": end,
        "hourly": "temperature_2m",
        "timezone": "UTC",
    }
    with httpx.Client(timeout=30) as c:
        r = c.get(url, params=params)
        r.raise_for_status()
        js = r.json()
    if "hourly" not in js or "time" not in js["hourly"]:
        return pd.DataFrame()
    return pd.DataFrame({
        "time": pd.to_datetime(js["hourly"]["time"], utc=True),
        "temperature_2m": js["hourly"]["temperature_2m"],
    })

def fetch_forecast(lat: float, lon: float, hours: int = 168) -> pd.DataFrame:
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": "temperature_2m",
        "forecast_days": max(1, hours // 24),
        "timezone": "UTC",
    }
    with httpx.Client(timeout=30) as c:
        r = c.get(url, params=params)
        r.raise_for_status()
        js = r.json()
    if "hourly" not in js or "time" not in js["hourly"]:
        return pd.DataFrame()
    return pd.DataFrame({
        "time": pd.to_datetime(js["hourly"]["time"], utc=True),
        "temperature_2m": js["hourly"]["temperature_2m"],
    })

def ingest(lat: float, lon: float, start: str, end: str, out: str):
    today = date.today()
    start_d = datetime.strptime(start, "%Y-%m-%d").date()
    end_d = datetime.strptime(end, "%Y-%m-%d").date()

    frames = []

    # Historical part
    if start_d < today:
        hist_end = min(end_d, today)
        df_hist = fetch_archive(lat, lon, start, hist_end.isoformat())
        frames.append(df_hist)

    # Forecast part
    if end_d >= today:
        # fetch forecast up to end date
        df_fore = fetch_forecast(lat, lon, hours=(end_d - today).days * 24 + 24)
        frames.append(df_fore)

    if not frames:
        raise RuntimeError("No data fetched from Open-Meteo.")

    df = pd.concat(frames).drop_duplicates("time").sort_values("time").reset_index(drop=True)
    df.to_parquet(out, index=False)
    print(f"Saved {len(df)} rows to {out}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lat", type=float, required=True)
    ap.add_argument("--lon", type=float, required=True)
    ap.add_argument("--start", type=str, required=True)
    ap.add_argument("--end", type=str, required=True)
    ap.add_argument("--out", type=str, default="data/raw/open_meteo.parquet")
    args = ap.parse_args()
    ingest(args.lat, args.lon, args.start, args.end, args.out)

if __name__ == "__main__":
    main()
