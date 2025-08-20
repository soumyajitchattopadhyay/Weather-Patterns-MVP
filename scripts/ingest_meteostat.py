# scripts/ingest_meteostat.py
from __future__ import annotations

import argparse
from pathlib import Path
from datetime import datetime
import pandas as pd
from meteostat import Point, Hourly


def ingest(lat: float, lon: float, start: str, end: str, out_path: str):
    """
    Pulls Meteostat blended observations for the exact lat/lon using Point().
    Outputs: time (UTC), temperature_2m_obs
    """
    start_dt = datetime.fromisoformat(start)
    end_dt = datetime.fromisoformat(end)

    loc = Point(lat, lon)

    # Meteostat Hourly; model=False -> station-only data
    df = Hourly(loc, start_dt, end_dt, model=False).fetch()
    if df.empty:
        raise RuntimeError("No Meteostat data returned for the given period/location.")

    # --- Timezone handling (robust to tz-naive/tz-aware) ---
    idx = df.index
    if idx.tz is None:
        # Treat as UTC if tz-naive
        df.index = idx.tz_localize("UTC")
    else:
        df.index = idx.tz_convert("UTC")

    # Normalize schema
    if "temp" not in df.columns:
        raise RuntimeError(f"'temp' column not present in Meteostat frame: {list(df.columns)}")
    df = df.rename(columns={"temp": "temperature_2m_obs"})

    # Keep only what we need, move index to a column
    df["time"] = df.index
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df = df[["time", "temperature_2m_obs"]].copy()

    # Drop bad values if any
    df = df.replace([float("inf"), float("-inf")], pd.NA).dropna(subset=["temperature_2m_obs"])

    # Save
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    print(f"Saved {len(df)} rows to {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lat", type=float, required=True)
    ap.add_argument("--lon", type=float, required=True)
    ap.add_argument("--start", type=str, required=True)  # YYYY-MM-DD
    ap.add_argument("--end", type=str, required=True)    # YYYY-MM-DD
    ap.add_argument("--out", type=str, default="data/raw/meteostat.parquet")
    args = ap.parse_args()

    ingest(args.lat, args.lon, args.start, args.end, args.out)


if __name__ == "__main__":
    main()
