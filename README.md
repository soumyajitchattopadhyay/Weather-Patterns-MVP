# Weather Patterns MVP (Carbon-Aware, MOS-style)

This is a **starter project** for building a weather-pattern prediction system that:
- Ingests forecasts from **Open-Meteo** and historical observations from **Meteostat**
- Trains a **Model Output Statistics (MOS)** style learning layer (e.g., XGBoost) to *bias-correct* NWP forecasts
- Exposes a minimal **FastAPI** endpoint for predictions
- Stores data in **Parquet**

## Quick Start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Sample data (Glasgow)
python scripts/ingest_open_meteo.py --lat 55.8642 --lon -4.2518 --hours 168
python scripts/ingest_meteostat.py --lat 55.8642 --lon -4.2518 --start 2024-08-01 --end 2024-08-31

# Train MOS model (temperature, 6h horizon)
python scripts/train_mos.py --target temperature_2m --horizon 6

# Run API
uvicorn api.main:app --reload
```

## Sources
- Open-Meteo (forecasts) — https://open-meteo.com/
- Meteostat (observations) — https://dev.meteostat.net/

> For Windy.com, use their official API/terms later—don’t scrape pages.
