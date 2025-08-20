from fastapi import FastAPI, Query, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi import HTTPException

from pydantic import BaseModel
from typing import List, Optional
import re
from meteostat import Stations

import pandas as pd
import math
from datetime import datetime, timezone, date
from xgboost import XGBRegressor
import os, httpx

app = FastAPI(title="Weather MOS API")

# ---- Templates & static ----
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TEMPLATES_DIR = os.path.join(os.path.dirname(BASE_DIR), "templates")
STATIC_DIR = os.path.join(os.path.dirname(BASE_DIR), "static")
os.makedirs(TEMPLATES_DIR, exist_ok=True)
os.makedirs(STATIC_DIR, exist_ok=True)

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
templates = Jinja2Templates(directory=TEMPLATES_DIR)

# Match training output (JSON) to avoid UBJSON warning
MODEL_PATH = os.getenv("MODEL_PATH", "data/processed/mos_model.json")

# ---------- Models ----------
class PredictRequest(BaseModel):
    time: str
    temperature_2m: float
    hour: Optional[int] = None
    dayofyear: Optional[int] = None
    weekday: Optional[int] = None

class PredictResponse(BaseModel):
    prediction: float  # corrected temperature (forecast + residual)

class LatestItem(BaseModel):
    time: str
    temperature_2m_forecast: float
    temperature_2m_corrected: float

class LatestResponse(BaseModel):
    lat: float
    lon: float
    items: List[LatestItem]

class ResolveRequest(BaseModel):
    country: str          # "GB", "IN", etc.
    code: str             # postcode / PIN entered by user

class ResolveResponse(BaseModel):
    country: str
    code_normalized: str
    lat: float
    lon: float
    label: Optional[str] = None

class StationInfo(BaseModel):
    id: Optional[str]
    name: Optional[str]
    distance_km: Optional[float]
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    elevation_m: Optional[float] = None
    country: Optional[str] = None
    region: Optional[str] = None
    active: Optional[bool] = None
    first_year: Optional[int] = None
    last_year: Optional[int] = None

class StationsResponse(BaseModel):
    blended_summary: str
    nearest: Optional[StationInfo]
    count_within_radius: int
    stations: List[StationInfo]

# ---------- Utilities ----------
_model: Optional[XGBRegressor] = None
def load_model():
    global _model
    if _model is None:
        m = XGBRegressor()
        m.load_model(MODEL_PATH)
        _model = m
    return _model

def time_features(ts: pd.Timestamp):
    return dict(hour=int(ts.hour), dayofyear=int(ts.strftime("%j")), weekday=int(ts.weekday()))

def _clamp_forecast_hours(hours: int) -> int:
    """Open-Meteo forecast API allows up to ~16 days (384 hours)."""
    return max(1, min(int(hours), 384))

def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlmb = math.radians(lon2 - lon1)
    a = math.sin(dphi/2)**2 + math.cos(p1)*math.cos(p2)*math.sin(dlmb/2)**2
    return 2*R*math.asin(math.sqrt(a))

def normalize_code(country: str, code: str) -> str:
    c = country.upper()
    s = code.strip().upper()
    if c == "GB":
        s = re.sub(r"\s+", "", s)
        if not re.match(r"^[A-Z]{1,2}\d[A-Z\d]?\d[A-Z]{2}$", s):
            raise ValueError("Invalid UK postcode format")
        return s[:-3] + " " + s[-3:]
    elif c == "IN":
        s = re.sub(r"\s+", "", s)
        if not re.match(r"^\d{6}$", s):
            raise ValueError("Invalid India PIN format")
        return s
    else:
        return re.sub(r"\s+", " ", s)

def resolve_code_to_point(country: str, code: str):
    """
    Returns (lat, lon, label). Uses country-specific APIs when available.
    """
    c = country.upper()
    cleaned = normalize_code(c, code)

    with httpx.Client(timeout=20) as cli:
        if c == "GB":
            r = cli.get(f"https://api.postcodes.io/postcodes/{cleaned.replace(' ', '')}")
            if r.status_code == 200:
                js = r.json()
                if js.get("status") == 200:
                    lat = js["result"]["latitude"]
                    lon = js["result"]["longitude"]
                    label = f"{js['result']['postcode']}, {js['result']['admin_ward']}, {js['result']['admin_district']}"
                    return lat, lon, label
        elif c == "IN":
            r = cli.get(f"https://api.postalpincode.in/pincode/{cleaned}")
            if r.status_code == 200:
                js = r.json()
                if js and js[0].get("Status") == "Success":
                    po = js[0]["PostOffice"][0]
                    lat = float(po.get("Latitude") or 0.0) if po.get("Latitude") else None
                    lon = float(po.get("Longitude") or 0.0) if po.get("Longitude") else None
                    if lat is None or lon is None or (lat == 0 and lon == 0):
                        name = f"{po['Name']}, {po['District']}, {po['State']}, India"
                        g = cli.get("https://geocoding-api.open-meteo.com/v1/search",
                                    params={"name": name, "count": 1, "language": "en", "format": "json"}).json()
                        if g.get("results"):
                            lat = g["results"][0]["latitude"]
                            lon = g["results"][0]["longitude"]
                            label = f"{g['results'][0]['name']}, {g['results'][0].get('admin1','')}, India"
                            return lat, lon, label
                    label = f"{po['Name']}, {po['District']}, {po['State']}"
                    return lat, lon, label

        r = cli.get("https://geocoding-api.open-meteo.com/v1/search",
                    params={"name": cleaned, "count": 1, "language": "en", "format": "json"})
        r.raise_for_status()
        js = r.json()
        if js.get("results"):
            it = js["results"][0]
            lat, lon = it["latitude"], it["longitude"]
            label = f"{it['name']}{', ' + it['admin1'] if it.get('admin1') else ''}{', ' + it['country'] if it.get('country') else ''}"
            return lat, lon, label

    raise ValueError("Could not resolve code to coordinates")

# ---------- API Routes ----------
@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    """
    Predict corrected temperature at a given timestamp for a provided forecast value.
    Model expects features: temperature_2m_forecast, hour, dayofyear, weekday
    and outputs residual; we return forecast + residual as the corrected temperature.
    """
    model = load_model()
    t = datetime.fromisoformat(req.time.replace("Z","")).replace(tzinfo=timezone.utc)
    feats = time_features(pd.Timestamp(t))
    hour = req.hour if req.hour is not None else feats["hour"]
    dayofyear = req.dayofyear if req.dayofyear is not None else feats["dayofyear"]
    weekday = req.weekday if req.weekday is not None else feats["weekday"]

    forecast = float(req.temperature_2m)
    X = pd.DataFrame([{
        "temperature_2m_forecast": forecast,
        "hour": hour,
        "dayofyear": dayofyear,
        "weekday": weekday
    }])
    resid = float(model.predict(X)[0])
    corrected = forecast + resid
    return PredictResponse(prediction=corrected)

@app.post("/resolve", response_model=ResolveResponse, tags=["Lookup"])
def resolve_postcode(req: ResolveRequest):
    try:
        lat, lon, label = resolve_code_to_point(req.country, req.code)
        return ResolveResponse(
            country=req.country.upper(),
            code_normalized=normalize_code(req.country, req.code),
            lat=lat, lon=lon, label=label
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

# ---------- Stations ----------
def _station_row_to_info(row, lat: float, lon: float) -> StationInfo:
    dist = None
    if "latitude" in row and "longitude" in row:
        dist = haversine_km(lat, lon, float(row.latitude), float(row.longitude))
    # Many fields are optional in Meteostat, so guard with getattr/`in`
    return StationInfo(
        id=str(getattr(row, "id", None)) if "id" in row else None,
        name=str(getattr(row, "name", None)) if "name" in row else None,
        distance_km=(None if dist is None else round(dist, 2)),
        latitude=float(getattr(row, "latitude", "nan")) if "latitude" in row else None,
        longitude=float(getattr(row, "longitude", "nan")) if "longitude" in row else None,
        elevation_m=float(getattr(row, "elevation", "nan")) if "elevation" in row else None,
        country=str(getattr(row, "country", None)) if "country" in row else None,
        region=str(getattr(row, "region", None)) if "region" in row else None,
        active=bool(getattr(row, "active", True)) if "active" in row else None,
        first_year=int(getattr(row, "first_year", 0)) if "first_year" in row and not pd.isna(row.first_year) else None,
        last_year=int(getattr(row, "last_year", 0)) if "last_year" in row and not pd.isna(row.last_year) else None,
    )

@app.get("/stations", response_model=StationsResponse, tags=["Lookup"])
def stations(
    lat: float = Query(...),
    lon: float = Query(...),
    k: int = Query(20, ge=1, le=100, description="Return up to K nearest stations"),
    radius_km: float = Query(30.0, ge=1.0, le=200.0, description="Count stations within this radius"),
    active_only: bool = Query(True, description="Filter to active stations only"),
    min_year: int = Query(2010, description="Only stations with data since this year"),
):
    """
    Return a detailed list of nearby stations for transparency and UI display.
    This does not drive blending itself; your ingest uses Meteostat Point() which
    blends multiple nearby stations under the hood.
    """
    q = Stations().nearby(lat, lon)
    df = q.fetch(k)  # ordered by distance

    if df.empty:
        return StationsResponse(
            blended_summary="No stations found nearby.",
            nearest=None,
            count_within_radius=0,
            stations=[],
        )

    # Optional filtering for 'active' and 'min_year' if columns exist
    if active_only and "active" in df.columns:
        df = df[df["active"] == True]
    if "first_year" in df.columns:
        df = df[df["first_year"].fillna(0).astype(int) <= max(min_year, date.today().year)]
    if "last_year" in df.columns:
        df = df[df["last_year"].fillna(0).astype(int) >= min_year]

    infos: List[StationInfo] = []
    count_within = 0
    for _, row in df.iterrows():
        info = _station_row_to_info(row, lat, lon)
        if info.distance_km is not None and info.distance_km <= radius_km:
            count_within += 1
        infos.append(info)

    nearest = infos[0] if infos else None
    blended_summary = (
        f"Blended from {count_within} station{'s' if count_within != 1 else ''} within "
        f"{int(radius_km)} km"
        + (f" (nearest: {nearest.name}, {nearest.distance_km} km)" if nearest and nearest.distance_km is not None else "")
    )

    return StationsResponse(
        blended_summary=blended_summary,
        nearest=nearest,
        count_within_radius=count_within,
        stations=infos,
    )

@app.get("/nearest_station", response_model=StationInfo, tags=["Lookup"])
def nearest_station(lat: float, lon: float):
    """
    Backwards-compatible single-station endpoint.
    """
    resp = stations(lat=lat, lon=lon, k=1, radius_km=30.0, active_only=True, min_year=2010)
    return resp.nearest if resp.nearest is not None else StationInfo(id=None, name=None, distance_km=None)

# ---------- Forecast + MOS ----------
@app.get("/latest", response_model=LatestResponse)
def latest(
    lat: float = Query(..., description="Latitude"),
    lon: float = Query(..., description="Longitude"),
    hours: int = Query(..., ge=1, le=168, description="How many hours ahead")
):
    """
    Fetch hourly Open-Meteo forecast and apply MOS residual correction.
    """
    model = load_model()

    # Clamp to API limits (<=16 days)
    hours_clamped = _clamp_forecast_hours(hours)
    forecast_days = max(1, math.ceil(hours_clamped / 24))
    forecast_days = min(forecast_days, 16)

    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": "temperature_2m",
        "forecast_days": forecast_days,
        "timezone": "UTC",
    }
    with httpx.Client(timeout=30) as c:
        r = c.get(url, params=params)
        r.raise_for_status()
        js = r.json()

    times = pd.to_datetime(js["hourly"]["time"], utc=True)
    temps = pd.Series(js["hourly"]["temperature_2m"], dtype="float64")
    df = pd.DataFrame({"time": times, "temperature_2m_forecast": temps}).iloc[:hours_clamped].copy()

    # Time features for MOS
    df["hour"] = df["time"].dt.hour
    df["dayofyear"] = df["time"].dt.dayofyear
    df["weekday"] = df["time"].dt.weekday

    X = df[["temperature_2m_forecast", "hour", "dayofyear", "weekday"]]
    resid = model.predict(X)
    df["temperature_2m_corrected"] = df["temperature_2m_forecast"].to_numpy() + resid

    items = [
        LatestItem(
            time=str(t.isoformat().replace("+00:00", "Z")),
            temperature_2m_forecast=float(f),
            temperature_2m_corrected=float(c),
        )
        for t, f, c in zip(df["time"], df["temperature_2m_forecast"], df["temperature_2m_corrected"])
    ]
    return LatestResponse(lat=lat, lon=lon, items=items)

# ---------- Dashboard (/) ----------
@app.get("/", response_class=HTMLResponse)
def dashboard(request: Request):
    return templates.TemplateResponse("index.html", {"request": request, "default_hours": 24})
