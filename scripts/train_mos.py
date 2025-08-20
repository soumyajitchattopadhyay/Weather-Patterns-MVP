# scripts/train_mos.py
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor

from src.utils.io import read_parquet
from src.features.engineering import add_time_features


# ----------------------
# Utilities
# ----------------------
def _require_columns(df: pd.DataFrame, cols: list[str], name: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(
            f"{name}: missing required columns {missing}. "
            f"Available: {list(df.columns)}"
        )


def _rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compatibility RMSE: supports old/new scikit-learn."""
    try:
        return float(mean_squared_error(y_true, y_pred, squared=False))  # newer sklearn
    except TypeError:
        return float(np.sqrt(mean_squared_error(y_true, y_pred)))        # older sklearn


def _to_jsonable(obj):
    """Recursively convert numpy types to plain Python for JSON logging/printing."""
    if isinstance(obj, np.generic):          # e.g. np.float64, np.int64, np.str_
        return obj.item()
    if isinstance(obj, np.ndarray):
        return [_to_jsonable(x) for x in obj.tolist()]
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _to_jsonable(v) for k, v in obj.items()}
    return obj  # plain Python (float/int/str/None/etc.)


# ----------------------
# Data prep & join
# ----------------------
def load_and_join(open_meteo_path: str, meteostat_path: str) -> pd.DataFrame:
    """Load forecast + observations and align by valid time (nearest within ±30min)."""
    om = read_parquet(Path(open_meteo_path))     # forecast
    ms = read_parquet(Path(meteostat_path))      # observations

    # Time handling
    om["time"] = pd.to_datetime(om["time"], utc=True)
    ms["time"] = pd.to_datetime(ms["time"], utc=True)

    # Normalize names to *_forecast / *_obs
    if "temperature_2m" in om.columns:
        om = om.rename(columns={"temperature_2m": "temperature_2m_forecast"})
    if "temp" in ms.columns:
        ms = ms.rename(columns={"temp": "temperature_2m_obs"})

    _require_columns(om, ["time", "temperature_2m_forecast"], "open_meteo")
    _require_columns(ms, ["time", "temperature_2m_obs"], "meteostat")

    # Sort and asof-join within a tight window to avoid mismatched hours
    om = om.sort_values("time").reset_index(drop=True)
    ms = ms.sort_values("time").reset_index(drop=True)

    df = pd.merge_asof(
        om,
        ms[["time", "temperature_2m_obs"]],
        on="time",
        direction="nearest",
        tolerance=pd.Timedelta("30min"),
    )

    # Keep rows with observations; clean NaN/Inf
    df = df.dropna(subset=["temperature_2m_obs"]).reset_index(drop=True)
    df = df.replace([np.inf, -np.inf], np.nan).dropna(
        subset=["temperature_2m_forecast", "temperature_2m_obs"]
    )

    return df


# ----------------------
# Training
# ----------------------
def train_mos(df: pd.DataFrame, target: str, random_state: int = 42):
    """Train a residual MOS model: residual = obs - forecast."""
    f_fore = f"{target}_forecast"
    f_obs = f"{target}_obs"

    _require_columns(df, ["time", f_fore, f_obs], "joined_df")

    base = df[["time", f_fore, f_obs]].dropna().copy()
    if len(base) < 50:
        raise RuntimeError(
            f"Too few overlapping rows for training: {len(base)} (need ≥ 50). "
            f"Ensure your forecast and observation windows overlap."
        )

    # Time features (hour, weekday, dayofyear, etc.)
    base = add_time_features(base)

    # Residual target
    base["residual"] = base[f_obs] - base[f_fore]

    feature_cols = [f_fore, "hour", "dayofyear", "weekday"]
    X = base[feature_cols]
    y = base["residual"]

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=random_state)

    model = XGBRegressor(
        n_estimators=600,
        max_depth=6,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        n_jobs=-1,
        tree_method="hist",
        random_state=random_state,
    )
    model.fit(Xtr, ytr)

    # Predictions on test set
    pred_resid = model.predict(Xte)
    pred_temp = Xte[f_fore].to_numpy() + pred_resid
    true_temp = base.loc[yte.index, f_obs].to_numpy()

    # MOS metrics
    mos_mae = float(mean_absolute_error(true_temp, pred_temp))
    mos_rmse = _rmse(true_temp, pred_temp)

    # Baseline = raw forecast (no MOS)
    baseline = Xte[f_fore].to_numpy()
    base_mae = float(mean_absolute_error(true_temp, baseline))
    base_rmse = _rmse(true_temp, baseline)

    # Improvement (positive is better)
    metrics = {
        "baseline": {"mae": base_mae, "rmse": base_rmse},
        "mos": {"mae": mos_mae, "rmse": mos_rmse},
        "improvement": {"mae": base_mae - mos_mae, "rmse": base_rmse - mos_rmse},
        "n_train": int(len(Xtr)),
        "n_test": int(len(Xte)),
        "features": feature_cols,  # list of strings
    }

    return model, metrics


# ----------------------
# CLI
# ----------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--open_meteo", type=str, default="data/raw/open_meteo.parquet")
    ap.add_argument("--meteostat", type=str, default="data/raw/meteostat.parquet")
    ap.add_argument("--target", type=str, default="temperature_2m")
    ap.add_argument("--model_out", type=str, default="data/processed/mos_model.json")
    ap.add_argument("--metrics_out", type=str, default="")  # optional path to save metrics JSON
    ap.add_argument("--random_state", type=int, default=42)
    args = ap.parse_args()

    df = load_and_join(args.open_meteo, args.meteostat)
    model, metrics = train_mos(df, args.target, random_state=args.random_state)

    # Ensure folders exist
    out_path = Path(args.model_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Save model explicitly as JSON to avoid UBJSON warning
    model.save_model(str(out_path))

    # Print JSON-friendly metrics
    safe_metrics = _to_jsonable(metrics)
    print(json.dumps({"metrics": safe_metrics}, indent=2))

    # Optionally persist metrics
    if args.metrics_out:
        mpath = Path(args.metrics_out)
        mpath.parent.mkdir(parents=True, exist_ok=True)
        with open(mpath, "w", encoding="utf-8") as f:
            json.dump({"metrics": safe_metrics}, f, indent=2)


if __name__ == "__main__":
    main()
