import pandas as pd

def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df['hour'] = df['time'].dt.hour
    df['dayofyear'] = df['time'].dt.dayofyear
    df['weekday'] = df['time'].dt.weekday
    return df

def make_supervised(df: pd.DataFrame, target: str, horizon_hours: int = 6):
    df = df.sort_values('time').copy()
    df[f'{target}_t+{horizon_hours}'] = df[target].shift(-horizon_hours)
    df = df.dropna().reset_index(drop=True)
    return df
