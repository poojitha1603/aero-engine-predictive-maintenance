"""Labels, scaling and outlier detection.  OWNER: Poojitha (tasks P2, P3)."""
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from src import config


def add_rul(df: pd.DataFrame) -> pd.DataFrame:
    """TRAIN data only. Add columns 'rul_raw' = C_max - cycle (C_max = last cycle of that unit) and 'rul' = min(rul_raw, config.RUL_CAP).
    Example: unit 1 has C_max = 192, so at cycle 30: rul_raw = 162, rul = 125."""
    out = df.copy()
    c_max = out.groupby("unit")["cycle"].transform("max")
    out["rul_raw"] = c_max - out["cycle"]
    out["rul"] = out["rul_raw"].clip(upper=config.RUL_CAP)
    return out


def fit_scaler(train_df: pd.DataFrame) -> dict:
    """Min-max limits of the 15 sensors, computed ONLY on training rows.
    Returns {"T24": {"min": float, "max": float}, ...} for every symbol in config.SENSOR_ORDER."""
    return {
        s: {"min": float(train_df[c].min()), "max": float(train_df[c].max())}
        for s, c in zip(config.SENSOR_ORDER, config.SENSOR_COLUMNS)
    }


def apply_scaler(df: pd.DataFrame, scaler: dict) -> pd.DataFrame:
    """x_norm = (x - min) / (max - min) for the 15 sensors. Values outside [0, 1] are allowed (test data). Returns a new DataFrame."""
    out = df.copy()
    for s, c in zip(config.SENSOR_ORDER, config.SENSOR_COLUMNS):
        low, high = scaler[s]["min"], scaler[s]["max"]
        out[c] = (out[c] - low) / (high - low)
    return out


def save_scaler(scaler: dict) -> None:
    """Write models/scaler.json (use config.MODELS_DIR)."""
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    (config.MODELS_DIR / "scaler.json").write_text(json.dumps(scaler, indent=2))


def load_scaler() -> dict:
    """Read models/scaler.json."""
    return json.loads((config.MODELS_DIR / "scaler.json").read_text())


def fit_outlier_detector(train_df_scaled: pd.DataFrame):
    """Fit sklearn IsolationForest(random_state=config.SEED, contamination small, e.g. 0.01) on the 15 scaled sensors. Return the fitted object."""
    detector = IsolationForest(n_estimators=100, contamination=0.01, random_state=config.SEED)
    return detector.fit(train_df_scaled[config.SENSOR_COLUMNS].to_numpy())


def flag_outlier_rows(df_scaled: pd.DataFrame, detector) -> np.ndarray:
    """Boolean array, True = outlier row."""
    return detector.predict(df_scaled[config.SENSOR_COLUMNS].to_numpy()) == -1


def healthy_baseline(train_df: pd.DataFrame) -> pd.DataFrame:
    """Raw sensor means when healthy (rul_raw > 150) and near failure (rul_raw < 10). Needs add_rul first."""
    healthy = train_df.loc[train_df["rul_raw"] > 150, config.SENSOR_COLUMNS].mean().to_numpy()
    near = train_df.loc[train_df["rul_raw"] < 10, config.SENSOR_COLUMNS].mean().to_numpy()
    return pd.DataFrame({
        "sensor": config.SENSOR_ORDER,
        "healthy_mean": healthy,
        "near_failure_mean": near,
        "change_pct": (near - healthy) / healthy * 100,
    })