"""Labels, scaling and outlier detection.  OWNER: Poojitha (tasks P2, P3)."""
import numpy as np
import pandas as pd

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
    raise NotImplementedError


def apply_scaler(df: pd.DataFrame, scaler: dict) -> pd.DataFrame:
    """x_norm = (x - min) / (max - min) for the 15 sensors. Values outside [0, 1] are allowed (test data). Returns a new DataFrame."""
    raise NotImplementedError


def save_scaler(scaler: dict) -> None:
    """Write models/scaler.json (use config.MODELS_DIR)."""
    raise NotImplementedError


def load_scaler() -> dict:
    """Read models/scaler.json."""
    raise NotImplementedError


def fit_outlier_detector(train_df_scaled: pd.DataFrame):
    """Fit sklearn IsolationForest(random_state=config.SEED, contamination small, e.g. 0.01) on the 15 scaled sensors. Return the fitted object."""
    raise NotImplementedError


def flag_outlier_rows(df_scaled: pd.DataFrame, detector) -> np.ndarray:
    """Boolean array, True = outlier row."""
    raise NotImplementedError
