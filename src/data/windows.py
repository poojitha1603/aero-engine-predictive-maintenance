"""Sliding windows, window statistics and the train/validation split.  OWNER: Poojitha (task P4)."""
import numpy as np
import pandas as pd


def make_train_windows(df_scaled: pd.DataFrame, outlier_mask: np.ndarray | None = None):
    """Cut every training engine into windows of config.WINDOW cycles (step = 1 cycle).

    df_scaled must contain 'unit', 'cycle', 'rul' and the scaled sensors.
    Returns (X, y, unit, cycle_end):
        X  float32 [N, 30, 15]  last axis follows config.SENSOR_ORDER (temperature, pressure, speed, other)
        y  float32 [N]          capped RUL at the LAST cycle of the window
        unit, cycle_end  int [N]
    A window that contains a flagged outlier row (outlier_mask True) is skipped.
    Expected for FD001 without outlier removal: N = 20,631 - 100*29 = 17,731.
    """
    raise NotImplementedError


def make_test_windows(df_scaled: pd.DataFrame):
    """One window per test engine = its LAST 30 recorded cycles. Returns (X [100,30,15], unit [100]). Every test engine has >= 31 cycles."""
    raise NotImplementedError


def window_stats(X: np.ndarray) -> np.ndarray:
    """Per window and per sensor: last value, mean, slope of a straight line fitted to the 30 values.
    Returns float32 [N, 45] ordered as [last (15), mean (15), slope (15)].  slope = sum((t-t_mean)*(x-x_mean)) / sum((t-t_mean)^2)."""
    raise NotImplementedError


def split_units(units: np.ndarray, val_frac: float = 0.2, seed: int = 42):
    """Split ENGINES (not windows) into train and validation. Returns (train_units, val_units) as sorted int arrays.
    With 100 engines and val_frac = 0.2 -> 80 / 20. The same call must always give the same split."""
    raise NotImplementedError
