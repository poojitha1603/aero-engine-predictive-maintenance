"""Sliding windows, window statistics and the train/validation split.  OWNER: Poojitha (task P4)."""
import numpy as np
import pandas as pd

from src import config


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
    flagged = np.zeros(len(df_scaled), dtype=bool) if outlier_mask is None else np.asarray(outlier_mask)
    df = df_scaled.assign(_flag=flagged).sort_values(["unit", "cycle"])
    w = config.WINDOW
    X, y, unit, cycle_end = [], [], [], []
    for u, g in df.groupby("unit"):
        values = g[config.SENSOR_COLUMNS].to_numpy(dtype=np.float32)
        rul, cycles, flags = g["rul"].to_numpy(), g["cycle"].to_numpy(), g["_flag"].to_numpy()
        for end in range(w, len(g) + 1):
            if flags[end - w:end].any():
                continue
            X.append(values[end - w:end])
            y.append(rul[end - 1])
            unit.append(u)
            cycle_end.append(cycles[end - 1])
    return (np.stack(X), np.array(y, dtype=np.float32),
            np.array(unit, dtype=np.int32), np.array(cycle_end, dtype=np.int32))


def make_test_windows(df_scaled: pd.DataFrame):
    """One window per test engine = its LAST 30 recorded cycles. Returns (X [100,30,15], unit [100]). Every test engine has >= 31 cycles."""
    X, unit = [], []
    for u, g in df_scaled.sort_values(["unit", "cycle"]).groupby("unit"):
        X.append(g[config.SENSOR_COLUMNS].to_numpy(dtype=np.float32)[-config.WINDOW:])
        unit.append(u)
    return np.stack(X), np.array(unit, dtype=np.int32)


def window_stats(X: np.ndarray) -> np.ndarray:
    """Per window and per sensor: last value, mean, slope of a straight line fitted to the 30 values.
    Returns float32 [N, 45] ordered as [last (15), mean (15), slope (15)].  slope = sum((t-t_mean)*(x-x_mean)) / sum((t-t_mean)^2)."""
    t = np.arange(X.shape[1]) - (X.shape[1] - 1) / 2
    mean = X.mean(axis=1)
    slope = (t[None, :, None] * (X - mean[:, None, :])).sum(axis=1) / (t ** 2).sum()
    return np.concatenate([X[:, -1, :], mean, slope], axis=1).astype(np.float32)


def split_units(units: np.ndarray, val_frac: float = 0.2, seed: int = 42):
    """Split ENGINES (not windows) into train and validation. Returns (train_units, val_units) as sorted int arrays.
    With 100 engines and val_frac = 0.2 -> 80 / 20. The same call must always give the same split."""
    shuffled = np.random.RandomState(seed).permutation(np.unique(units))
    n_val = int(round(len(shuffled) * val_frac))
    return np.sort(shuffled[:-n_val]), np.sort(shuffled[-n_val:])
