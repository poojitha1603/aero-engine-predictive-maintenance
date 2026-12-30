"""Load the raw C-MAPSS FD001 files.  OWNER: Poojitha (task P2)."""
import numpy as np
import pandas as pd

from src import config


def _data_file(name: str):
    """Return the path of a raw data file, or raise a helpful error if it is missing."""
    path = config.DATA_RAW / name
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. See data/README.md.")
    return path


def load_split(split: str = "train") -> pd.DataFrame:
    """Read data/raw/{split}_FD001.txt (space separated, no header).

    split: "train" or "test".
    Returns a DataFrame with the 26 names in config.COLUMNS (unit, cycle, op1..op3, sensor_1..sensor_21).
    Must raise FileNotFoundError with a helpful message if the file is missing (see data/README.md).
    Expected: train -> 20,631 rows / 100 engines; test -> 13,096 rows / 100 engines; no missing values.
    """
    if split not in ("train", "test"):
        raise ValueError(f"split must be 'train' or 'test', got {split!r}")
    path = _data_file(f"{split}_FD001.txt")
    return pd.read_csv(path, sep=r"\s+", header=None, names=config.COLUMNS)


def load_rul() -> np.ndarray:
    """Read data/raw/RUL_FD001.txt -> int array of shape (100,). Entry i is the TRUE remaining life of test engine i+1."""
    return np.loadtxt(_data_file("RUL_FD001.txt"), dtype=int)