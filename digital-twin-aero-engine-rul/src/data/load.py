"""Load the raw C-MAPSS FD001 files.  OWNER: Poojitha (task P2)."""
import numpy as np
import pandas as pd


def load_split(split: str = "train") -> pd.DataFrame:
    """Read data/raw/{split}_FD001.txt (space separated, no header).

    split: "train" or "test".
    Returns a DataFrame with the 26 names in config.COLUMNS (unit, cycle, op1..op3, sensor_1..sensor_21).
    Must raise FileNotFoundError with a helpful message if the file is missing (see data/README.md).
    Expected: train -> 20,631 rows / 100 engines; test -> 13,096 rows / 100 engines; no missing values.
    """
    raise NotImplementedError


def load_rul() -> np.ndarray:
    """Read data/raw/RUL_FD001.txt -> int array of shape (100,). Entry i is the TRUE remaining life of test engine i+1."""
    raise NotImplementedError
