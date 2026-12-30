"""Tests for task P2: loading and RUL labels. Skipped if data/raw is empty."""
import pytest

from src import config
from src.data.load import load_rul, load_split
from src.data.preprocess import add_rul

FILES = ["train_FD001.txt", "test_FD001.txt", "RUL_FD001.txt"]
pytestmark = pytest.mark.skipif(
    not all((config.DATA_RAW / f).exists() for f in FILES),
    reason="raw data files missing (see data/README.md)",
)


@pytest.mark.parametrize("split, rows", [("train", 20631), ("test", 13096)])
def test_load_split(split, rows):
    df = load_split(split)
    assert df.shape == (rows, 26)
    assert not df.isna().any().any()
    assert sorted(df["unit"].unique()) == list(range(1, 101))


def test_rul_labels():
    df = add_rul(load_split("train"))
    unit1 = df[df["unit"] == 1]
    assert unit1["cycle"].max() == 192
    row = unit1[unit1["cycle"] == 30].iloc[0]
    assert row["rul_raw"] == 162
    assert row["rul"] == 125
    assert 0.38 <= (df["rul_raw"] >= 125).mean() <= 0.41


def test_load_rul():
    rul = load_rul()
    assert rul.shape == (100,)
    assert rul.min() == 7
    assert rul.max() == 145
