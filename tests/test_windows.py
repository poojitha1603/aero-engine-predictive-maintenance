"""Tests for tasks P3 and P4: scaler, windows, statistics and split."""
import numpy as np
import pytest

from src import config
from src.data.load import load_split
from src.data.preprocess import add_rul, apply_scaler, fit_scaler
from src.data.windows import make_test_windows, make_train_windows, split_units, window_stats

has_data = all((config.DATA_RAW / f"{s}_FD001.txt").exists() for s in ("train", "test"))


def test_window_stats():
    t = np.arange(30, dtype=np.float32)
    X = np.zeros((1, 30, 15), dtype=np.float32)
    X[0, :, 1] = t
    stats = window_stats(X)
    assert stats.shape == (1, 45)
    assert np.allclose(stats[0, :15], X[0, -1])
    assert stats[0, 30] == 0
    assert np.isclose(stats[0, 31], 1)


def test_split_units():
    units = np.arange(1, 101)
    train, val = split_units(units)
    assert (len(train), len(val)) == (80, 20)
    assert not set(train) & set(val)
    assert np.array_equal(val, split_units(units)[1])


@pytest.mark.skipif(not has_data, reason="raw data files missing")
def test_real_windows():
    train = add_rul(load_split("train"))
    scaler = fit_scaler(train)
    assert np.isclose(scaler["T24"]["min"], 641.21)
    assert np.isclose(scaler["T24"]["max"], 644.53)
    X, y, unit, cycle_end = make_train_windows(apply_scaler(train, scaler))
    assert X.shape == (17731, 30, 15)
    assert y.shape == unit.shape == cycle_end.shape == (17731,)
    assert X.min() >= 0 and X.max() <= 1
    assert y.max() == 125
    X_test, _ = make_test_windows(apply_scaler(load_split("test"), scaler))
    assert X_test.shape == (100, 30, 15)
