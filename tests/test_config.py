"""Sanity checks for the shared constants. Run:  python -m pytest -q   (or: python tests/test_config.py)"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C


def test_sensor_layout():
    assert C.N_FEATURES == 15 and C.N_BRANCHES == 4
    assert len(set(C.SENSOR_ORDER)) == 15
    assert [C.BRANCH_SLICES[b] for b in C.BRANCHES] == [slice(0, 3), slice(3, 6), slice(6, 10), slice(10, 15)]
    assert not set(C.SENSOR_ID.values()) & set(C.CONSTANT_SENSORS)          # no constant sensor is used
    assert len(C.COLUMNS) == 26 and all(c in C.COLUMNS for c in C.SENSOR_COLUMNS)


def test_derived_sizes():
    assert C.N_STATS == 45 and C.XGB_INPUT_DIM == 109 and C.FUSED_DIM == 64
    assert C.HEALTHY_MIN > C.CRITICAL_MAX and 0 < C.RANGE_MARGIN < 1


if __name__ == "__main__":
    test_sensor_layout(); test_derived_sizes(); print("config OK")
