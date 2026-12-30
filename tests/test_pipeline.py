"""Tests for task P5: the Predictor in dummy mode."""
import numpy as np

from src.pipeline import Predictor

KEYS = {"engine_id", "validation", "rul", "status", "alpha", "anomaly"}


def predict(rows):
    return Predictor(dummy=True).predict_window(np.ones((rows, 15)), engine_id=34)


def test_valid_window():
    result = predict(30)
    assert set(result) == KEYS
    assert result["validation"]["status"] == "valid"
    assert result["rul"] == 125
    assert result["status"] == "healthy"
    assert abs(sum(result["alpha"].values()) - 1) < 1e-4


def test_status_changes_with_age():
    assert predict(170)["status"] == "caution"
    assert predict(220)["status"] == "critical"


def test_short_window_is_rejected():
    result = predict(20)
    assert result["validation"]["status"] == "rejected"
    assert result["rul"] is None and result["status"] is None and result["alpha"] is None
