"""Metrics and status mapping.  OWNER: Jayanth (task J1).  Pure NumPy, no other imports."""
import numpy as np


def rmse(y_true, y_pred) -> float:
    """sqrt(mean((y_pred - y_true)^2))"""
    raise NotImplementedError


def mae(y_true, y_pred) -> float:
    """mean(|y_pred - y_true|)"""
    raise NotImplementedError


def r2(y_true, y_pred) -> float:
    """1 - sum((y_true - y_pred)^2) / sum((y_true - mean(y_true))^2)"""
    raise NotImplementedError


def phm_score(y_true, y_pred) -> float:
    """PHM08 score. d = y_pred - y_true.  sum(exp(-d/13) - 1) for d < 0 (early)  +  sum(exp(d/10) - 1) for d >= 0 (late).
    Check value: one engine with y_true = 125 and y_pred = 102 (d = -23) gives exp(23/13) - 1 = 4.87 (rounded)."""
    raise NotImplementedError


def status_from_rul(rul: float) -> str:
    """'healthy' if rul > config.HEALTHY_MIN; 'critical' if rul < config.CRITICAL_MAX; otherwise 'caution'. (50 -> caution, 20 -> caution.)"""
    raise NotImplementedError
