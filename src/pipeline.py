"""The ONE entry point used by the digital twin, the agent and the dashboard.  OWNER: Poojitha (task P5).

    from src.pipeline import Predictor
    p = Predictor(dummy=True)           # needs no trained model (real mode comes later)
    result = p.predict_window(raw_window, engine_id=34)

`result` is a dict with EXACTLY these keys (see docs/INTERFACES.md):
    engine_id (int), validation (dict: status, reason, anomaly), rul (float | None), status ("healthy"|"caution"|"critical"|None),
    alpha (dict: temperature, pressure, speed, other -> float, sum 1, or None), anomaly (bool)
rul/status/alpha are None when validation["status"] is "rejected" or "flagged".
"""
import numpy as np

from src import config

DUMMY_ALPHA = {"temperature": 0.4, "pressure": 0.2, "speed": 0.2, "other": 0.2}


def _status(rul: float) -> str:
    """Temporary copy of metrics.status_from_rul; replace with the import when task J1 is merged."""
    if rul > config.HEALTHY_MIN:
        return "healthy"
    if rul < config.CRITICAL_MAX:
        return "critical"
    return "caution"


def _basic_check(window: np.ndarray) -> str:
    """Temporary shape check until validation.validate_window (task J3) is merged. Returns the reason, or ""."""
    if window.ndim != 2 or window.shape[1] != config.N_FEATURES:
        return f"expected shape [rows, {config.N_FEATURES}]"
    if len(window) < config.WINDOW:
        return f"need at least {config.WINDOW} rows, got {len(window)}"
    if not np.isfinite(window).all():
        return "window has missing or infinite values"
    return ""


class Predictor:
    def __init__(self, dummy: bool = False):
        if not dummy:
            raise NotImplementedError("Real mode is not ready yet. Use Predictor(dummy=True).")
        self.dummy = dummy

    def predict_window(self, raw_window: np.ndarray, engine_id: int = 0) -> dict:
        """raw_window: UNSCALED array [rows >= 30, 15] in config.SENSOR_ORDER.
        Dummy mode: the sensor values are ignored and RUL decreases with the number of rows."""
        window = np.asarray(raw_window, dtype=float)
        reason = _basic_check(window)
        result = {
            "engine_id": int(engine_id),
            "validation": {"status": "rejected" if reason else "valid", "reason": reason, "anomaly": False},
            "rul": None,
            "status": None,
            "alpha": None,
            "anomaly": False,
        }
        if not reason:
            rul = float(max(0.0, config.RUL_CAP - 0.6 * (len(window) - config.WINDOW)))
            result.update(rul=rul, status=_status(rul), alpha=dict(DUMMY_ALPHA))
        return result
