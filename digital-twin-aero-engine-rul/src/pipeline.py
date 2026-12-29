"""The ONE entry point used by the digital twin, the agent and the dashboard.  OWNER: Poojitha (task P5).

    from src.pipeline import Predictor
    p = Predictor()                     # loads scaler + models; Predictor(dummy=True) needs no trained model (for early development)
    result = p.predict_window(raw_window, engine_id=34)

`result` is a dict with EXACTLY these keys (see docs/INTERFACES.md):
    engine_id (int), validation (dict: status, reason, anomaly), rul (float | None), status ("healthy"|"caution"|"critical"|None),
    alpha (dict: temperature, pressure, speed, other -> float, sum 1, or None), anomaly (bool)
rul/status/alpha are None when validation["status"] == "rejected".
"""
import numpy as np


class Predictor:
    def __init__(self, dummy: bool = False):
        raise NotImplementedError

    def predict_window(self, raw_window: np.ndarray, engine_id: int = 0) -> dict:
        """raw_window: UNSCALED array [rows >= 30, 15] in config.SENSOR_ORDER. Steps: validate -> take last 30 rows -> scale -> branches/LSTM/attention
        -> window_stats -> XGBoost -> clip -> status. Dummy mode: RUL decreases with the number of rows, alpha fixed (0.4, 0.2, 0.2, 0.2)."""
        raise NotImplementedError
