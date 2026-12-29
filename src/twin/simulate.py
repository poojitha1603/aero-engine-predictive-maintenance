"""Replay and what-if simulation.  OWNER: Prasanth (tasks R3, R4)."""
import numpy as np


def replay(engine_df, predictor, start_cycle: int = 30):
    """Generator. Replays ONE engine's recorded history cycle by cycle (a simulated live stream).
    For each cycle >= start_cycle: build the window of the last 30 cycles, call predictor.predict_window, update an EngineTwin, yield twin.state()."""
    raise NotImplementedError


def what_if(raw_window: np.ndarray, predictor, change: dict) -> dict:
    """Run the trained model on a MODIFIED window and compare with the original.
    change example: {"T50": +10.0, "Ps30": +0.3}  (add these amounts to the sensor over the whole window).
    Returns {"original": prediction, "modified": prediction, "delta_rul": float}. This is a model estimate, NOT engine physics - say so in the UI."""
    raise NotImplementedError
