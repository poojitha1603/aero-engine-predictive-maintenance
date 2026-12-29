"""Digital twin state per engine.  OWNER: Prasanth (tasks R2)."""


class EngineTwin:
    """Virtual copy of one engine, updated cycle by cycle.

    update(cycle, reading, prediction): reading = {"T24": float, ...15 sensors}; prediction = Predictor.predict_window() result.
    state() -> dict with keys: engine_id, cycle, rul, status, alpha, anomaly, drift (dict sensor -> % from healthy baseline), updated_at
    drift(sensor) = (x - baseline) / baseline * 100, baseline = healthy mean of the sensor (outputs/tables/healthy_baseline.csv, made by Poojitha in task P3).
    history() -> list of past states (for trend plots).
    """

    def __init__(self, engine_id: int, baseline: dict | None = None):
        raise NotImplementedError

    def update(self, cycle: int, reading: dict, prediction: dict) -> None:
        raise NotImplementedError

    def state(self) -> dict:
        raise NotImplementedError

    def history(self) -> list:
        raise NotImplementedError
