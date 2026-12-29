"""Input validation before any prediction.  OWNER: Jayanth (task J3)."""
from dataclasses import dataclass

import numpy as np


@dataclass
class ValidationResult:
    status: str            # "valid" | "rejected" | "flagged"
    reason: str = ""       # e.g. "insufficient_history: 30 cycles required, 20 received"
    anomaly: bool = False  # True when status == "flagged"


def validate_window(window: np.ndarray, scaler: dict, sensors: list[str] | None = None) -> ValidationResult:
    """Check ONE raw (unscaled) window before prediction. Rules (see docs/PROJECT_CONTEXT.md, section 8):
      1. fewer than config.WINDOW rows            -> rejected, reason "insufficient_history: 30 cycles required, N received"
      2. missing sensor columns / a branch absent -> rejected, reason "missing_sensor_channels: <branch> branch incomplete"
      3. NaN or inf values                        -> rejected, reason "invalid_values"
      4. a value outside [min - m*(max-min), max + m*(max-min)] with m = config.RANGE_MARGIN (0.5)
                                                   -> flagged (anomaly=True), reason "<sensor> = <v> is outside the training range"
         (a margin is needed: real test engines can slightly exceed the training extremes; ALL 100 real test windows must stay 'valid')
      otherwise                                   -> valid
    window: float array [rows, n_columns]; sensors: names of the columns (default config.SENSOR_ORDER).
    """
    raise NotImplementedError
