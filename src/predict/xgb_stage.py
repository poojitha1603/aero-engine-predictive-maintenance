"""XGBoost stage.  OWNER: Jayanth (tasks J2, J5)."""
import numpy as np


def build_features(Z: np.ndarray | None, stats: np.ndarray) -> np.ndarray:
    """Concatenate [Z (N,64), stats (N,45)] -> (N,109). If Z is None (stats-only baseline) return stats (N,45)."""
    raise NotImplementedError


def train_xgb(F_train, y_train, F_val, y_val, params: dict | None = None):
    """xgboost.XGBRegressor(**{**config.XGB_PARAMS, **(params or {})}) with early stopping on the validation set. Return the fitted model."""
    raise NotImplementedError


def predict_xgb(model, F: np.ndarray) -> np.ndarray:
    """Predict and CLIP to [0, config.RUL_CAP]. Returns float array [N]."""
    raise NotImplementedError


def save_xgb(model) -> None:
    """models/xgb.json"""
    raise NotImplementedError


def load_xgb():
    raise NotImplementedError
