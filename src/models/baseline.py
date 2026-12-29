"""Single-branch LSTM baseline.  OWNER: Manas (task M2)."""


def build_baseline(window: int = 30, n_features: int = 15, units: int = 64):
    """Keras model: Input(window, n_features) -> LSTM(units) -> LayerNormalization -> Dropout(0.2) -> Dense(1).
    All 15 sensors go into ONE LSTM (this is the 'before' picture the multibranch model must beat). Compile with Adam(config.LEARNING_RATE), loss='mse'."""
    raise NotImplementedError
