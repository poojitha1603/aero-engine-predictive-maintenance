"""Multibranch LSTM with attention fusion.  OWNER: Manas (tasks M3, M4)."""
import numpy as np


def build_multibranch(window: int = 30, units: int = 64, use_attention: bool = True, n_features: int = 15):
    """Keras FUNCTIONAL model with ONE input of shape [window, 15] (slice it inside the model with config.BRANCH_SLICES).

    For each of the 4 branches k:  slice -> LSTM(units) -> LayerNormalization -> Dropout(0.2)  => h_k  [units]
    Attention:  e_k = Dense(1)(h_k)  (shared weights across branches);  alpha = softmax over the 4 scores;  z = sum_k alpha_k * h_k
    use_attention=False (ablation variant 2): alpha is fixed to 0.25 for every branch.
    n_features=14 is used for the "without P15" ablation (then slice the branches accordingly).
    Temporary head: y_hat = Dense(1)(z).

    The model must have THREE outputs, in this order:  [y_hat (N,1), z (N,64), alpha (N,4)].
    Train only on y_hat (loss={'y_hat': 'mse'}, loss weights 0 for the other two). Compile with Adam(config.LEARNING_RATE).
    """
    raise NotImplementedError


def extract_fused(model, X: np.ndarray, batch_size: int = 256):
    """Run the trained model and return (Z [N, 64] float32, alpha [N, 4] float32). alpha rows sum to 1 in the order of config.BRANCHES."""
    raise NotImplementedError
