"""Export the fused vectors for XGBoost.  OWNER: Manas (task M4).

    python -m src.models.export_fused

Loads models/multibranch.keras and data/processed/{train,test}_windows.npz + split.json; writes
data/processed/fused_train.npz, fused_val.npz, fused_test.npz with keys Z [N,64], alpha [N,4], y [N], unit [N].
Checks before saving: no NaN, alpha rows sum to 1 (within 1e-5), N matches the window files.
"""


def main() -> None:
    raise NotImplementedError


if __name__ == "__main__":
    main()
