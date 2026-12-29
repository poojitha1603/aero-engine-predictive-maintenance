"""Training script for the baseline and the multibranch model.  OWNER: Manas (task M3).

Usage (target):  python -m src.models.train --model multibranch   |   python -m src.models.train --model baseline
Must: load data/processed/train_windows.npz, split by engine with split_units, set all seeds (config.SEED),
use EarlyStopping(patience=config.PATIENCE, restore_best_weights=True) and ReduceLROnPlateau,
save the model to models/<name>.keras and the training curve to outputs/<name>_history.csv.
"""


def main() -> None:
    raise NotImplementedError


if __name__ == "__main__":
    main()
