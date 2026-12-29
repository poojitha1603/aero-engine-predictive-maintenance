"""One command that builds every processed file.  OWNER: Poojitha (task P4).

    python -m src.data.build_dataset                       # v1: no outlier removal, cap 125, 15 sensors -> data/processed/
    python -m src.data.build_dataset --remove-outliers     # v2
    python -m src.data.build_dataset --no-cap --out data/processed/no_cap                 # ablation variant 8
    python -m src.data.build_dataset --drop-sensor P15 --out data/processed/no_p15        # ablation variant 6 (14 sensors)

Steps: load train/test -> add_rul -> fit_scaler on TRAIN -> apply_scaler -> (outlier mask) -> make_train_windows / make_test_windows
-> split_units -> write train_windows.npz, test_windows.npz, split.json, meta.json (and models/scaler.json for the default variant).
Print the sizes at the end (default variant: 17,731 training windows, 100 test windows).
"""


def main() -> None:
    raise NotImplementedError


if __name__ == "__main__":
    main()
