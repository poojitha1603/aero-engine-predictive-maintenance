"""One command that builds every processed file.  OWNER: Poojitha (task P4).

    python -m src.data.build_dataset                       # v1: no outlier removal, cap 125, 15 sensors -> data/processed/
    python -m src.data.build_dataset --remove-outliers     # v2
    python -m src.data.build_dataset --no-cap --out data/processed/no_cap                 # ablation variant 8
    python -m src.data.build_dataset --drop-sensor P15 --out data/processed/no_p15        # ablation variant 6 (14 sensors)

Steps: load train/test -> add_rul -> fit_scaler on TRAIN -> apply_scaler -> (outlier mask) -> make_train_windows / make_test_windows
-> split_units -> write train_windows.npz, test_windows.npz, split.json, meta.json (and models/scaler.json for the default variant).
Print the sizes at the end (default variant: 17,731 training windows, 100 test windows).
"""
import argparse
import json
from pathlib import Path

import numpy as np

from src import config
from src.data.load import load_rul, load_split
from src.data.preprocess import (add_rul, apply_scaler, fit_outlier_detector, fit_scaler,
                                 flag_outlier_rows, healthy_baseline, save_scaler)
from src.data.windows import make_test_windows, make_train_windows, split_units


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--remove-outliers", action="store_true")
    parser.add_argument("--no-cap", action="store_true")
    parser.add_argument("--drop-sensor", choices=config.SENSOR_ORDER)
    parser.add_argument("--out", type=Path, default=config.DATA_PROCESSED)
    args = parser.parse_args()

    # a variant must never overwrite the main dataset
    if (args.no_cap or args.drop_sensor) and args.out.resolve() == config.DATA_PROCESSED.resolve():
        parser.error("--no-cap and --drop-sensor need --out DIR")

    train = add_rul(load_split("train"))
    if args.no_cap:
        train["rul"] = train["rul_raw"]
    scaler = fit_scaler(train)
    train_scaled = apply_scaler(train, scaler)
    test_scaled = apply_scaler(load_split("test"), scaler)

    mask = None
    if args.remove_outliers:
        mask = flag_outlier_rows(train_scaled, fit_outlier_detector(train_scaled))
        print(f"outlier rows flagged: {int(mask.sum())}")

    X, y, unit, cycle_end = make_train_windows(train_scaled, mask)
    X_test, test_unit = make_test_windows(test_scaled)
    if args.drop_sensor:
        keep = [i for i, s in enumerate(config.SENSOR_ORDER) if s != args.drop_sensor]
        X, X_test = X[:, :, keep], X_test[:, :, keep]
    # split all engines, so that every variant gets the same split
    train_units, val_units = split_units(train["unit"].to_numpy(), seed=config.SEED)

    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out / "train_windows.npz", X=X, y=y, unit=unit, cycle_end=cycle_end)
    np.savez_compressed(args.out / "test_windows.npz", X=X_test, unit=test_unit,
                        y_true=load_rul().astype(np.float32))
    (args.out / "split.json").write_text(json.dumps(
        {"train_units": train_units.tolist(), "val_units": val_units.tolist(), "seed": config.SEED}))
    (args.out / "meta.json").write_text(json.dumps(
        {"n_train_windows": len(X), "outliers_removed": args.remove_outliers,
         "version": "v2" if args.remove_outliers else "v1"}))

    if args.out.resolve() == config.DATA_PROCESSED.resolve():
        save_scaler(scaler)
        tables = config.OUTPUTS_DIR / "tables"
        tables.mkdir(parents=True, exist_ok=True)
        healthy_baseline(train).to_csv(tables / "healthy_baseline.csv", index=False)

    print(f"train windows: {X.shape}, test windows: {X_test.shape}")


if __name__ == "__main__":
    main()
