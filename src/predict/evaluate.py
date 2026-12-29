"""Evaluation on the 100 test engines; produces the tables of report section 8.  OWNER: Jayanth (task J6).

Usage (target):  python -m src.predict.evaluate
Writes: outputs/predictions_test.csv with columns
    unit, y_true, y_pred, status_true, status_pred, alpha_temperature, alpha_pressure, alpha_speed, alpha_other
and outputs/tables/*.csv (accuracy, accuracy by status, status confusion matrix, comparison, ablation), outputs/plots/*.png
"""


def main() -> None:
    raise NotImplementedError


if __name__ == "__main__":
    main()
