# INTERFACES - the contract between team members

Four people work in parallel, so we agree on **file names, array shapes, function names and dictionary keys** now.
If you must change anything here: open an Issue with label `interface-change`, get all four thumbs-up, update this file in the SAME pull request.

Conventions: arrays are NumPy `float32` unless stated; `N` = number of windows; all paths come from `src/config.py`; sensor order = `config.SENSOR_ORDER`;
branch order = `config.BRANCHES` = temperature, pressure, speed, other; unit (engine) numbers start at 1.

---------------------------------------------------------------------------------------------------

## 1. Files (who writes -> who reads)

| File | Written by | Read by | Content |
|---|---|---|---|
| `data/raw/*_FD001.txt` | everyone downloads | Poojitha | raw C-MAPSS files (see `data/README.md`) |
| `models/scaler.json` | Poojitha | everyone | `{"T24": {"min": 641.21, "max": 644.53}, ...}` for the 15 sensors, fitted on TRAIN only |
| `data/processed/train_windows.npz` | Poojitha | Manas, Jayanth | `X [N,30,15]`, `y [N]` (capped RUL), `unit [N] int32`, `cycle_end [N] int32` |
| `data/processed/test_windows.npz` | Poojitha | Manas, Jayanth, Prasanth | `X [100,30,15]`, `unit [100]` (1..100), `y_true [100]` (from RUL_FD001.txt, NOT capped) |
| `data/processed/split.json` | Poojitha | Manas, Jayanth | `{"train_units": [...80 ints], "val_units": [...20 ints], "seed": 42}` |
| `data/processed/<variant>/...` | Poojitha | Manas | same files for the ablation datasets: `python -m src.data.build_dataset --out data/processed/no_p15 --drop-sensor P15` (also `--no-cap`, `--remove-outliers`) |
| `data/processed/meta.json` | Poojitha | everyone | `{"n_train_windows": 17731, "outliers_removed": false, "version": "v1"}` (update on every re-export) |
| `outputs/tables/healthy_baseline.csv` | Poojitha | Prasanth, Jayanth | columns `sensor, healthy_mean, near_failure_mean, change_pct` (raw units, 15 rows) |
| `models/baseline.keras` | Manas | Jayanth | trained single-branch LSTM |
| `models/multibranch.keras` | Manas | Poojitha, Jayanth | trained model with outputs `[y_hat, z, alpha]` |
| `data/processed/fused_train.npz`, `fused_val.npz`, `fused_test.npz` | Manas | Jayanth | `Z [N,64]`, `alpha [N,4]`, `y [N]`, `unit [N]` (test: `y` = y_true) |
| `models/xgb.json`, `models/xgb_stats_only.json` | Jayanth | Poojitha, Prasanth | XGBoost models |
| `outputs/predictions_test.csv` | Jayanth | Prasanth, Poojitha | see section 4 |
| `outputs/tables/*.csv`, `outputs/plots/*.png` | Jayanth (+ Manas for ablation rows) | report writers | tables of report section 8 |
| `outputs/audit_log.jsonl` | agent tools (Jayanth) | Prasanth | one JSON object per line, section 5 |
| `outputs/health_log.csv`, `tickets.csv`, `alerts.csv`, `reports/*.md` | agent tools (Jayanth) | Prasanth | see section 5 |
| `tests/scenarios/*.json` | Jayanth | Poojitha | the six test scenarios |

---------------------------------------------------------------------------------------------------

## 2. Function signatures (all stubs exist in `src/`)

```python
# src/data/load.py                                     (Poojitha)
load_split(split: str = "train") -> pd.DataFrame        # 26 columns config.COLUMNS
load_rul() -> np.ndarray                                # shape (100,), int
# src/data/preprocess.py                               (Poojitha)
add_rul(df) -> pd.DataFrame                             # adds rul_raw, rul (capped at 125)
fit_scaler(train_df) -> dict ; apply_scaler(df, scaler) -> pd.DataFrame ; save_scaler(s) ; load_scaler() -> dict
fit_outlier_detector(train_df_scaled) -> IsolationForest ; flag_outlier_rows(df_scaled, detector) -> np.ndarray[bool]
# src/data/windows.py                                  (Poojitha)
make_train_windows(df_scaled, outlier_mask=None) -> (X, y, unit, cycle_end)
# src/data/build_dataset.py  (python -m src.data.build_dataset [--remove-outliers] [--no-cap] [--drop-sensor P15] [--out DIR])
make_test_windows(df_scaled) -> (X, unit)
window_stats(X) -> np.ndarray                           # [N,45] = [last(15), mean(15), slope(15)]
split_units(units, val_frac=0.2, seed=42) -> (train_units, val_units)
# src/validation.py                                    (Jayanth)
validate_window(window, scaler, sensors=None) -> ValidationResult(status, reason, anomaly)
# src/models/baseline.py, multibranch.py               (Manas)
build_baseline(window=30, n_features=15, units=64) -> keras.Model
build_multibranch(window=30, units=64) -> keras.Model   # outputs [y_hat (N,1), z (N,64), alpha (N,4)]
extract_fused(model, X, batch_size=256) -> (Z, alpha)
# src/predict/metrics.py, xgb_stage.py, evaluate.py    (Jayanth)
rmse, mae, r2, phm_score (y_true, y_pred) -> float ; status_from_rul(rul) -> "healthy"|"caution"|"critical"
build_features(Z, stats) -> [N,109] ; train_xgb(F_tr, y_tr, F_val, y_val, params=None) ; predict_xgb(model, F) -> clipped [0,125]
# src/pipeline.py                                      (Poojitha)  <- the ONLY thing twin/agent/dashboard call
Predictor(dummy=False).predict_window(raw_window, engine_id=0) -> dict          # section 3
# src/twin/state.py, simulate.py                       (Prasanth)
EngineTwin(engine_id, baseline=None) .update(cycle, reading, prediction) / .state() / .history()
replay(engine_df, predictor, start_cycle=30) -> generator of twin states ; what_if(raw_window, predictor, change) -> dict
# src/agent/*.py                                       (Jayanth)
decide(state, previous_status=None) -> [(tool_name, kwargs)] ; run_agent(state, previous_status=None, use_llm=False) -> list of executed actions
log_health_status / generate_report / create_maintenance_ticket / send_alert
# src/dashboard/engine_diagram.py                      (Prasanth)
draw_engine(alpha, drift, status) -> matplotlib Figure
```

---------------------------------------------------------------------------------------------------

## 3. The prediction dictionary (output of `Predictor.predict_window`)

Input `raw_window`: UNSCALED NumPy array `[rows >= 30, 15]` in `config.SENSOR_ORDER` (the last 30 rows are used).

```json
{
  "engine_id": 34,
  "validation": {"status": "valid", "reason": "", "anomaly": false},
  "rul": 8.3,
  "status": "critical",
  "alpha": {"temperature": 0.41, "pressure": 0.22, "speed": 0.19, "other": 0.18},
  "anomaly": false
}
```

* `validation.status` is `"valid"`, `"flagged"` or `"rejected"`.
* `rejected` -> `rul`, `status`, `alpha` are `null`.
* `flagged` (value outside training range) -> `rul`, `status`, `alpha` are `null` and `anomaly` is `true` (we do not trust a prediction made from corrupted data).
* `status` comes from `status_from_rul(rul)`; `alpha` values sum to 1 (rounded to 4 decimals). The numbers above are an example, not a result.

## 4. `outputs/predictions_test.csv`

Header: `unit,y_true,y_pred,status_true,status_pred,alpha_temperature,alpha_pressure,alpha_speed,alpha_other` - 100 rows, `unit` 1..100.

## 5. Twin state, agent action, logs

Twin state (`EngineTwin.state()`):
```json
{"engine_id": 34, "cycle": 203, "rul": 8.3, "status": "critical",
 "alpha": {"temperature": 0.41, "pressure": 0.22, "speed": 0.19, "other": 0.18},
 "anomaly": false, "drift": {"T50": 1.75, "Ps30": 1.88, "W31": -0.78},
 "validation": {"status": "valid", "reason": "", "anomaly": false}, "updated_at": "2025-01-01T10:00:00"}
```
(`drift` lists all 15 sensors, in percent.)

Agent action returned by `run_agent` and stored in the audit log (one JSON object per line in `outputs/audit_log.jsonl`):
```json
{"time": "2025-01-01T10:00:01", "tool": "create_maintenance_ticket", "engine_id": 34,
 "args": {"urgency": "high", "reason": "RUL 8.3 < 20; strongest branch: temperature"}, "result": {"ticket_id": "TCK-0001"}}
```
Other logs: `health_log.csv` (`time,engine_id,rul,status`), `tickets.csv` (`ticket_id,time,engine_id,urgency,reason`), `alerts.csv` (`time,engine_id,channel,message`),
`reports/engine_<id>_cycle_<c>.md` (plain-language report).

## 6. Scenario file format (`tests/scenarios/<ID>.json`)

```json
{"id": "REQ-003", "engine": 34, "source": "test_FD001.txt", "window_rows": "last 30",
 "expected": {"validation": "valid", "status": "critical", "tools": ["log_health_status", "generate_report", "create_maintenance_ticket", "send_alert"]}}
```
For ERR-001..003, `expected.validation` is `rejected` or `flagged` and `expected.tools` is `[]` (rejected) or `["generate_report"]` (flagged). The tests build the window from the real data
(and modify it as described in section 8 of PROJECT_CONTEXT.md); they must not need a trained model for the validation cases.
