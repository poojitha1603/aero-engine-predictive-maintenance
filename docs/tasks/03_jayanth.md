# JAYANTH - Prediction, evaluation and AI-agent owner

**You own:** `src/predict/` (metrics, XGBoost, evaluation), `src/validation.py`, `src/agent/`, `tests/scenarios/`.
**Your promises:** metrics on **day 3**, validation + scenarios on **day 14** (H4), agent on **day 20** (H6), final XGBoost on **day 24** (H7), all result tables on **day 28** (H9).
You produce every number that goes into report section 8, so **your scripts and output files are the evidence for the whole project**.
Read first: `docs/PROJECT_CONTEXT.md` (sections 5-9, 11), `docs/INTERFACES.md`, `docs/GIT_WORKFLOW.md`.

---------------------------------------------------------------------------------------------------

## J1 - Metrics and status mapping  (day 1-3)  (no data needed)

Branch: `feat/jayanth-metrics`. File: `src/predict/metrics.py` (pure NumPy). Formulas are in PROJECT_CONTEXT section 5.
1. Implement `rmse`, `mae`, `r2`, `phm_score`, `status_from_rul` (thresholds from `config.HEALTHY_MIN`, `config.CRITICAL_MAX`).
2. `tests/test_metrics.py` - these check values MUST pass:
   * `rmse([125], [102]) == 23` and `mae([125], [102]) == 23`
   * `phm_score([125], [102]) == pytest.approx(math.exp(23/13) - 1)` (= 4.87, early prediction, divisor 13)
   * `phm_score([100], [110]) == pytest.approx(math.exp(10/10) - 1)` (= 1.72, late prediction, divisor 10)
   * `r2([1,2,3], [1,2,3]) == 1`
   * `status_from_rul`: 50.1 -> `healthy`, 50 -> `caution`, 20 -> `caution`, 19.9 -> `critical`
3. Merge fast (day 3): Manas (M2) and Poojitha (dummy predictor) import it.

---------------------------------------------------------------------------------------------------

## J2 - XGBoost on window statistics only  (day 6-9)  (needs H2)

Branch: `feat/jayanth-xgb-stats`. This is a cheap, useful first model and an extra row in the comparison table.
1. Load `train_windows.npz`, `split.json`; split windows by ENGINE like Manas. Compute `stats = window_stats(X)` (Poojitha's function, shape `[N,45]`).
2. `train_xgb(F_train, y_train, F_val, y_val)` using `xgboost.XGBRegressor(**config.XGB_PARAMS, early_stopping_rounds=5)` and `fit(..., eval_set=[(F_val, y_val)])`. `predict_xgb` clips to `[0, 125]`.
3. Evaluate on the 100 test windows (stats of `test_windows.npz`) against `y_true`. Print RMSE, MAE, R2, PHM. Save the model to `models/xgb_stats_only.json` and the numbers to `outputs/xgb_stats_only_metrics.json`.

**Done when:** the three files exist and you posted the numbers in the group (honest, even if mediocre).

---------------------------------------------------------------------------------------------------

## J3 - Input validation and the six scenarios  (day 8-14)  >>> hand-off H4 <<<

Branch: `feat/jayanth-validation`. Needs `models/scaler.json` (P3, day 4).
1. `validate_window(window, scaler, sensors=None)` in `src/validation.py`, rules in order (first failing rule wins):
   1. fewer than 30 rows -> `rejected`, `"insufficient_history: 30 cycles required, 20 received"`;
   2. columns missing (`sensors` list given shorter than 15, or `window.shape[1] != 15`) -> `rejected`, `"missing_sensor_channels: pressure branch incomplete"` (name the branch(es) from `config.BRANCHES`);
   3. NaN or inf -> `rejected`, `"invalid_values"`;
   4. a value outside `[min - m*(max-min), max + m*(max-min)]` with `m = config.RANGE_MARGIN` (0.5), using the scaler limits -> `flagged`, `anomaly=True`, `"T50 = 1800.0 is outside the training range"`;
   5. otherwise `valid`.
2. **Important acceptance check:** build the raw last-30 window of ALL 100 real test engines (from `data/raw/test_FD001.txt`, columns `config.SENSOR_COLUMNS`) and assert that every one is `valid`.
   If some are flagged, the margin is too small: tell Poojitha before changing `RANGE_MARGIN`.
3. Scenario files `tests/scenarios/REQ-001.json ... ERR-003.json` (format in `docs/INTERFACES.md` section 6; the six scenarios are in PROJECT_CONTEXT section 8). How to build the windows from real data:
   * REQ-001/002/003: the last 30 rows of test engines 1, 18, 34 (true RUL 112, 28, 7);
   * ERR-001: first 20 rows of engine 1;
   * ERR-002: last 30 rows of engine 1 with the LAST row's `T50` set to `1800.0` (T50 is index 2 in `config.SENSOR_ORDER`);
   * ERR-003: last 30 rows of engine 1 with the three pressure columns removed (shape `(30, 12)`, pass `sensors=` without P15, P30, Ps30).
4. `tests/test_validation.py`: the six validation results (valid, valid, valid, rejected, flagged, rejected) and the 100-engines check. None of these tests may need a trained model.
5. Tell Poojitha that the report wording must say "far outside the training range (more than 50 % of the sensor range beyond the training minimum or maximum)".

---------------------------------------------------------------------------------------------------

## J4 - The AI agent: tools, rules, audit log  (day 12-20)  >>> hand-off H6 <<<

Branch: `feat/jayanth-agent`. Needs nothing trained: test with hand-made `state` dictionaries (format in `docs/INTERFACES.md` section 5).
1. **Tools** (`src/agent/tools.py`) - all simulated, all write under `config.OUTPUTS_DIR` (read this value when the function is called, so tests can point it to a temporary folder):
   * `log_health_status(engine_id, rul, status)` -> append a row to `health_log.csv` (`time,engine_id,rul,status`);
   * `generate_report(engine_id, state)` -> write `reports/engine_<id>_cycle_<c>.md` from a TEMPLATE (no LLM needed): title, engine and cycle, RUL, status, the strongest branch (largest `alpha`) with the engine parts of its branch
     (PROJECT_CONTEXT section 6), the three sensors with the largest absolute `drift`, a recommended action sentence per status, and the footer "Model estimate on simulated data";
   * `create_maintenance_ticket(engine_id, urgency, reason)` -> new row in `tickets.csv`, ids `TCK-0001`, `TCK-0002`, ... (count the existing rows);
   * `send_alert(engine_id, message, channel="app")` -> row in `alerts.csv`. It must NEVER contact a real service.
   * Every tool also appends a JSON line to `audit_log.jsonl` (format in INTERFACES section 5).
2. **Rules** (`src/agent/rules.py`, `decide(state, previous_status=None)`): exactly the table in the docstring: act on a CHANGE of status. First look (`previous_status=None`) counts as a change.
   critical -> log, report, ticket (urgency `high`), alert; caution -> log, report; healthy -> log. Flagged input -> report only (reason "sensor fault"), no ticket, no alert. Rejected input -> no tool, one audit entry.
3. `run_agent(state, previous_status=None, use_llm=False)`: executes `decide(...)`, returns the list of executed actions (tool, args, result).
4. `tests/test_agent.py` (use `tmp_path` and `monkeypatch.setattr(config, "OUTPUTS_DIR", tmp_path)`):
   * critical state, `previous_status=None` -> 4 tool calls, 1 ticket, 1 alert, 4 lines in the audit log;
   * the same critical state with `previous_status="critical"` -> only `log_health_status`;
   * caution after healthy -> log + report; flagged -> only a report, 0 tickets, 0 alerts; rejected -> 0 tools and 1 audit entry.
5. Announce H6 to Prasanth (the "Alerts and Agent Log" page reads your CSV/JSONL files).

---------------------------------------------------------------------------------------------------

## J5 - XGBoost on `[z, stats]`  (day 20-24)  >>> hand-off H7 <<<

Branch: `feat/jayanth-xgb-final`. Needs `fused_train.npz`, `fused_val.npz`, `fused_test.npz` from Manas (H5, day 20).
1. `build_features(Z, stats)` -> `[N,109]` (`stats = window_stats(X)` from the same windows; check that `unit` order of the two files is identical).
2. Tune on the VALIDATION set only (at most 8 runs): `max_depth` in 3, 4, 5, 6; `learning_rate` in 0.05, 0.1; keep 50 trees at first (the plan), maybe up to 100 if validation clearly improves - log it in `outputs/xgb_tuning_log.csv`.
3. Train the final model, save `models/xgb.json`, write feature importance (gain) to `outputs/tables/xgb_feature_importance.csv` with readable names (`z_0 ... z_63`, `last_T24`, `mean_T24`, `slope_T24`, ...).
4. Test **once**: RMSE, MAE, R2, PHM on the 100 test windows. Post the comparison in the group: stats-only XGBoost (J2), baseline LSTM (M2), multibranch dense output, multibranch + XGBoost.
5. Announce H7 to Poojitha (she builds the real `Predictor` from `xgb.json`).

---------------------------------------------------------------------------------------------------

## J6 - Evaluation script and the report tables  (day 22-28)  >>> hand-off H9 <<<

`python -m src.predict.evaluate` must recreate everything from the saved models, in one command:
1. `outputs/predictions_test.csv` (columns in INTERFACES section 4; `alpha_*` from the multibranch model).
2. Tables in `outputs/tables/`: `accuracy.csv` (Table 8.6), `accuracy_by_status.csv` (8.7, groups from the TRUE RUL: 67 / 20 / 13 engines), `status_confusion.csv` (8.8), `comparison.csv` (8.9: baseline, multibranch dense, multibranch + XGBoost, stats-only XGBoost),
   `mean_alpha_by_status.csv` (average attention weights per true-status group - good material for the discussion), plus the numbers of early (`d<0`) and late (`d>0`) predictions.
3. Plots in `outputs/plots/`: predicted vs true RUL (with the diagonal), histogram of the errors, errors sorted by true RUL. Axis labels and titles in plain English.
4. Everything is deterministic (seed 42). Print the final tables in the terminal as well.
5. Tell all report writers on day 28 where the files are.

---------------------------------------------------------------------------------------------------

## J7 - Optional LLM mode and the ablation table  (day 26-33)

1. **Ablation table (1 day, required):** `outputs/tables/ablation.csv` with the 8 variants of PROJECT_CONTEXT section 11. Variants 4 (no XGBoost: use the network's `y_hat`) and 5 (XGBoost on `z` only) come from the main models.
   Variants 2, 3, 6, 7, 8 come from Manas's folders `data/processed/variants/<name>/fused_*.npz` (M5): train XGBoost with the SAME parameters and evaluate. Columns: `variant, rmse, mae, r2, phm`.
2. **LLM mode (2 days, optional - only after everything else works):** in `agent.py`, if `use_llm=True`: read the key from `.env` with `python-dotenv` (**never commit it**), send a short JSON summary of the state and the 4 tool definitions (function calling),
   execute ONLY tools in `config.AGENT_TOOLS`, limit to one call per status change, and on ANY exception, timeout or unknown tool fall back to `rules.decide`. Test with a fake LLM function (no network in tests).
   The rule-based agent stays the default for the demo. If there is no key or no internet, the demo must still work.

---------------------------------------------------------------------------------------------------

## J8 - Report sections  (day 34-38)

Write **6.5** (XGBoost: real settings), **8.4** (accuracy), **8.5** (baselines), **8.6** (ablation), **8.8** (discussion, using the real numbers; also say honestly when the result is not what we hoped). Fill Tables 8.6-8.12 from your CSV files; never type a number by hand.
Send the text and the tables to Poojitha.

---------------------------------------------------------------------------------------------------

## Using an LLM for your tasks
Paste: `AGENTS.md`, PROJECT_CONTEXT sections 5-9, the stub file you are filling, and the check values above. Ask for tests first, then the code.
**Common mistakes:** choosing parameters by the test result (use validation); mixing up the order of `Z` and `stats` rows (check `unit`); forgetting to clip predictions to `[0, 125]`; a validation margin that flags real test engines;
an agent that creates a ticket at every cycle; real network calls inside tests; committing the API key.
