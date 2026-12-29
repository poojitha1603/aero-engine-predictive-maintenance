# POOJITHA - Team Lead: data pipeline and integration

**You own:** `src/config.py`, `src/data/`, `src/pipeline.py`, integration tests, the GitHub repo, the report assembly and the PPT.
**Your promise to the team:** the data files exist on **day 6** (hand-off H2), a dummy `Predictor` exists on **day 10** (H3), the real one on **day 24** (H8).
Read first: `docs/PROJECT_CONTEXT.md`, `docs/INTERFACES.md`, `docs/GIT_WORKFLOW.md`.

---------------------------------------------------------------------------------------------------

## P1 - Repo, environment, issues  (day 1-2)

1. On GitHub create a **private** repository `digital-twin-aero-engine-rul`. Do not add a README there (we have one).
2. On your laptop, unzip the starter package, then:
   ```
   cd digital-twin-aero-engine-rul
   git init -b main
   git add .
   git commit -m "chore: starter repository (docs, config, module stubs)"
   git remote add origin https://github.com/<your-username>/digital-twin-aero-engine-rul.git
   git push -u origin main
   ```
3. **Add collaborators:** GitHub repo -> Settings -> Collaborators -> Add people -> Manas, Jayanth, Prasanth (their GitHub usernames). They must accept the e-mail invitation.
4. **Protect `main`:** Settings -> Branches -> Add rule for `main` -> tick "Require a pull request before merging" and "Require approvals: 1".
5. **Labels:** `task`, `bug`, `blocked`, `interface-change`, `report`. **Milestones:** Week 1 ... Week 6 (due on days 7, 14, 21, 28, 35, 42).
6. **Issues:** create one Issue per task of `docs/TASKS.md` section 2 (title = `P2 - load.py, RUL labels, data checks`, assignee = owner, milestone = week of the due day,
   body = copy the steps from the person's task file). Create a GitHub **Project** board with columns To do / In progress / In review / Done and add all issues.
7. **Everybody sets up** (send this in the group chat):
   ```
   git clone <repo-url> && cd digital-twin-aero-engine-rul
   python -m venv .venv                      # Python 3.10 or 3.11
   .venv\Scripts\activate                    # Windows      (Mac/Linux:  source .venv/bin/activate)
   pip install -r requirements.txt
   python tests/test_config.py               # must print:  config OK
   python scripts/check_setup.py             # checks Python, libraries and the 3 data files
   ```
8. Put the three data files into `data/raw/` on every laptop (see `data/README.md`). Run the kickoff call (60 min): read PROJECT_CONTEXT together, everyone shows `config OK`.

**Done when:** all four laptops print `config OK`, the 3 teammates can open a branch and push, issues and board exist.

---------------------------------------------------------------------------------------------------

## P2 - Load the data and make the RUL labels  (day 2-3)

Branch: `feat/poojitha-load-data`.
1. `src/data/load.py::load_split`: `pd.read_csv(path, sep=r"\s+", header=None, names=config.COLUMNS)`. Raise a clear `FileNotFoundError` when the file is missing.
   `load_rul`: read `RUL_FD001.txt` -> `np.ndarray` of 100 ints.
2. `src/data/preprocess.py::add_rul`: `C_max = df.groupby("unit")["cycle"].transform("max")`; `rul_raw = C_max - cycle`; `rul = rul_raw.clip(upper=config.RUL_CAP)`.
3. Write `tests/test_data.py` (skip the tests with `pytest.skip` if `data/raw` is empty). Assertions that MUST pass:
   * train shape `(20631, 26)`, test shape `(13096, 26)`, no NaN, units are 1..100.
   * unit 1 has `C_max == 192`; at cycle 30: `rul_raw == 162` and `rul == 125`.
   * about 39 % of train rows have `rul_raw >= 125` (between 0.38 and 0.41).
   * `load_rul()` has 100 values, min 7, max 145.

**Done when:** `python -m pytest tests/test_data.py -q` passes on your laptop. Open a PR (reviewer: Manas).

---------------------------------------------------------------------------------------------------

## P3 - Scaler, healthy-baseline table, outlier detector  (day 3-7)

Branch: `feat/poojitha-scaler-outliers`.
1. `fit_scaler(train_df)`: for each symbol in `config.SENSOR_ORDER`, take the column `sensor_<id>` of the TRAIN data and store `min` and `max`. `apply_scaler`: `(x - min) / (max - min)`.
   Save with `save_scaler` to `models/scaler.json`. **Never fit the scaler on test data.**
2. Checks: after scaling the training data, every sensor has min 0.0 and max 1.0. Raw limits you should see: T24 min 641.21, max 644.53 (so T24 = 641.82 -> 0.1837); P15 min 21.60, max 21.61.
3. **Healthy-baseline table** `outputs/tables/healthy_baseline.csv` (Prasanth needs it for the twin; before it exists he uses fake numbers): from the RAW train data, for each sensor compute the mean over
   rows with `rul_raw > 150` (5,607 rows) and over rows with `rul_raw < 10` (1,000 rows), and `change_pct = (near - healthy) / healthy * 100`. Check: T50 healthy 1402.68, near-failure 1427.39, +1.76 %.
4. Outliers: `fit_outlier_detector` = `IsolationForest(n_estimators=100, contamination=0.01, random_state=config.SEED)` fitted on the SCALED train sensors; `flag_outlier_rows` returns a boolean array.
   Print how many rows are flagged (about 1 % = roughly 200). Save this number: Manas and the report need it.

**Done when:** `models/scaler.json` exists, the baseline table matches the check values, PR merged. Tell the group on **day 4** that the scaler is ready.

---------------------------------------------------------------------------------------------------

## P4 - Windows, statistics, split, export  (day 4-6)  >>> hand-off H2 <<<

Branch: `feat/poojitha-windows`.
1. `make_train_windows(df_scaled, outlier_mask=None)`: for each unit (sorted by cycle) take the 15 columns `config.SENSOR_COLUMNS`; for every end cycle `c = 30 .. C_max` the window is rows `c-30 .. c-1`;
   label `y` = `rul` at the last row; keep `unit` and `cycle_end`. Skip windows that contain a flagged row. Use `float32`.
   **Check:** without outliers `X.shape == (17731, 30, 15)`, `y.shape == (17731,)`, `X.min() >= 0`, `X.max() <= 1`, `y.max() == 125`.
2. `make_test_windows`: for each of the 100 test units take the LAST 30 rows. Check `X.shape == (100, 30, 15)`. `y_true` comes from `load_rul()` (not capped).
3. `window_stats(X)` -> `(N, 45)`: `[last(15), mean(15), slope(15)]`. Vectorised slope: `t = np.arange(30) - 14.5; slope = (t[None,:,None] * (X - X.mean(1, keepdims=True))).sum(1) / (t**2).sum()`.
   **Tests:** a constant window has slope 0; a window equal to `t` has slope 1; `last` equals `X[:, -1, :]`.
4. `split_units(units, val_frac=0.2, seed=42)`: `np.random.RandomState(seed).permutation(unique_units)`, first 80 = train, last 20 = validation, both sorted. Same call -> same result.
5. `src/data/build_dataset.py`: runs everything and writes `train_windows.npz`, `test_windows.npz`, `split.json`, `meta.json` (and `models/scaler.json`) exactly as in `docs/INTERFACES.md`.
   Options: `--remove-outliers`, `--no-cap`, `--drop-sensor P15`, `--out DIR` (they are needed later for the ablation study; implement them now, it is only a few `if`s).
6. Run `python -m src.data.build_dataset`. Zip or share the `data/processed/*` files and `models/scaler.json` with Manas and Jayanth (Google Drive is fine; they are not in git) **and** merge the code. Announce **H2 on day 6**.

**Done when:** the shapes above are printed, tests pass, Manas and Jayanth confirm they can load the files.
After outlier removal is validated (day 7-10) build **v2** (`--remove-outliers`), update `meta.json`, and tell Manas that N has changed (everyone must read N from the file, never hard-code 17731).

---------------------------------------------------------------------------------------------------

## P5 - The `Predictor` (the single entry point)  (dummy day 8-10, real day 20-24)

Branch: `feat/poojitha-predictor`. Everybody else calls ONLY `Predictor.predict_window`, so the output dictionary must follow `docs/INTERFACES.md` section 3 exactly.
1. **Dummy mode (H3, day 10):** `Predictor(dummy=True)` needs no model. Rule: `rul = max(0, 125 - 0.6 * (number_of_rows - 30))` (any decreasing rule), `alpha = {"temperature": 0.4, "pressure": 0.2, "speed": 0.2, "other": 0.2}`,
   status via `status_from_rul` (Jayanth's J1 - until it exists use a local copy with the same thresholds). Return the full dictionary. Prasanth and Jayanth build against this.
2. **Real mode (day 20-24):** `__init__` loads `models/scaler.json`, `models/multibranch.keras` (custom layers must be imported first!), `models/xgb.json`.
   `predict_window(raw_window, engine_id)`:
   1. `validate_window` (Jayanth's J3). If `rejected` -> return the dict with `rul/status/alpha = None`. If `flagged` -> same, plus `anomaly = True`.
   2. take the last 30 rows; scale with the saved scaler (write a helper that scales a NumPy array in `config.SENSOR_ORDER`);
   3. `extract_fused` -> `Z`, `alpha` (shape `[1,64]`, `[1,4]`); `window_stats` -> `[1,45]`; `build_features` -> `[1,109]`; `predict_xgb` -> `rul` (clipped);
   4. `status_from_rul`; return the dictionary (`alpha` as a dict keyed by branch name, rounded to 4 decimals).
3. Tests (`tests/test_pipeline.py`): dummy mode returns all keys; real mode on test engine 34 returns `status` in the three allowed values and `alpha` sums to 1 (+/- 1e-4); a window with 20 rows is rejected.
4. Speed check: one prediction should take well under a second (print the time).

**Done when:** Prasanth's dashboard runs with your dummy on day 10; in real mode the three real engines (1, 18, 34) give a dictionary without errors.

---------------------------------------------------------------------------------------------------

## P6 - Integration tests and bug triage  (day 24-32)

1. `tests/test_scenarios.py`: for each file in `tests/scenarios/` (from J3) build the window from the real data (and apply the modification described in the file), call `Predictor`, then the agent (J4) with `previous_status=None`,
   and assert the expected validation, status and tools. The three ERR cases must pass even without trained models.
2. Full run: replay test engine 34 through the twin and the agent (Prasanth's `replay`): exactly ONE ticket and ONE alert must be created for the whole replay (not one per cycle).
3. Keep a bug list (GitHub issues with label `bug`), assign each bug to the owner of that module, check the fix, close it.
4. Run everything from a **fresh clone** on a second laptop (follow README only). Fix the README where it was unclear.

**Done when:** `python -m pytest -q` is green on a fresh clone and the demo path works end to end.

---------------------------------------------------------------------------------------------------

## P7 - Project management, report, PPT, release  (all 42 days)

* **Every Monday/Thursday call (20 min):** each person says done / next / blocked. Update the project board. If a due day is missed, apply the fallback table in `docs/TASKS.md` section 6 the same day.
* **Merging:** the author merges after the reviewer approves. You merge everything that touches `config.py`, `docs/` and `requirements.txt`.
* **Report (from day 30):** start from `docs/report/Project_Report_Restructured.docx` (formatted) and `Project_Report_Text.txt` (same text). Sections marked `[TO BE FILLED AFTER EXPERIMENTS]` get the real numbers from `outputs/tables/*.csv`
  (from Jayanth, day 28). Collect each person's section (Manas 6.3/6.4/8.3, Jayanth 6.5/8.4-8.8, Prasanth 6.6/7.4/7.6) and merge. Change the text wherever the final code differs from the plan (for example hyperparameters in Table 8.1).
  Never leave a number without a source file.
* **PPT (day 34-38):** problem, existing system and limitations, proposed architecture, data and sensor groups, results tables, dashboard screenshots, limitations and future work, references.
* **Release:** day 36 code freeze; day 40 report freeze; day 41 tag `git tag -a v1.0 -m "final submission"` and `git push origin v1.0`; commit the final small model files with `git add -f models/*.keras models/xgb.json models/scaler.json`.

---------------------------------------------------------------------------------------------------

## How to use an LLM for your tasks
Paste into the chat: `AGENTS.md`, `docs/PROJECT_CONTEXT.md` section 2-5, the signatures of the functions you are writing (from `docs/INTERFACES.md`) and the exact check values above. Ask for small functions with tests, then run them yourself.
Templates are in `docs/LLM_PROMPTS.md`. **Common mistakes:** fitting the scaler on test data; wrong sensor order (always use `config.SENSOR_COLUMNS`); windows crossing from one engine to the next; hard-coding 17731; committing data or `.env`.
