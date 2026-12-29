# AGENTS.md - instructions for AI coding assistants (and a quick map for humans)

## Project in one paragraph
Student final-year project: **Digital Twin-Based Predictive Maintenance for Aero-Engines using Multibranch LSTM**. Input: a window of 30 cycles x 15 sensors from NASA C-MAPSS **FD001** (simulated data).
Model: 4 LSTM branches (temperature, pressure, speed, other) + attention -> fused vector -> XGBoost -> Remaining Useful Life (RUL). Around it: a digital twin (state, drift, replay, what-if),
a rule-based AI agent (log / report / ticket / alert) and a Streamlit dashboard. Team: Poojitha (lead, data + integration), Manas (models), Jayanth (XGBoost, evaluation, validation, agent), Prasanth (twin + dashboard).

## Read before you write code
`docs/PROJECT_CONTEXT.md` (facts, formulas, decisions) - `docs/INTERFACES.md` (file formats, shapes, signatures) - `docs/TASKS.md` and `docs/tasks/<person>.md` (the task you are helping with).

## Setup and commands
```
python -m venv .venv && .venv\Scripts\activate        # Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
python scripts/check_setup.py                         # environment + data check
python -m pytest -q                                   # all tests
streamlit run src/dashboard/app.py                    # dashboard (run from the repo root)
```
Python 3.10/3.11, TensorFlow/Keras (functional API), scikit-learn, XGBoost, Streamlit, pandas, NumPy.

## Repo map
`src/config.py` constants (ONLY place for paths, sensor lists, window, cap, thresholds) - `src/data/` loading, scaling, windows - `src/validation.py` - `src/models/` baseline + multibranch -
`src/predict/` metrics, XGBoost, evaluation - `src/pipeline.py` `Predictor` (single entry point) - `src/twin/` - `src/agent/` - `src/dashboard/` - `tests/` - `docs/` - `data/` `models/` `outputs/` (not in git).

## Rules for code
1. Import constants from `src.config`; never hard-code paths, sensor orders, 30, 125, 50, 20, 15.
2. Last axis of every window is `config.SENSOR_ORDER` (temperature 0:3, pressure 3:6, speed 6:10, other 10:15).
3. Do not change a function signature, a file name, an array shape or a dictionary key from `docs/INTERFACES.md`. If it must change, say so and stop: it needs a team decision (Issue label `interface-change`).
4. Scale with the saved TRAIN min/max only. Split train/validation by ENGINE, never by window. Seed 42 everywhere. Choose hyper-parameters on validation data, never on the test data.
5. Style: PEP 8, type hints, short docstrings, small functions, `pathlib`, no global state, no network calls in tests, no new dependency without asking.
6. Every new function comes with a pytest test or an assert-based check that uses the check values from the task file.
7. Keep diffs small (one task = one pull request). Never touch files owned by someone else without telling them.
8. Never read, print, log or commit secrets (`.env`, API keys).

## Rules for text and results (honesty)
* The data is **simulated** and only FD001 is used. Never write "real flight data" or claim results for other datasets or real aircraft.
* Never invent a result. A number appears only if a script printed it and the output file is saved. Unknown -> write `[TO BE FILLED AFTER EXPERIMENTS]`.
* Literature numbers (R2 0.9376 etc.) are from N-CMAPSS and must not be compared with our FD001 numbers.
* Attention weights are a hint, not proof of a physical cause. What-if results are model estimates, not physics. Health thresholds 50/20 are our choice.
* Explain things in simple English when asked; students must be able to understand the code they commit.
