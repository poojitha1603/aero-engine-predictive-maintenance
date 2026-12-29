# PRASANTH - Digital twin and dashboard owner

**You own:** `src/twin/` (twin state, replay, what-if) and `src/dashboard/` (Streamlit app, engine diagram, demo mode).
**Your promises:** a clickable dashboard on **fake data by day 14** (mid-term demo), the real predictor connected by **day 30**, a rehearsed demo by **day 38**.
You do NOT have to wait for anybody: until the real model exists you work with a **fake predictor**. The dashboard is what the examiners SEE, so it matters a lot - but the logic must stay honest (simulated data, model estimates).
Read first: `docs/PROJECT_CONTEXT.md` (sections 1, 3, 6, 7, 10), `docs/INTERFACES.md` (sections 3 and 5), `docs/GIT_WORKFLOW.md`.

---------------------------------------------------------------------------------------------------

## R1 - Streamlit skeleton with a fake predictor  (day 1-6)

Branch: `feat/prasanth-dashboard-skeleton`.
1. Setup as in the README, then: `streamlit hello` (to see that Streamlit works).
2. **The import problem (very common):** `streamlit run src/dashboard/app.py` does not put the repo root on the Python path, so `from src import config` fails. Put this at the top of `app.py` and (with `parents[3]`) of every file in `pages/`:
   ```python
   import sys
   from pathlib import Path
   sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # pages/*.py: parents[3]
   ```
3. Make a tiny fake predictor inside `src/dashboard/` (or use Poojitha's `Predictor(dummy=True)` when it exists on day 10). It must return exactly the dictionary of `docs/INTERFACES.md` section 3:
   `rul` decreasing with the cycle, `status` from the thresholds in `config` (50 / 20), `alpha` four numbers adding to 1.
4. Create the page files in `src/dashboard/pages/`: `1_Overview.py`, `2_Engine_Detail.py`, `3_What_If.py`, `4_Alerts_and_Agent_Log.py`, `5_About.py` - each with only a title and a placeholder at first. `app.py` = a home page (title, one paragraph, the banner **"Simulated data replay - not a real aircraft"**).
5. Use `st.set_page_config(layout="wide")`, `st.session_state` for the selected engine/cycle, `st.cache_resource` to create the predictor once. Colour constants in one place: healthy `#2e7d32`, caution `#f9a825`, critical `#c62828`.

**Done when:** `streamlit run src/dashboard/app.py` shows 5 pages with the banner and no import error.

---------------------------------------------------------------------------------------------------

## R2 - The `EngineTwin` class  (day 6-12)

Branch: `feat/prasanth-twin`. File: `src/twin/state.py`. Spec: the docstring and `docs/INTERFACES.md` section 5.
1. `__init__(engine_id, baseline=None)`: `baseline` = dictionary `{sensor: healthy_mean}`. If `None`, read `outputs/tables/healthy_baseline.csv` (made by Poojitha, day 7); if it does not exist yet, use this fake baseline so you can continue:
   `{"T24": 642.37, "T30": 1586.92, "T50": 1402.68, "P15": 21.61, "P30": 553.96, "Ps30": 47.35, "Nf": 2388.06, "Nc": 9057.01, "NRf": 2388.05, "NRc": 8138.29, "phi": 521.92, "BPR": 8.42, "htBleed": 392.26, "W31": 38.93, "W32": 23.36}`
   (these are the real healthy averages of the training data).
2. `update(cycle, reading, prediction)`: store the latest values and append a copy of the state to the history list. `drift[s] = (reading[s] - baseline[s]) / baseline[s] * 100` for all 15 sensors.
3. `state()` returns the dictionary of INTERFACES section 5 (add `updated_at` as an ISO time string). `history()` returns the list of states.
4. `tests/test_twin.py`: with reading `T50 = 1427.39` and baseline `1402.68` the drift is `+1.76` (rounded to 2 decimals); history grows by one per update; a prediction with `rul=None` (rejected input) must not crash - keep the previous RUL and store the validation message.

---------------------------------------------------------------------------------------------------

## R3 - Replay simulation and the engine diagram  (day 10-18)

1. `src/twin/simulate.py::replay(engine_df, predictor, start_cycle=30)`: `engine_df` = the rows of ONE engine from `test_FD001.txt` (`load_split("test")`, filter `unit`).
   For each `cycle` from `start_cycle` to the last: `window = engine_df[config.SENSOR_COLUMNS].values[cycle-30:cycle]` (RAW values, the predictor scales), `pred = predictor.predict_window(window, engine_id)`,
   `reading` = the last row as `{symbol: value}`, `twin.update(...)`, `yield twin.state()`. Keep `replay` free of agent code (the dashboard calls the agent).
   Until `load_split` exists (day 3) use a random DataFrame with the same columns.
2. `src/dashboard/engine_diagram.py::draw_engine(alpha, drift, status)` with matplotlib: six rounded rectangles in a row (Fan, LPC, HPC, Combustor, HPT, LPT) inside a long engine outline.
   Rule: all parts light grey; the parts of the branch with the LARGEST alpha are filled with the status colour (mapping in PROJECT_CONTEXT section 6: temperature -> LPC, HPC, LPT; pressure -> HPC; speed -> Fan, HPC; other -> Combustor, HPT, LPT).
   Under the drawing: a small bar chart of the four alpha values and the text "Strongest signal: temperature branch (41 %)". Title: the status in words (not only colour - some people are colour blind).
3. Test the diagram with hand-made inputs for the three statuses and look at the pictures (save examples as `docs/screenshots/diagram_*.png`).

---------------------------------------------------------------------------------------------------

## R4 - Pages "Overview" and "Engine Detail"  (day 12-20)  (still on the fake predictor)

* **Overview:** three cards (use `st.columns` and `st.metric`) for the demo engines 1, 18 and 34 with RUL, status (coloured) and the strongest branch; below, a table of the engines with columns engine, cycle, RUL, status.
* **Engine Detail:** an engine selector; a "Play replay" button that loops through `replay(...)` and updates placeholders (`st.empty()`), with a speed slider (use `time.sleep(0.05-0.5)`); an RUL-versus-cycle line chart; a sensor chart where the user picks sensors (default T50 and Ps30);
  the engine diagram; the four alpha values; an expander showing the twin state as JSON.
* Mid-term demo on **day 14**: Overview + Engine Detail running on fake data is enough.

---------------------------------------------------------------------------------------------------

## R5 - What-if simulation  (day 18-23)

1. `what_if(raw_window, predictor, change)`: copy the window, add the amounts in `change` (for example `{"T50": 10.0}`) to that sensor on ALL 30 rows (column index = `config.SENSOR_ORDER.index(symbol)`), call the predictor for both windows and return
   `{"original": ..., "modified": ..., "delta_rul": modified_rul - original_rul}` (if either is `None`, `delta_rul` is `None`).
2. Page "What-If": pick an engine and a cycle; sliders for T50 and Ps30 (and optional others), range about +/- 3 times the observed standard deviation (compute from the baseline table or simply +/- 30 for T50, +/- 1.0 for Ps30); button "Run"; show original vs modified RUL, the change, and whether the status changes.
3. A **visible note** on the page: "This is a model estimate. It is not calculated from engine physics." (This is also written in the report.) With the fake predictor the result is meaningless - say so in a comment, and re-test with the real model on day 30.

---------------------------------------------------------------------------------------------------

## R6 - Alerts and Agent Log page  (day 21-26)  (needs H6 from Jayanth, day 20)

Show, from `outputs/`: the last rows of `tickets.csv`, `alerts.csv`, `health_log.csv`; the audit log (`audit_log.jsonl`, one JSON per line, newest first) as a table; a list of `reports/*.md` where the user selects one and it is displayed with `st.markdown`.
A "Refresh" button. If a file does not exist yet, show "No entries yet" instead of an error. Agree the exact file formats with Jayanth (`docs/INTERFACES.md` section 5); ask him for sample files on day 15 so you can build the page early.

---------------------------------------------------------------------------------------------------

## R7 - Real predictor and the demo mode  (day 25-30)  (needs H8 from Poojitha, day 24)

1. Change ONE flag (`USE_DUMMY = False`) so the dashboard uses `Predictor()`; fix whatever breaks (column order, caching, speed).
2. **Demo mode** button on the Overview page: replays the three demo engines (1 -> healthy, 18 -> caution, 34 -> critical) one after another through `replay`, and after each step calls `run_agent(state, previous_status)` (Jayanth).
   Keep `previous_status` per engine. Expected result at the end: engine 34 produced exactly **one** ticket and **one** alert; engine 18 one report; engine 1 only log lines. Show these counts on the screen - they are the proof for the examiners.
3. Show the status of each stage on screen while it runs (for example "Window validated", "RUL predicted", "Agent decided: ticket TCK-0001"). A moving system is convincing.

---------------------------------------------------------------------------------------------------

## R8 - Polish, screenshots, demo script, rehearsal  (day 30-38)

1. Clean the layout: consistent colours, readable fonts, no raw Python errors (wrap risky calls in `try/except` and show `st.error("...")` with a clear message).
2. Screenshots for the report and PPT into `docs/screenshots/` (Overview, Engine Detail with the diagram for each status, What-If, Alerts page).
3. Write `docs/DEMO_SCRIPT.md`: a 5-minute story with timings, for example
   0:00 problem (1 min) - 1:00 architecture picture (1 min) - 2:00 Overview and demo mode (1.5 min) - 3:30 engine diagram and attention (1 min) - 4:30 what-if and honest limits (0.5 min) - questions.
   Add the 5 most likely examiner questions and short answers (the project report text has the material).
4. Rehearse the full demo twice with the whole team on a fresh clone, on the laptop that will be used. **Record a screen video** of a good run as a backup in case the live demo fails.

---------------------------------------------------------------------------------------------------

## R9 - Report sections  (day 34-38)

Write **6.6 (Digital twin part)**, **7.4** and **7.6** in the style of `docs/report/Project_Report_Text.txt`, with the screenshots. Keep the sentence "simulated replay, not a real aircraft" and "what-if results are model estimates".

---------------------------------------------------------------------------------------------------

## Using an LLM for your tasks
Paste: `AGENTS.md`, PROJECT_CONTEXT sections 6, 7, 10, the prediction dictionary from INTERFACES section 3, and the page you are building. Ask for one page at a time; ask for code that works with `st.session_state`.
**Common mistakes:** the import path (R1 step 2); recomputing the model at every button click (cache it); heavy loops without placeholders (the page freezes); colour as the only information; no handling of `None` values for rejected inputs;
calling the agent at every cycle without `previous_status` (creates many tickets); showing numbers from the fake predictor in the report.
