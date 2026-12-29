# Digital Twin-Based Predictive Maintenance for Aero-Engines using Multibranch LSTM

B.Tech final-year project - ANITS, CSE (AI&ML), guide **Dr. R. Sivaranjani**.
Team: **Poojitha** (lead), **Manas**, **Jayanth**, **Prasanth**.

The system reads the last 30 flight cycles of an aircraft engine (15 sensors from the NASA C-MAPSS FD001 simulation data), predicts its **Remaining Useful Life (RUL)** with a
**Multibranch LSTM + attention + XGBoost**, keeps the engine's health in a **digital twin**, lets a simple **AI agent** raise reports, tickets and alerts, and shows everything in a **Streamlit dashboard**.
The data is simulated and replayed cycle by cycle - it is not a real aircraft.

## Start here
| If you are ... | Read |
|---|---|
| everybody, first | `docs/PROJECT_CONTEXT.md` (facts, formulas, decisions) |
| looking for your tasks | `docs/TASKS.md` and your file in `docs/tasks/` (`01_poojitha.md`, `02_manas.md`, `03_jayanth.md`, `04_prasanth.md`) |
| writing code that talks to someone else's code | `docs/INTERFACES.md` |
| new to Git | `docs/GIT_WORKFLOW.md` |
| using an LLM (Claude, ChatGPT, Copilot) | `AGENTS.md` and `docs/LLM_PROMPTS.md` |
| writing the report | `docs/report/` (formatted Word/PDF and the plain-text version) |

## Quick start
```
git clone <repo-url> && cd digital-twin-aero-engine-rul
python -m venv .venv                       # Python 3.10 or 3.11
.venv\Scripts\activate                     # Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
# copy train_FD001.txt, test_FD001.txt, RUL_FD001.txt into data/raw/   (see data/README.md)
python scripts/check_setup.py              # environment + data check
python -m pytest -q                        # tests
python -m src.data.build_dataset           # builds data/processed/*  (after task P4)
streamlit run src/dashboard/app.py         # dashboard (after task R1)
```

## Repository map
```
src/config.py        all constants (paths, sensors, window 30, RUL cap 125, thresholds 50/20, model settings)
src/data/            load, scale, windows, build_dataset                (Poojitha)
src/models/          baseline LSTM, multibranch LSTM + attention        (Manas)
src/predict/         metrics, XGBoost, evaluation                       (Jayanth)
src/validation.py    input checks                                       (Jayanth)
src/agent/           tools, rules, agent                                (Jayanth)
src/pipeline.py      Predictor = the one entry point                    (Poojitha)
src/twin/            engine twin, replay, what-if                       (Prasanth)
src/dashboard/       Streamlit app, engine diagram                      (Prasanth)
tests/               unit + scenario tests         docs/    plan, contracts, report       data/ models/ outputs/   (not in git)
```

## Plan at a glance (42 days)
Week 1 data + dummies - Week 2 baseline, validation, twin - Week 3 multibranch model, agent, dashboard pages - Week 4 XGBoost, evaluation, integration - Week 5 ablation, real predictor in the dashboard, polish - Week 6 report, PPT, rehearsal.
Milestones: **D6** data files - **D14** mid-term demo - **D20** fused vectors - **D28** first end-to-end run - **D36** code freeze - **D40** report freeze - **D42** final demo.

Data: NASA C-MAPSS (Saxena et al., 2008), public research dataset. Not stored in this repository.
