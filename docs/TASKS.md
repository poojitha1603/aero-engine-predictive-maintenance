# TASKS - who does what, and when

Plan length: **42 days (6 weeks)** at about 3 hours per person per day (weekends included). If your real deadline is different, keep the ORDER and
scale the day numbers. Estimates below are in "6-hour days" and already include learning time, debugging and code review (about 84 person-days in total).

Detailed step-by-step instructions: `docs/tasks/01_poojitha.md`, `02_manas.md`, `03_jayanth.md`, `04_prasanth.md`.

---------------------------------------------------------------------------------------------------

## 1. Roles (one owner per area, so nobody waits for nobody)

| Person | Role | Owns (folders) | One-line summary |
|---|---|---|---|
| **Poojitha** | Team lead - data and integration | `src/config.py`, `src/data/`, `src/pipeline.py`, `tests/` (integration), repo, report, PPT | Makes the data ready, connects all parts, keeps the plan |
| **Manas** | Deep-learning model owner | `src/models/` | Builds and trains the baseline and the multibranch LSTM with attention |
| **Jayanth** | Prediction, evaluation and agent owner | `src/predict/`, `src/validation.py`, `src/agent/`, `tests/scenarios/` | XGBoost, metrics, all result tables, input validation, AI agent |
| **Prasanth** | Digital twin and dashboard owner | `src/twin/`, `src/dashboard/` | Twin state, simulations, engine diagram, Streamlit dashboard, demo |

Review pairs (every pull request needs one approval): **Poojitha <-> Manas**, **Jayanth <-> Prasanth**. Cross-pair review is welcome.
Everybody also writes the report sections about their own work (so the report matches the code).

---------------------------------------------------------------------------------------------------

## 2. Task list (ID, owner, estimate, due day, depends on)

### Poojitha
| ID | Task | Days | Due | Needs |
|---|---|---|---|---|
| P1 | Create repo, add collaborators, environment, branch rules, issues, share docs | 2 | D2 | - |
| P2 | `load.py`, RUL labels with cap, data checks | 1 | D3 | P1 |
| P3 | Scaler, healthy-baseline table, Isolation Forest outlier detector | 3 | D7 | P2 |
| P4 | Windows, window statistics, engine split, `build_dataset` script with variant options (v1 handoff **D6**) | 2 | D6 | P2 |
| P5 | `Predictor` class: dummy mode (**D10**), real mode (**D24**) | 4 | D24 | J3, M4, J5 |
| P6 | Integration tests, run the 6 scenarios, bug triage | 5 | D32 | P5, J3 |
| P7 | Project management, weekly sync, report assembly, PPT, final release tag | 4 | D42 | all |

### Manas
| ID | Task | Days | Due | Needs |
|---|---|---|---|---|
| M1 | Environment + learn LSTM/attention basics; build both models on random data (shape tests) | 3 | D4 | P1 |
| M2 | Baseline single-branch LSTM: train, save, report numbers | 3 | D9 | P4 |
| M3 | Multibranch LSTM with attention: build and train v1 | 6 | D15 | M1, P4 |
| M4 | Tune, final stage-1 model, `extract_fused`, export `fused_*.npz` (handoff **D20**) | 4 | D20 | M3 |
| M5 | Ablation runs that need a NEW network: no attention, no branching, without P15, no outlier removal, no RUL cap (variants 2, 3, 6, 7, 8) | 4 | D33 | M4, P4 |
| M6 | Report: sections 6.3, 6.4, 8.3 | 2 | D38 | M4 |

### Jayanth
| ID | Task | Days | Due | Needs |
|---|---|---|---|---|
| J1 | `metrics.py` with tests | 2 | D3 | P1 |
| J2 | XGBoost on window statistics only (first baseline) | 2 | D9 | P4, J1 |
| J3 | `validation.py`, 6 scenario files, tests (handoff **D14**) | 3 | D14 | P3 |
| J4 | Agent: four tools, rules, audit log (handoff **D20**) | 5 | D20 | P1 |
| J5 | XGBoost on `[z, stats]`, tuning, feature importance (handoff **D24**) | 3 | D24 | M4, J1 |
| J6 | `evaluate.py`: predictions CSV, tables, plots for report section 8 | 3 | D28 | J5 |
| J7 | Optional LLM mode of the agent (2 d); the 8-row ablation table: variants 4 and 5 from the main models, the others by running XGBoost on Manas's variant files (1 d) | 3 | D33 | J4, J6, M5 |
| J8 | Report: sections 6.5, 8.4 to 8.8 | 2 | D38 | J6 |

### Prasanth
| ID | Task | Days | Due | Needs |
|---|---|---|---|---|
| R1 | Streamlit skeleton with a fake predictor, page layout | 2 | D6 | P1 |
| R2 | `EngineTwin`: state, drift, history | 3 | D12 | P3 (baseline table; use a fake one before) |
| R3 | Replay simulation + 2D engine diagram | 3 | D18 | R2 |
| R4 | Dashboard pages Overview + Engine Detail (still on the fake predictor) | 3 | D20 | R2, R3 |
| R5 | What-if simulation + What-If page | 2 | D23 | R4 |
| R6 | Alerts and Agent Log page | 2 | D26 | J4 |
| R7 | Switch to the real `Predictor`, demo mode (replay of engines 1, 18, 34) | 2 | D30 | P5 |
| R8 | Polish, screenshots, demo script, rehearsal | 2 | D38 | R7 |
| R9 | Report: sections 6.6 (twin), 7.4, 7.6 with screenshots | 1 | D38 | R8 |

---------------------------------------------------------------------------------------------------

## 3. Hand-offs (the moments when one person's output becomes another person's input)

| # | Day | From -> To | What | Where |
|---|---|---|---|---|
| H1 | D2 | Poojitha -> all | repo, environment, `config.py`, docs | GitHub |
| H2 | **D6** | Poojitha -> Manas, Jayanth | `train_windows.npz`, `test_windows.npz`, `split.json`, `scaler.json` | `data/processed/`, `models/` |
| H3 | D10 | Poojitha -> Prasanth, Jayanth | `Predictor(dummy=True)` | `src/pipeline.py` |
| H4 | D14 | Jayanth -> Poojitha | `validate_window` + scenario files | `src/validation.py`, `tests/scenarios/` |
| H5 | **D20** | Manas -> Jayanth | `multibranch.keras`, `fused_*.npz` | `models/`, `data/processed/` |
| H6 | D20 | Jayanth -> Prasanth | agent tools + rules + log formats | `src/agent/` |
| H7 | D24 | Jayanth -> Poojitha | `xgb.json` | `models/` |
| H8 | D24 | Poojitha -> Prasanth | `Predictor` real mode | `src/pipeline.py` |
| H9 | D28 | Jayanth -> all writers | `predictions_test.csv`, tables, plots | `outputs/` |

**Critical path** (a delay here delays the whole project): `P2-P4 (H2)  ->  M2/M3  ->  M4 (H5)  ->  J5 (H7)  ->  P5 real (H8)  ->  R7  ->  demo`.
Everything else can use fake data until the real part arrives. That is why Prasanth and Jayanth start on day 1 with dummies.

---------------------------------------------------------------------------------------------------

## 4. Week by week

| Week | Days | Poojitha | Manas | Jayanth | Prasanth |
|---|---|---|---|---|---|
| 1 | 1-7 | P1 repo + env; P2 load + labels; P3 scaler; **P4 windows (H2 on D6)** | M1 study + shape tests; start M2 when H2 arrives | J1 metrics; J2 stats-only XGBoost | R1 dashboard skeleton; start R2 twin |
| 2 | 8-14 | P3 outliers; P5 dummy `Predictor` (H3 D10); review PRs | M2 baseline done D9; M3 multibranch built, first training | J3 validation + scenarios (H4 D14); start J4 agent | R2 twin done D12; R3 replay + diagram |
| 3 | 15-21 | P5 prepare real mode; update docs | M3 done D15; **M4 tuning + export (H5 D20)** | J4 agent done D20 (H6); start J5 | R3 done D18; R4 pages 1-2; start R5 |
| 4 | 22-28 | P5 real mode (H8 D24); start P6 integration tests | review; help Jayanth debug fused vectors | J5 done D24 (H7); **J6 evaluation (H9 D28)** | R5 what-if; R6 alerts page |
| 5 | 29-35 | P6 finish; collect results for report | M5 ablation (new networks) | J7 LLM mode + XGB ablation | R7 real predictor + demo mode; R8 polish |
| 6 | 36-42 | P7 report + PPT assembly, release tag | M6 report text; help with PPT | J8 report text; final tables | R8/R9 screenshots, demo script, rehearsal |

Milestones: **D14** mid-term demo (dashboard on fake data + baseline results) - **D28** first full end-to-end run - **D36 CODE FREEZE** (only bug fixes) -
**D40 REPORT FREEZE** - **D42** final demo and submission.

---------------------------------------------------------------------------------------------------

## 5. Team rules

* **Standup in the group chat every day** (3 lines): what I did, what I will do, what blocks me. A real call on **Monday and Thursday (20 min)**; kickoff on day 1 (60 min).
* One task = one GitHub **Issue** (copy the ID and title from section 2) = one **branch** = one **pull request**. See `docs/GIT_WORKFLOW.md`.
* Never push to `main`. Never commit data, models (unless final), `.env` or API keys.
* Do not change a signature or a file format from `docs/INTERFACES.md` alone - raise an Issue labelled `interface-change`.
* If you are blocked for more than half a day: write in the group, do not wait silently.
* Every number in the report comes from a script and a saved output file.

### Definition of Done (a task is finished only when ALL are true)
1. The code runs from a clean clone with the command written in the task file.
2. Function docstrings are filled and match `docs/INTERFACES.md`.
3. A test or a printed check proves it works (for example the check value of a metric, the expected array shape).
4. Pull request approved by the review partner and merged; the Issue is closed.
5. The hand-off file/function is announced in the group chat.

---------------------------------------------------------------------------------------------------

## 6. Risks and fallbacks (decide early, do not panic late)

| Risk | Fallback |
|---|---|
| H2 (windows) late | Manas and Jayanth test with random arrays of the right shape (see `INTERFACES.md`) - nobody stops |
| Multibranch model not ready on D21 | Use the baseline LSTM's hidden vector as `z`, so J5 and the pipeline still move; swap in the multibranch model later |
| Multibranch does not beat the baseline | Still a valid project: report the honest numbers and discuss why (the ablation shows it) |
| TensorFlow will not install | Use Python 3.10/3.11, a fresh virtual environment; if still impossible, the team (all four) agree on PyTorch and update the docs the same day |
| No API key / no internet for the LLM agent | Rule-based agent is the default and is enough for the demo; LLM mode is optional (J7) |
| Dashboard behind | Show simpler tables and one engine diagram; the logic (twin, agent) matters more than decoration |
| A person is ill or busy with exams | The review partner takes over the smallest unfinished task; the lead re-plans the same day |
| CPU training too slow | Reduce epochs, keep 64 units, train on engine subsets for tuning, final training once |
