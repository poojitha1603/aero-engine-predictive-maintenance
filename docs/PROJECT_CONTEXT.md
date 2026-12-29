# PROJECT CONTEXT (read this first)

> Audience: the four team members **and** any LLM assistant (Claude, ChatGPT, Copilot, ...) that helps us.
> This file is the single source of truth. If code and this file disagree, stop and ask the team lead (Poojitha).

---------------------------------------------------------------------------------------------------

## 1. What we are building (in simple words)

An aircraft engine has many sensors (temperature, pressure, speed ...). As the engine wears out, the sensor values change slowly.
Our system reads the **last 30 flight cycles** of an engine and predicts its **Remaining Useful Life (RUL)** = how many more cycles
it can run before it needs maintenance. Then:

* a **Digital Twin** (a virtual copy of the engine) stores the latest health state,
* an **AI agent** turns the prediction into an action (log, report, maintenance ticket, alert),
* a **dashboard** shows everything, with a colour-coded engine picture.

Title: *Digital Twin-Based Predictive Maintenance for Aero-Engines using Multibranch LSTM*.
Guide: Dr. R. Sivaranjani. Team: Poojitha (lead), Manas, Jayanth, Prasanth.

The idea that makes it special: sensors are split into **4 branches** (temperature, pressure, speed, other). Each branch has its own LSTM,
an **attention** layer decides how much each branch counts, and **XGBoost** makes the final RUL number.

---------------------------------------------------------------------------------------------------

## 2. The data (NASA C-MAPSS, subset FD001) - real facts, already checked

| Fact | Value |
|---|---|
| Files | `train_FD001.txt`, `test_FD001.txt`, `RUL_FD001.txt` (in `data/raw/`, not in git) |
| Columns per row | 26 = unit, cycle, 3 operational settings, 21 sensors |
| Train | 20,631 rows, 100 engines, each run **to failure**; life 128-362 cycles (mean about 206) |
| Test | 13,096 rows, 100 engines, each **cut off before failure** (31-303 cycles recorded) |
| `RUL_FD001.txt` | 100 numbers = true remaining life of test engine 1..100 (min 7, median 86, max 145) |
| Missing values / duplicate rows | none |
| Constant sensors (dropped) | 1, 5, 10, 16, 18, 19 |
| Sensors used | **15** (see section 3) |
| Operational settings | essentially constant in FD001 -> not used |
| Training windows | 20,631 - 100 x 29 = **17,731** (window 30, step 1) |
| Test windows | **100** (last 30 cycles of each test engine) |
| Test engines by true RUL | healthy (>50): 67, caution (20-50): 20, critical (<20): 13 |

Data is **simulated** (not from a real aircraft). We **replay** it cycle by cycle to imitate a live sensor stream. Never say "real flight data".

Sensor P15 only takes two values (21.60 and 21.61) -> it carries almost no information. We keep it, and one ablation run removes it.

How sensors change before failure (training data, healthy RUL>150 vs last 10 cycles): T50 +1.76 %, Ps30 +1.58 %, W31 -1.19 %,
W32 -1.18 %, BPR +1.15 %, htBleed +0.97 %, T30 +0.92 %; P15, Nf, NRf change by less than 0.02 %. (FD001 has ONE fault mode: High-Pressure Compressor wear.)

---------------------------------------------------------------------------------------------------

## 3. The 15 sensors and the 4 branches (ORDER MATTERS)

The last axis of every window `X` (shape `[N, 30, 15]`) follows exactly this order. It is defined once in `src/config.py`.

| Branch | Index in X | Sensors (sensor number) |
|---|---|---|
| temperature | `0:3`  | T24 (2), T30 (3), T50 (4) |
| pressure    | `3:6`  | P15 (6), P30 (7), Ps30 (11) |
| speed       | `6:10` | Nf (8), Nc (9), NRf (13), NRc (14) |
| other       | `10:15`| phi (12), BPR (15), htBleed (17), W31 (20), W32 (21) |

Meaning: T = temperature, P = pressure, N = rotational speed; LPC/HPC = low/high-pressure compressor; LPT/HPT = low/high-pressure turbine.

---------------------------------------------------------------------------------------------------

## 4. The pipeline and the shapes (N = number of windows)

```
raw rows --> RUL label --> min-max scaling --> (outlier check) --> windows 30 x 15
    X [N,30,15] --split by BRANCH_SLICES--> 4 x LSTM(64) --> h_1..h_4 [N,64 each]
    attention (score, softmax) --> alpha [N,4] (sums to 1),  fused z = sum(alpha_k * h_k) [N,64]
    window_stats(X) [N,45]  (last, mean, slope of each of the 15 sensors)
    features F = [z, stats] [N,109] --> XGBoost (50 trees) --> RUL (clipped to 0..125)
    RUL --> status (healthy / caution / critical) --> twin update --> agent action --> dashboard
```

Training is in **two stages**:
1. Train the multibranch network with a temporary output layer `y_hat = Dense(1)(z)` and MSE loss, so that `z` becomes a good summary.
2. Compute `z` for every window with the trained network, join with the 45 statistics, train **XGBoost** on those 109 numbers.

Prediction for a test engine: last 30 cycles -> scale with the SAVED training min/max -> network -> `z`, `alpha` -> XGBoost -> RUL.

---------------------------------------------------------------------------------------------------

## 5. Formulas we use (plain text)

* RUL label (train only): `RUL_raw = C_max - cycle`, `RUL = min(RUL_raw, 125)`. Example: engine 1 has C_max = 192; at cycle 30 -> 162 -> label 125.
* Min-max scaling: `x_norm = (x - x_min) / (x_max - x_min)`, with min/max from the **training** file only.
* LSTM cell (each branch, 64 units): `f = sigmoid(Wf[h,x]+bf)`, `i = sigmoid(Wi[h,x]+bi)`, `C~ = tanh(Wc[h,x]+bc)`, `C = f*C_prev + i*C~`, `o = sigmoid(Wo[h,x]+bo)`, `h = o*tanh(C)`.
* Attention: `e_k = w . h_k + b`, `alpha_k = exp(e_k) / sum_j exp(e_j)`, `z = sum_k alpha_k h_k`.
* XGBoost: `y_hat = F0 + eta * (f_1(x) + ... + f_50(x))`; `F0` = mean training label (about 80.64 for the capped labels), `eta = 0.1`.
* Window statistics: `last = x_30`, `mean = (1/30) sum x_t`, `slope = sum((t-t_mean)(x_t-mean)) / sum((t-t_mean)^2)`.
* Metrics (`d = y_pred - y_true`): `RMSE = sqrt(mean(d^2))`, `MAE = mean(|d|)`, `R2 = 1 - sum((y-y_pred)^2)/sum((y-y_mean)^2)`,
  `PHM score = sum(exp(-d/13)-1) for d<0  +  sum(exp(d/10)-1) for d>=0`. Check value: y_true = 125, y_pred = 102 -> d = -23 -> RMSE 23, MAE 23, PHM term 4.87.
* Drift of a sensor (digital twin): `drift % = (x - healthy_mean) / healthy_mean * 100`.

Full worked example with real numbers (Engine 1): `docs/report/Project_Report_Text.txt`, Appendix A.

---------------------------------------------------------------------------------------------------

## 6. Health status, branch-to-component mapping

| Status | Predicted RUL | Agent action |
|---|---|---|
| healthy  | > 50 cycles   | log only |
| caution  | 20 to 50      | log + report (when the status changes into caution) |
| critical | < 20          | log + report + maintenance ticket + alert (when the status changes into critical) |

(50 and 20 are caution; the thresholds are chosen by us, they are not in the dataset.)

| Branch | Engine components shown in the dashboard diagram |
|---|---|
| temperature | LPC outlet, HPC outlet, LPT outlet |
| pressure | bypass duct, HPC outlet |
| speed | fan and core (high-pressure) shaft |
| other | combustor (fuel flow), bleed air, HPT/LPT cooling |

The branch with the largest `alpha` decides which components are highlighted. Attention is a **hint**, not proof of the physical cause.

---------------------------------------------------------------------------------------------------

## 7. Digital twin

One `EngineTwin` per engine. After every new cycle it stores: engine id, cycle, RUL, status, alpha (4 numbers), anomaly flag, drift of the 15 sensors.
Two simulations: **replay** (play recorded history as a live stream) and **what-if** (run the trained model on a modified window; this is a model
estimate, NOT engine physics - the UI must say so).

## 8. Input validation (before any prediction) and the six test scenarios

Rules: (1) fewer than 30 rows -> `rejected: insufficient_history`; (2) a sensor branch missing -> `rejected: missing_sensor_channels`;
(3) NaN/inf -> `rejected: invalid_values`; (4) a value far outside the training min/max (more than `RANGE_MARGIN` = 50 % of the sensor's range beyond it) -> `flagged` (anomaly), no RUL alert is raised from it.
The margin exists because real test engines can slightly exceed training extremes; all 100 real test windows must be `valid`.

| ID | Scenario | Data | Expected |
|---|---|---|---|
| REQ-001 | Healthy | test engine 1 (true RUL 112) | valid, healthy, log only |
| REQ-002 | Caution | test engine 18 (true RUL 28) | valid, caution, log + report |
| REQ-003 | Critical | test engine 34 (true RUL 7) | valid, critical, report + ticket + alert |
| ERR-001 | Too little history | engine 1, first 20 cycles | rejected, no prediction |
| ERR-002 | Corrupted reading | engine 1 with T50 = 1800.00 (training range 1382.25-1441.49) | flagged, sensor-fault report, no RUL alert |
| ERR-003 | Missing sensors | engine 1 without P15, P30, Ps30 | rejected, no prediction |

Scenario files live in `tests/scenarios/`; the full inputs/outputs are in Appendix D of `docs/report/Project_Report_Text.txt`.

## 9. Agent

Fixed tools (all simulated, all write to `outputs/`): `log_health_status`, `generate_report`, `create_maintenance_ticket`, `send_alert`.
The agent acts on a **change of status** (a critical engine gets ONE ticket and ONE alert, not one per cycle); `log_health_status` runs every cycle.
Rule-based mode always works (no internet, no key). Optional LLM mode uses function calling but may only call these four tools and must fall back
to the rules on any error. Every action is appended to `outputs/audit_log.jsonl`.

## 10. Dashboard (Streamlit)

Pages: Overview (cards + table of engines), Engine Detail (RUL trend, sensor trends, engine diagram, branch weights), What-If, Alerts and Agent Log, About.
Colours: green healthy, yellow caution, red critical. Show a visible note "simulated data replay". Works with `Predictor(dummy=True)` first.

## 11. Evaluation plan (report section 8)

Test = the 100 test engines (last 30 cycles) against `RUL_FD001.txt`. Report RMSE, MAE, R2, PHM score; accuracy by status group; status confusion matrix.
Compare: **A** single-branch LSTM, **B** multibranch + attention (dense output), **C** multibranch + attention + XGBoost (ours), plus a stats-only XGBoost.
Ablation (8 variants): full, no attention (alpha = 0.25), no branching, no XGBoost, no window statistics, without P15, no outlier removal, no RUL cap.

---------------------------------------------------------------------------------------------------

## 12. Decisions already taken (do not change without the whole team)

Framework **TensorFlow/Keras** (functional API) - Python 3.10/3.11 - window 30 - cap 125 - LSTM 64 units, dropout 0.2, Adam 1e-3, batch 64, max 100 epochs,
early stopping patience 5 - XGBoost 50 trees, lr 0.1 - validation split **by engine** (80/20) - seed 42 - thresholds 50/20 - 15 sensors in the fixed order.

## 13. Honesty rules (also for LLMs)

1. Never invent results. A number in a table must come from a script we ran (store the script and the output file).
2. The data is simulated and only FD001 is used. Do not claim anything about real aircraft or other subsets.
3. Literature numbers ([1] R2 0.9376 etc.) are on a different dataset (N-CMAPSS); never compare them directly with our FD001 numbers.
4. The "RUL = 102" in the worked example of the report is an *example*, not a result.
5. We adapt published ideas; we do not claim a new algorithm.

## 14. Where things are

`docs/TASKS.md` (who does what, when) - `docs/tasks/*.md` (step by step per person) - `docs/INTERFACES.md` (exact file formats and function signatures) -
`docs/GIT_WORKFLOW.md` - `docs/LLM_PROMPTS.md` - `docs/report/Project_Report_Text.txt` (full report text, 15,000 words).
