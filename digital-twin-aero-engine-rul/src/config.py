"""Single source of truth for every constant in the project.

EVERYONE imports from here. Never hard-code a path, a sensor list, a window size or a threshold anywhere else.
If a value must change, change it here, tell the team, and update docs/PROJECT_CONTEXT.md.
"""
from pathlib import Path

# ------------------------------------------------------------------ paths
ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"              # train_FD001.txt, test_FD001.txt, RUL_FD001.txt (NOT committed to git)
DATA_PROCESSED = ROOT / "data" / "processed"  # .npz files made by the data pipeline (NOT committed)
MODELS_DIR = ROOT / "models"                  # scaler.json, multibranch.keras, baseline.keras, xgb.json
OUTPUTS_DIR = ROOT / "outputs"                # predictions, tables, plots, audit_log.jsonl

# ------------------------------------------------------------------ experiment settings
SEED = 42
WINDOW = 30            # cycles per input window
RUL_CAP = 125          # training label = min(C_max - cycle, 125)
HEALTHY_MIN = 50       # RUL > 50            -> "healthy"
CRITICAL_MAX = 20      # RUL < 20            -> "critical"; 20..50 -> "caution"
STATUSES = ("healthy", "caution", "critical")

# ------------------------------------------------------------------ dataset (NASA C-MAPSS, subset FD001)
COLUMNS = ["unit", "cycle", "op1", "op2", "op3"] + [f"sensor_{i}" for i in range(1, 22)]   # 26 columns
CONSTANT_SENSORS = [1, 5, 10, 16, 18, 19]      # sensor numbers that never change in FD001 -> dropped

# 15 informative sensors: symbol -> sensor number (1..21)
SENSOR_ID = {
    "T24": 2, "T30": 3, "T50": 4,                       # temperature
    "P15": 6, "P30": 7, "Ps30": 11,                     # pressure
    "Nf": 8, "Nc": 9, "NRf": 13, "NRc": 14,             # rotational speed
    "phi": 12, "BPR": 15, "htBleed": 17, "W31": 20, "W32": 21,   # other
}
BRANCHES = {
    "temperature": ["T24", "T30", "T50"],
    "pressure": ["P15", "P30", "Ps30"],
    "speed": ["Nf", "Nc", "NRf", "NRc"],
    "other": ["phi", "BPR", "htBleed", "W31", "W32"],
}
# The last axis of every window X (shape [N, 30, 15]) follows THIS order, group by group.
SENSOR_ORDER = [s for names in BRANCHES.values() for s in names]
SENSOR_COLUMNS = [f"sensor_{SENSOR_ID[s]}" for s in SENSOR_ORDER]      # column names in the raw dataframe
N_FEATURES = len(SENSOR_ORDER)                                          # 15


def _branch_slices():
    out, start = {}, 0
    for name, sensors in BRANCHES.items():
        out[name] = slice(start, start + len(sensors))
        start += len(sensors)
    return out


BRANCH_SLICES = _branch_slices()   # temperature [0:3], pressure [3:6], speed [6:10], other [10:15]
N_BRANCHES = len(BRANCHES)         # 4

# ------------------------------------------------------------------ input validation
RANGE_MARGIN = 0.5     # a reading is 'out of range' only if it is more than 50 % of (max - min) beyond the TRAINING min/max

# ------------------------------------------------------------------ model settings (starting values, tune later)
LSTM_UNITS = 64        # size of every branch summary vector h_k
DROPOUT = 0.2
LEARNING_RATE = 1e-3
BATCH_SIZE = 64
MAX_EPOCHS = 100
PATIENCE = 5           # early stopping
FUSED_DIM = LSTM_UNITS # size of the fused vector z
N_STATS = 3 * N_FEATURES      # window statistics per window: last, mean, slope for each sensor = 45
XGB_INPUT_DIM = FUSED_DIM + N_STATS   # 64 + 45 = 109
XGB_PARAMS = dict(n_estimators=50, learning_rate=0.1, max_depth=4, reg_lambda=1.0, random_state=SEED)

# ------------------------------------------------------------------ simulated-agent tools (names must match src/agent/tools.py)
AGENT_TOOLS = ("log_health_status", "generate_report", "create_maintenance_ticket", "send_alert")
