"""Run:  python scripts/check_setup.py     Checks Python, libraries and data files. Safe to run at any time."""
import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config  # noqa: E402

REQUIRED = ["numpy", "pandas", "sklearn", "xgboost", "tensorflow", "streamlit", "matplotlib", "pytest"]
OPTIONAL = ["dotenv"]
DATA = {"train_FD001.txt": 20631, "test_FD001.txt": 13096, "RUL_FD001.txt": 100}


def main() -> int:
    ok = True
    v = sys.version_info
    good = (3, 10) <= (v.major, v.minor) <= (3, 11)
    print(f"Python {v.major}.{v.minor}.{v.micro}  " + ("OK" if good else "WARNING: 3.10 or 3.11 is recommended (TensorFlow support)"))
    print("Libraries:")
    for mod in REQUIRED + OPTIONAL:
        try:
            m = importlib.import_module(mod)
            print(f"  {mod:<11} {getattr(m, '__version__', '')}")
        except Exception as e:  # noqa: BLE001
            print(f"  {mod:<11} MISSING ({type(e).__name__})" + ("" if mod in REQUIRED else "  (optional)"))
            ok = ok and mod not in REQUIRED
    print(f"Data files in {config.DATA_RAW}:")
    for name, n in DATA.items():
        p = config.DATA_RAW / name
        if not p.exists():
            print(f"  {name:<16} MISSING  (see data/README.md)")
            ok = False
            continue
        rows = sum(1 for line in open(p) if line.strip())
        flag = "OK" if rows == n else f"WARNING: expected {n} rows"
        print(f"  {name:<16} {rows} rows  {flag}")
        ok = ok and rows == n
    print("\nALL GOOD" if ok else "\nFix the points above, then run this script again.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
