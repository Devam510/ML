"""
backend/__init__.py
───────────────────
Sets up sys.path so all routes can import from the project root
(model/, app/predict.py, app/validator.py, app/report.py).
This runs once when the `backend` package is first imported.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent   # CancerDetection/
APP_DIR = ROOT / "app"

for _p in [str(ROOT), str(APP_DIR)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)
