"""Local five-class YOLOE implementation. Keep imported code and runtime settings isolated."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "ultralytics"
sys.path.insert(0, str(VENDOR))
(ROOT / "runs" / "settings").mkdir(parents=True, exist_ok=True)
os.environ.update(YOLO_CONFIG_DIR=str(ROOT / "runs" / "settings"), YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import ultralytics

if Path(ultralytics.__file__).resolve() != (VENDOR / "ultralytics" / "__init__.py").resolve():
    raise ImportError(f"Expected worktree Ultralytics, got {ultralytics.__file__}")

NAMES = {0: "ship", 1: "airplane", 2: "oil_tank", 3: "harbor", 4: "airport"}
