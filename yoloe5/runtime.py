"""Shared CLI defaults and local run metadata."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import sys

import numpy as np
import torch
import ultralytics
import yaml

from . import NAMES, ROOT


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False, default=str), encoding="utf-8")


def parser(description, *, plugin=False):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--config", type=Path, default=ROOT / "configs/yoloe5.yaml")
    p.add_argument("--out", type=Path, required=True, help="New output directory")
    if plugin:
        p.add_argument("--plugin", type=Path)
        p.add_argument("--alpha", type=float, help="Override the strength stored in --plugin")
    return p


def configure(path):
    cfg = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    device = torch.device(cfg["device"])
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("A CUDA device is required for this configuration")
    torch.cuda.set_device(device)
    if cfg["imgsz"] < 32 or cfg["imgsz"] % 32 or cfg["batch"] < 1:
        raise ValueError("Expected positive batch and a positive multiple of stride 32")
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    torch.set_num_threads(cfg["threads"])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return cfg


def start(args):
    cfg = configure(args.config)
    out = args.out.resolve()
    if out.is_relative_to(Path(cfg["dataset"]).resolve()):
        raise ValueError("Keep outputs outside the dataset")
    out.mkdir(parents=True, exist_ok=False)
    save(out / "run.json", {
        "arguments": vars(args), "config": cfg, "names": NAMES, "python": sys.executable,
        "torch": torch.__version__, "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(),
        "ultralytics": ultralytics.__version__, "source": ultralytics.__file__,
    })
    return cfg, out
