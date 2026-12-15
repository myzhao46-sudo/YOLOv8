"""Explicit role manifests and one pixel/box transform for all four entry points."""
import csv
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch
import yaml
from ultralytics.data.augment import LetterBox
from ultralytics.utils import ops

from . import NAMES

ROLES = {"query", "candidate", "history", "selected", "replay", "eval"}
PREPROCESS = "opencv-color-rgb-u8-letterbox-centered-scaleup-v1"


def manifest(cfg, file, *, smoke=False, fitting=False):
    root = Path(cfg["dataset"]).resolve()
    meta = yaml.safe_load((root / "data.yaml").read_text(encoding="utf-8-sig"))
    names = meta["names"]
    mapping = dict(enumerate(names)) if isinstance(names, list) else {int(k): v for k, v in names.items()}
    if meta["nc"] != len(NAMES) or mapping != NAMES:
        raise ValueError(f"Wrong five-class mapping: {mapping}")
    roles = {}
    with file.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            role = row["role"]
            p = (root / row["image"]).resolve()
            path = p.relative_to(root).parts
            if len(path) < 3 or path[0] != "images" or role not in ROLES or p in roles:
                raise ValueError(f"Invalid or repeated manifest entry {row}")
            split = path[1].lower()
            if smoke and split != "val":
                raise ValueError("Engineering smoke is restricted to val")
            if fitting and role != "eval" and (split == "test" or (split == "val" and not smoke)):
                raise ValueError(f"Held-out data cannot enter the training pool: {p}")
            roles[p] = role
    if not roles:
        raise ValueError("Empty manifest")
    return roles


def label_path(cfg, path):
    root = Path(cfg["dataset"]).resolve()
    return (root / "labels" / path.relative_to(root / "images")).with_suffix(".txt")


def labels(cfg, path):
    file = label_path(cfg, path)
    rows = []
    for n, line in enumerate(file.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        c, x, y, w, h = map(float, line.split())
        if not (c in NAMES and 0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1
                and min(x-w/2, y-h/2, 1-x-w/2, 1-y-h/2) >= -2e-6):
            raise ValueError(f"Invalid five-class label at {file}:{n}")
        rows.append((c, x, y, w, h))
    return torch.tensor(rows, dtype=torch.float32).reshape(-1, 5)


@dataclass
class Sample:
    path: Path
    mode: str
    shape: tuple
    ratio_pad: tuple
    pixels: torch.Tensor
    classes: torch.Tensor
    original: torch.Tensor
    boxes: torch.Tensor

    def restore(self, xyxy):
        return ops.scale_boxes(self.pixels.shape[-2:], xyxy.clone(), self.shape, self.ratio_pad)


def read(cfg, path, *, labeled=True):
    blob = path.read_bytes()
    with Image.open(BytesIO(blob)) as im:
        mode = im.mode
        if mode not in {"RGB", "RGBA", "L", "I;16"}:
            raise ValueError(f"Unaudited pixel format {mode}: {path}")
        if mode == "RGBA" and im.getchannel("A").getextrema() != (255, 255):
            raise ValueError(f"Non-opaque alpha requires explicit compositing: {path}")
    # Match the repository IMREAD_COLOR path: replicated grayscale, uint16 high byte, opaque alpha dropped.
    bgr = cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Unreadable image {path}")
    h, w = bgr.shape[:2]
    size = cfg["imgsz"]
    padded = LetterBox((size, size), auto=False, scaleup=True, center=True)(image=bgr)
    rgb = torch.from_numpy(np.ascontiguousarray(padded[:, :, ::-1])).permute(2, 0, 1)
    gain = min(size / w, size / h)
    pad = ((size - round(w * gain)) // 2, (size - round(h * gain)) // 2)
    gt = labels(cfg, path) if labeled else torch.empty((0, 5))
    original = ops.xywhn2xyxy(gt[:, 1:], w, h)
    boxes = ops.xywhn2xyxy(gt[:, 1:], w*gain, h*gain, *pad)
    return Sample(path, mode, (h, w), ((gain, gain), pad), rgb, gt[:, 0:1], original, boxes)


def batch(cfg, samples):
    size = cfg["imgsz"]
    dev = cfg["device"]
    return {
        "img": torch.stack([s.pixels for s in samples]).to(dev, dtype=torch.float32).div_(255),
        "cls": torch.cat([s.classes for s in samples]).to(dev),
        "bboxes": (ops.xyxy2xywh(torch.cat([s.boxes for s in samples])) / size).to(dev),
        "batch_idx": torch.cat([torch.full((len(s.boxes),), i) for i, s in enumerate(samples)]).to(dev),
        "ori_shape": [s.shape for s in samples], "ratio_pad": [s.ratio_pad for s in samples],
        "im_file": [str(s.path) for s in samples],
    }


def batches(cfg, paths, *, labeled=True):
    for i in range(0, len(paths), cfg["batch"]):
        items = [read(cfg, p, labeled=labeled) for p in paths[i:i+cfg["batch"]]]
        yield items, batch(cfg, items)
