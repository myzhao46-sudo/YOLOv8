"""Small-pool baseline: class-aware GT descriptors and exact greedy FL1MI."""
import hashlib
import json
import random

import numpy as np
import torch
from torchvision.ops import roi_align

from . import NAMES
from .data import PREPROCESS, batch, label_path, read
from .model import TAPS, infer
from .runtime import sha

LAYERS = (9, 15, 18, 21)


def unit(tensor):
    length = tensor.norm(dim=-1, keepdim=True)
    if not torch.isfinite(length).all() or (length < 1e-10).any():
        raise ValueError("Invalid or empty-norm descriptor")
    return tensor / length


@torch.no_grad()
def extract(cfg, model, path):
    sample = read(cfg, path)
    captured = {}

    def capture(layer, inputs, output):
        captured[layer.i] = output

    handles = [model.model[i].register_forward_hook(capture) for i in LAYERS]
    try:
        infer(model, batch(cfg, [sample])["img"])
    finally:
        for handle in handles:
            handle.remove()
    image = unit(captured[9].mean((2, 3)))[0]
    pieces = []
    for i in LAYERS[1:]:
        _, c, stride = TAPS[i]
        n = cfg["imgsz"] // stride
        if captured[i].shape != (1, c, n, n):
            raise ValueError(f"Unexpected features at {i}")
        roi = roi_align(captured[i], [sample.boxes.to(image.device)], (3, 3),
                        spatial_scale=1/stride, sampling_ratio=2, aligned=True)
        pieces.append(unit(roi.mean((2, 3))))
    instances = unit(torch.cat(pieces, dim=-1))
    return image.cpu().numpy(), instances.cpu().numpy(), sample.classes.flatten().numpy().astype(np.int64)


def feature(cfg, model, path, cache):
    if getattr(model, "_adapter_installed", False):
        raise ValueError("Extract pool features from the base only")
    signature = [cfg["sha256"], sha(path), sha(label_path(cfg, path)), cfg["imgsz"], PREPROCESS,
                 TAPS, "GAP9-RoIAlign-15-18-21-3x3-s2-aligned-GAP-L2-v1"]
    key = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
    file = cache / f"{key}.npz"
    hit = file.exists()
    if hit:
        with np.load(file, allow_pickle=False) as z:
            g, ins, ids = z["global_vector"], z["instances"], z["classes"]
    else:
        g, ins, ids = extract(cfg, model, path)
        np.savez_compressed(file, global_vector=g, instances=ins, classes=ids)
    if (g.shape != (512,) or ids.ndim != 1 or ins.shape != (len(ids), 1280)
            or not np.isin(ids, list(NAMES)).all() or not np.isclose(np.linalg.norm(g), 1, atol=1e-5)
            or not np.allclose(np.linalg.norm(ins, axis=1), 1, atol=1e-5)):
        raise ValueError(f"Invalid descriptors: {file}")
    return (g, ins, ids), key, hit


def similarity(a, b, target):
    g = max(float(a[0] @ b[0]), 0.0)
    x, y = (z[1][z[2] == target] for z in (a, b))
    if not len(x) or not len(y):
        raise ValueError("Retrieval requires target-class GT in every query and candidate")
    cos = np.maximum(x @ y.T, 0)
    return min(1.0, 0.5*g + 0.25*float(cos.max(1).mean() + cos.max(0).mean()))


def greedy(kernel, relevance, count):
    """sum_i min(max_{j in A} K[i,j], max_q R[i,q]), eta=1."""
    if not 0 < count <= len(kernel):
        raise ValueError("Retrieval budget exceeds the eligible pool or is zero")
    capped = np.minimum(kernel, relevance.max(1, keepdims=True))
    covered = np.zeros(len(kernel))
    selected, gains = [], []
    for _ in range(count):
        scores = np.maximum(capped - covered[:, None], 0).sum(0)
        scores[selected] = -np.inf
        j = int(scores.argmax())
        selected.append(j)
        gains.append(float(scores[j]))
        covered = np.maximum(covered, capped[:, j])
    return selected, gains


def replay(classes, count, target, seed):
    """Favor underrepresented non-target classes, with stable seeded tie-breaking."""
    eligible = {p: set(ids) - {target} for p, ids in classes.items() if set(ids) - {target}}
    if not 0 <= count <= len(eligible):
        raise ValueError("Insufficient eligible history for replay")
    order = sorted(eligible)
    random.Random(seed).shuffle(order)
    seen = {i: 0 for i in NAMES if i != target}
    chosen = []
    for _ in range(count):
        best = max(order, key=lambda p: sum(1/(1+seen[i]) for i in eligible[p]))
        chosen.append(best)
        order.remove(best)
        for i in eligible[best]:
            seen[i] += 1
    return chosen
