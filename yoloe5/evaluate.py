"""Evaluate only explicit eval rows using the native detection validator and AP implementation."""
from pathlib import Path

import torch
from ultralytics.models.yolo.detect.val import DetectionValidator

from . import NAMES
from .data import batches, manifest
from .model import infer
from .plugin import for_inference
from .runtime import parser, save, start


@torch.no_grad()
def evaluate(cfg, model, paths, out):
    if not paths:
        raise ValueError("The manifest needs at least one eval row")
    options = {k: cfg[k] for k in ("imgsz", "conf", "iou", "max_det", "batch")}
    validator = DetectionValidator(save_dir=out, args={**options, "plots": False, "task": "detect"})
    validator.device = next(model.parameters()).device
    validator.data = {"val": None}
    validator.init_metrics(model)
    for _, b in batches(cfg, paths):
        decoded, _ = infer(model, b["img"])
        validator.update_metrics(validator.postprocess(decoded), b)
    if validator.seen != len(paths):
        raise RuntimeError("Not all images reached the validator")
    metrics = validator.metrics
    metrics.process(plot=False)
    keys = ("precision", "recall", "AP50", "AP50_95")
    per_class = {}
    for c, name in NAMES.items():
        per_class[name] = {"images": int(metrics.nt_per_image[c]), "instances": int(metrics.nt_per_class[c]),
                           **dict.fromkeys(keys)}
    for idx, c in enumerate(metrics.ap_class_index):
        per_class[NAMES[int(c)]].update(zip(keys, map(float, metrics.class_result(idx))))
    return {"images": paths, "settings": options, "classes": per_class,
            "mean_over_present_classes": dict(zip(keys, map(float, metrics.mean_results())))}


def main():
    p = parser(__doc__, plugin=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    cfg, out = start(args)
    roles = manifest(cfg, args.manifest, smoke=args.smoke)
    model, plugin = for_inference(cfg, args)
    stats = evaluate(cfg, model, [p for p, role in roles.items() if role == "eval"], out)
    stats["smoke_only"] = args.smoke or bool(plugin and plugin.smoke_only)
    save(out / "metrics.json", stats)
    print(f"Evaluated {len(stats['images'])} images -> {out / 'metrics.json'}")


if __name__ == "__main__":
    main()
