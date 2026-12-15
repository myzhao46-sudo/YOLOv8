"""Predict in original-image pixel coordinates without requiring annotations."""
from pathlib import Path

import torch
import torchvision  # enable the same NMS backend as DetectionValidator
from ultralytics.utils import nms

from . import NAMES
from .data import batches
from .model import infer
from .plugin import for_inference
from .runtime import parser, save, start


def detections(cfg, decoded, samples, conf):
    rows = nms.non_max_suppression(decoded.clone(), conf, cfg["iou"], nc=5, max_det=cfg["max_det"])
    results = []
    for s, boxes in zip(samples, rows):
        xyxy = s.restore(boxes[:, :4])
        keep = (xyxy[:, 2:] > xyxy[:, :2]).all(1)
        boxes = torch.cat([xyxy, boxes[:, 4:]], dim=1)[keep].cpu()
        results.append(boxes)
    return results


def main():
    p = parser(__doc__, plugin=True)
    p.add_argument("--source", type=Path, required=True, nargs="+")
    p.add_argument("--conf", type=float, default=0.25)
    args = p.parse_args()
    cfg, out = start(args)
    model, plugin = for_inference(cfg, args)
    predictions = []
    for samples, b in batches(cfg, args.source, labeled=False):
        decoded, _ = infer(model, b["img"])
        for s, boxes in zip(samples, detections(cfg, decoded, samples, args.conf)):
            predictions.append({"image": s.path.resolve(), "hw": s.shape, "mode": s.mode, "ratio_pad": s.ratio_pad,
                                "boxes": [{"xyxy": row[:4], "confidence": row[4], "class": int(row[5]),
                                           "name": NAMES[int(row[5])]} for row in boxes.tolist()]})
    save(out / "predictions.json", {"smoke_plugin": bool(plugin and plugin.smoke_only), "images": predictions})
    print(f"Predicted {len(predictions)} images -> {out / 'predictions.json'}")


if __name__ == "__main__":
    main()
