"""Load the audited fixed-vocabulary export without changing the vendor implementation."""
import hashlib
from io import BytesIO
from pathlib import Path

import torch
from torch import nn
from ultralytics.cfg import get_cfg
from ultralytics.nn.modules.block import BNContrastiveHead, Bottleneck, C2f, DFL, SPPF
from ultralytics.nn.modules.conv import Concat, Conv
from ultralytics.nn.modules.head import YOLOEDetect
from ultralytics.nn.tasks import YOLOEModel

from . import NAMES

# Layer -> (block, output channels, spatial stride). Verified again by hooks during smoke.
TAPS = {4: ("C2f", 256, 8), 6: ("C2f", 512, 16), 9: ("SPPF", 512, 32),
        15: ("C2f", 256, 8), 18: ("C2f", 512, 16), 21: ("C2f", 512, 32)}


def _fused_method(obj, name):
    # The exporter stored a reference to this one method via a pickle getattr reducer.
    if type(obj) is BNContrastiveHead and name == "forward_fuse":
        return BNContrastiveHead.forward_fuse
    raise ValueError(f"Unexpected checkpoint method {type(obj).__name__}.{name}")


def read_checkpoint(path, expected_sha):
    blob = Path(path).read_bytes()
    if hashlib.sha256(blob).hexdigest() != expected_sha:
        raise ValueError(f"Base SHA256 mismatch: {path}")
    allowed = [YOLOEModel, YOLOEDetect, BNContrastiveHead, Bottleneck, C2f, DFL, SPPF, Concat, Conv,
               nn.MaxPool2d, nn.Conv2d, nn.BatchNorm2d, nn.Upsample, nn.Sequential, nn.ModuleList,
               nn.Identity, nn.SiLU, (_fused_method, "builtins.getattr")]
    with torch.serialization.safe_globals(allowed):
        checkpoint = torch.load(BytesIO(blob), map_location="cpu", weights_only=True)
    model = checkpoint["model"]
    if type(model) is not YOLOEModel or model.names != NAMES or checkpoint.get("ema") is not None:
        raise ValueError("Expected a stripped YOLOEModel with the five configured classes")
    head = model.model[-1]
    if (type(head) is not YOLOEDetect or not head.is_fused or head.end2end or head.export
            or head.nc != 5 or head.no != 69 or head.f != [15, 18, 21]
            or head.stride.tolist() != [8, 16, 32] or [b[-1].out_channels for b in head.cv3] != [5]*3
            or len(head.cv4) != 3 or any(b.forward is not BNContrastiveHead.forward_fuse for b in head.cv4)
            or hasattr(model, "pe") or hasattr(head, "lrpc")):
        raise ValueError("This loader requires the audited, already fused five-channel YOLOEDetect")
    for i, (kind, channels, _) in TAPS.items():
        layer = model.model[i]
        if type(layer).__name__ != kind or layer.cv2.conv.out_channels != channels:
            raise ValueError(f"Unexpected adapter site at layer {i}")
    return model, checkpoint["version"]


def load_base(cfg):
    model, version = read_checkpoint(cfg["weights"], cfg["sha256"])
    head = model.model[-1]
    # YOLOEModel.predict appends a context even for a fused head. forward_head takes nc from
    # its length, while the three verified forward_fuse branches ignore its values entirely.
    model.register_buffer("pe", torch.zeros(1, len(NAMES), head.embed), persistent=False)
    head.shape = None  # rebuild anchors on the actual device, ignoring the exported shape cache
    model.args = get_cfg(overrides={"task": "detect", "imgsz": cfg["imgsz"], "box": 7.5, "cls": 0.5, "dfl": 1.5})
    model.base_sha256 = cfg["sha256"]
    model.export_version = version
    model.requires_grad_(False).eval().float().to(cfg["device"])
    model.stride = head.stride
    # The export saved criterion=None. YOLOEModel.loss only checks hasattr.
    model.criterion = model.init_criterion()
    if model.criterion.nc != 5:
        raise ValueError("Loss is not configured for five classes")
    model.zero_grad(set_to_none=True)
    return model


def check_raw(raw, image):
    n = sum((image.shape[-2] // s) * (image.shape[-1] // s) for s in (8, 16, 32))
    for key, channels in (("scores", 5), ("boxes", 64)):
        t = raw[key]
        if t.shape != (len(image), channels, n) or not torch.isfinite(t).all():
            raise ValueError(f"Invalid detection tensor {key}: {t.shape}")


@torch.no_grad()
def infer(model, x):
    decoded, raw = model(x)
    check_raw(raw, x)
    if decoded.shape != (len(x), 9, raw["scores"].shape[-1]) or not torch.isfinite(decoded).all():
        raise ValueError(f"Unexpected decoded prediction {decoded.shape}")
    return decoded, raw
