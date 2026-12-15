"""Residual adapters live outside the frozen model and attach to routed block outputs."""
import torch
from torch import nn

from . import NAMES
from .model import TAPS, load_base

VERSION = 1


class Residual(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.down = nn.Conv2d(channels, channels // 4, 1)
        self.up = nn.Conv2d(channels // 4, channels, 1)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x):
        return self.up(nn.functional.silu(self.down(x)))


class Plugin(nn.Module):
    def __init__(self, base_sha256, alpha=1.0):
        super().__init__()
        self.base_sha256 = base_sha256
        self.blocks = nn.ModuleDict({str(i): Residual(c) for i, (_, c, _) in TAPS.items()})
        self.set_alpha(alpha)
        self.handles = []

    def set_alpha(self, alpha):
        if not 0 <= alpha <= 1:
            raise ValueError("alpha must be in [0, 1]")
        self.alpha = float(alpha)

    def _apply_residual(self, layer, inputs, output):
        if self.alpha == 0:
            return output
        return output + self.alpha * self.blocks[str(layer.i)](output)

    def install(self, model):
        if self.handles or getattr(model, "_adapter_installed", False):
            raise RuntimeError("Remove the current plugin before installing another")
        if self.base_sha256 != model.base_sha256:
            raise ValueError("Plugin belongs to a different base")
        if any(p.requires_grad for p in model.parameters()) or model.training:
            raise ValueError("Expected a frozen base in eval mode")
        self.to(next(model.parameters()))
        self.handles = [model.model[i].register_forward_hook(self._apply_residual) for i in TAPS]
        model._adapter_installed = True
        self._owner_id = id(model)
        return self

    def uninstall(self, model):
        if not self.handles or id(model) != self._owner_id:
            raise ValueError("Plugin is not installed on this model")
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        del model._adapter_installed

    def save(self, path, *, smoke):
        payload = {"version": VERSION, "base_sha256": self.base_sha256, "names": NAMES, "layers": TAPS,
                   "alpha": self.alpha, "smoke_only": smoke,
                   "state": {k: v.detach().cpu() for k, v in self.state_dict().items()}}
        with path.open("xb") as f:
            torch.save(payload, f)

    @classmethod
    def load(cls, model, path, *, alpha=None):
        payload = torch.load(path, weights_only=True, map_location="cpu")
        if (payload["version"] != VERSION or payload["layers"] != TAPS or payload["names"] != NAMES
                or payload["base_sha256"] != model.base_sha256):
            raise ValueError("Incompatible plugin version, layers, classes or base SHA256")
        instance = cls(payload["base_sha256"], payload["alpha"] if alpha is None else alpha)
        instance.load_state_dict(payload["state"], strict=True)
        if not all(torch.isfinite(p).all() for p in instance.parameters()):
            raise ValueError("Nonfinite plugin weights")
        instance.smoke_only = payload["smoke_only"]
        return instance.eval().install(model)


def for_inference(cfg, args):
    model = load_base(cfg)
    if args.plugin is None:
        if args.alpha is not None:
            raise ValueError("--alpha requires --plugin")
        return model, None
    return model, Plugin.load(model, args.plugin, alpha=args.alpha)
