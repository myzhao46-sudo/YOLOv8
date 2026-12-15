"""Train only the six detachable residual blocks for an explicit number of optimizer steps."""
from collections import Counter
import hashlib
from pathlib import Path
import random
import statistics
import time

import torch
from torch import nn

from .data import batch, label_path, manifest, read
from .model import check_raw, load_base
from .plugin import Plugin
from .runtime import parser, save, sha, start


def digest(tensors):
    result = hashlib.sha256()
    for name, t in sorted(tensors.items()):
        result.update(f"{name}:{t.dtype}:{tuple(t.shape)}".encode())
        result.update(t.detach().contiguous().cpu().numpy().tobytes())
    return result.hexdigest()


def frozen_state(model):
    state = model.state_dict()
    bn = {k: v for k, v in state.items() if k.endswith(("running_mean", "running_var", "num_batches_tracked"))}
    if not bn or any(p.requires_grad or p.grad is not None for p in model.parameters()):
        raise RuntimeError("Base contains gradients, trainable parameters or no BN state")
    if any(m.training for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)):
        raise RuntimeError("A base BN is in training mode")
    return {"state": digest(state), "bn": digest(bn), "context": digest({"pe": model.pe}),
            "tensors": len(state), "bn_buffers": len(bn)}


def sample_order(paths, seed):
    rng = random.Random(seed)
    while True:
        epoch = list(paths)
        rng.shuffle(epoch)
        yield from epoch


def one_step(model, plugin, optimizer, b, clip):
    optimizer.zero_grad(set_to_none=True)
    # Request native training tensors from Detect only. All BN modules stay in eval.
    head = model.model[-1]
    head.training = True
    try:
        raw = model(b["img"])
        check_raw(raw, b["img"])
        losses, terms = model.loss(b, preds=raw)
    finally:
        head.training = False
    loss = losses.sum() / len(b["img"])
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite YOLOE loss")
    loss.backward()
    if any(p.grad is None for p in plugin.parameters()):
        raise RuntimeError("Disconnected adapter parameter")
    grads = torch.stack([
        torch.stack([part.weight.grad.norm() for part in (block.down, block.up)])
        for block in plugin.blocks.values()
    ]).detach()
    norm = nn.utils.clip_grad_norm_(plugin.parameters(), clip, error_if_nonfinite=True)
    if norm.item() == 0:
        raise RuntimeError("No plugin gradient")
    optimizer.step()
    return {"loss": loss.item(), "box_cls_dfl": terms.tolist(), "grad_norm_before_clip": norm.item(),
            "down_up_weight_grad_norms": dict(zip(plugin.blocks, grads.tolist()))}


def train(cfg, model, plugin, paths, steps):
    if steps < 1 or not paths or not plugin.handles or plugin.alpha != 1.0:
        raise ValueError("Training needs images, positive steps and an active alpha=1 plugin")
    before = frozen_state(model)
    initial = {k: v.detach().clone() for k, v in plugin.named_parameters()}
    plugin.train()
    optimizer = torch.optim.AdamW(plugin.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    opt_ids = {id(p) for group in optimizer.param_groups for p in group["params"]}
    if opt_ids != {id(p) for p in plugin.parameters()} or opt_ids & {id(p) for p in model.parameters()}:
        raise RuntimeError("Optimizer isolation failed")
    stream = sample_order(paths, cfg["seed"])
    history = []
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    for i in range(steps):
        begin = time.perf_counter()
        items = [read(cfg, next(stream)) for _ in range(cfg["batch"])]
        b = batch(cfg, items)
        torch.cuda.synchronize()
        loaded = time.perf_counter()
        row = one_step(model, plugin, optimizer, b, cfg["grad_clip"])
        torch.cuda.synchronize()
        done = time.perf_counter()
        row.update(step=i+1, images=[s.path for s in items], images_hw=[s.shape for s in items],
                   gt_counts=dict(Counter(int(c) for c in b["cls"].flatten().tolist())),
                   load_ms=1000*(loaded-begin), compute_ms=1000*(done-loaded), total_ms=1000*(done-begin))
        history.append(row)
        if i < 4 or (i+1) % 50 == 0:
            print(f"step {i+1}/{steps} loss={row['loss']:.5f} grad={row['grad_norm_before_clip']:.5f} "
                  f"total={row['total_ms']:.2f}ms")
    peak = {"allocated_bytes": torch.cuda.max_memory_allocated(), "reserved_bytes": torch.cuda.max_memory_reserved()}
    counts = {int(optimizer.state[p]["step"].item()) for p in plugin.parameters()}
    if counts != {steps}:
        raise RuntimeError(f"Unexpected actual optimizer steps: {counts}")
    deltas = {k: (p.detach()-initial[k]).abs().max().item() for k, p in plugin.named_parameters()}
    if not all(torch.isfinite(p).all() for p in plugin.parameters()) or not max(deltas.values()) > 0:
        raise RuntimeError("Invalid plugin update")
    after = frozen_state(model)
    if after != before:
        raise RuntimeError("Frozen base, BN or class context changed")
    plugin.eval()
    return {"optimizer": "AdamW", "optimizer_steps": steps, "plugin_only_optimizer": True, "history": history,
            "criterion": type(model.criterion).__name__, "loss_classes": model.criterion.nc,
            "loss_gains": [model.args.box, model.args.cls, model.args.dfl],
            "device": str(next(model.parameters()).device), "dtype": str(next(model.parameters()).dtype),
            "parameters": sum(p.numel() for p in plugin.parameters()), "parameter_max_abs_change": deltas,
            "base_before": before, "base_after": after, "base_gradients": 0, "peak": peak,
            "first_step_ms": history[0]["total_ms"],
            "median_step_ms_after_first": statistics.median(r["total_ms"] for r in history[1:]) if steps > 1 else None,
            "mean_step_ms": statistics.mean(r["total_ms"] for r in history)}


def main():
    p = parser(__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    cfg, out = start(args)
    roles = manifest(cfg, args.manifest, fitting=True, smoke=args.smoke)
    if not set(roles.values()) <= {"query", "selected", "replay"} or "query" not in roles.values():
        raise ValueError("Use the fit.csv emitted by build_pool or an explicit query-only list")
    inputs = [{"image": p, "role": r, "sha256": sha(p), "label_sha256": sha(label_path(cfg, p))}
              for p, r in roles.items()]
    if len({s["sha256"] for s in inputs}) != len(inputs):
        raise ValueError("Duplicate image in the fit list")
    save(out / "inputs.json", inputs)
    model = load_base(cfg)
    plugin = Plugin(cfg["sha256"]).install(model)
    stats = train(cfg, model, plugin, list(roles), args.steps)
    if args.smoke:
        from .verification import check_training
        stats["smoke_checks"] = check_training(cfg, model, plugin, list(roles))
    file = out / "plugin.pt"
    plugin.save(file, smoke=args.smoke)
    stats.update(smoke_only=args.smoke, plugin_bytes=file.stat().st_size, plugin_sha256=sha(file),
                 base_bytes=Path(cfg["weights"]).stat().st_size)
    save(out / "training.json", stats)
    print(f"Plugin saved to {file}")


if __name__ == "__main__":
    main()
