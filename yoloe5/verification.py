"""Smoke-only exact prediction and routing checks. No extra optimization steps."""
from pathlib import Path

import torch

from .data import batches
from .model import TAPS, infer
from .predict import detections


def snapshot(cfg, model, paths):
    from .adapt import digest
    records = []
    for items, b in batches(cfg, paths):
        decoded, raw = infer(model, b["img"])
        boxes = detections(cfg, decoded, items, 0.25)
        records.append({"images": [str(s.path) for s in items],
                        "head_sha256": digest({"boxes": raw["boxes"], "scores": raw["scores"]}),
                        "decoded_sha256": digest({"predictions": decoded}),
                        "nms_sha256": digest({str(i): v for i, v in enumerate(boxes)}),
                        "nms_counts": [len(x) for x in boxes]})
    return records


def check_training(cfg, model, plugin, paths):
    # Snapshot is created before serialization. The other process reads only plugin.pt and base weights.
    active = snapshot(cfg, model, paths)
    plugin.set_alpha(0.0)
    disabled = snapshot(cfg, model, paths)
    plugin.uninstall(model)
    removed = snapshot(cfg, model, paths)
    plugin.set_alpha(1.0)
    if disabled != removed or any(a["head_sha256"] == b["head_sha256"] for a, b in zip(active, removed)):
        raise RuntimeError("Plugin disable, removal or active-output check failed")
    return {"pre_save_active": active, "alpha0_and_uninstalled": removed,
            "alpha0_equals_uninstalled": True, "active_changes_every_batch": True}


@torch.no_grad()
def trace(cfg, model, x):
    refs, seen, branches, route_matches = {}, {}, {}, []
    handles = []

    def output(layer, inputs, result):
        refs[layer.i] = result
        seen[layer.i] = {"module": type(layer).__name__, "from": layer.f, "shape": list(result.shape),
                         "stride": x.shape[-1] // result.shape[-1], "consumers": []}

    def consume(layer, inputs):
        sources = layer.f if isinstance(layer.f, list) else [layer.f]
        values = inputs[0] if isinstance(inputs[0], list) else [inputs[0]]
        for source, value in zip(sources, values):
            index = layer.i-1 if source == -1 else source
            if index in TAPS:
                if refs[index] is not value:
                    raise RuntimeError(f"Feature route mismatch from {index} to {layer.i}")
                seen[index]["consumers"].append(layer.i)
                route_matches.append((index, layer.i))

    def branch(k):
        def capture(layer, inputs, result):
            branches[k] = result
        return capture

    for i, layer in enumerate(model.model):
        if i in TAPS:
            handles.append(layer.register_forward_hook(output))
        handles.append(layer.register_forward_pre_hook(consume))
    for k, layer in enumerate(model.model[-1].cv3):
        handles.append(layer.register_forward_hook(branch(k)))
    try:
        decoded, raw = infer(model, x)
    finally:
        for handle in handles:
            handle.remove()
    expected = [(4,5), (4,14), (6,7), (6,11), (9,10), (9,20), (15,16), (15,22), (18,19), (18,22), (21,22)]
    if sorted(route_matches) != expected:
        raise RuntimeError(f"Unexpected skip routes {route_matches}")
    for i, (kind, c, stride) in TAPS.items():
        size = cfg["imgsz"] // stride
        if seen[i]["module"] != kind or seen[i]["shape"] != [len(x), c, size, size]:
            raise RuntimeError(f"Layer mismatch {seen[i]}")
    direct = torch.cat([branches[k].flatten(2) for k in range(3)], dim=-1)
    if not torch.equal(direct, raw["scores"]):
        raise RuntimeError("Fused scores differ from the three direct classifiers")
    other, other_raw = model(x, tpe=torch.ones_like(model.pe))
    if not torch.equal(decoded, other) or not torch.equal(other_raw["scores"], direct):
        raise RuntimeError("The fixed vocabulary unexpectedly depends on embedding values")
    return {"layers": seen, "decoded_shape": list(decoded.shape), "box_shape": list(raw["boxes"].shape),
            "score_shape": list(direct.shape), "classifier_shapes": [list(branches[i].shape) for i in range(3)],
            "consumers_receive_same_tensor": True, "direct_logits_equal": True, "context_values_invariant": True}


@torch.no_grad()
def export_check(cfg, x):
    """Reproduce the class-count issue using the original model object in memory only."""
    from .model import read_checkpoint
    model, version = read_checkpoint(cfg["weights"], cfg["sha256"])
    model = model.float().eval().to(cfg["device"])
    head = model.model[-1]
    info = {"export_version": version, "model": type(model).__name__, "head": type(head).__name__,
            "parameters": sum(p.numel() for p in model.parameters()), "scale": model.yaml["scale"],
            "fused": head.is_fused, "names": model.names, "head_nc": head.nc, "head_no": head.no,
            "pe_absent": not hasattr(model, "pe"), "default_context": list(model.get_cls_pe(None, None).shape),
            "export_criterion_none": hasattr(model, "criterion") and model.criterion is None}
    try:
        original = model(x)
    except RuntimeError as exc:
        if "size" not in str(exc) and "shape" not in str(exc):
            raise
        info["unpatched_error"] = str(exc)
    else:
        info["unpatched_decoded_shape"] = list(original[0].shape)
    info["unpatched_nc_after_forward"] = head.nc
    return info


def inspect_sample(cfg, sample, boxes):
    import numpy as np
    from PIL import Image
    from ultralytics.utils.patches import imread
    from ultralytics.utils.metrics import box_iou
    from ultralytics.data.augment import LetterBox
    from .data import label_path
    from .runtime import sha

    image = imread(str(sample.path))
    native = LetterBox((cfg["imgsz"], cfg["imgsz"]), auto=False)(image=image)
    if not np.array_equal(sample.pixels.permute(1, 2, 0).numpy(), native[:, :, ::-1]):
        raise RuntimeError("Pixel mismatch with native color decode and LetterBox")
    if sample.mode in ("I;16", "L", "RGBA"):
        with Image.open(sample.path) as im:
            pixels = np.asarray(im)
        if sample.mode == "I;16":
            pixels = (pixels >> 8).astype(np.uint8)
        rgb = pixels[:, :, :3] if pixels.ndim == 3 else np.repeat(pixels[..., None], 3, axis=2)
        if not np.array_equal(rgb, image[:, :, ::-1]):
            raise RuntimeError(f"Pixel conversion changed for {sample.path}")
    diff = (sample.restore(sample.boxes) - sample.original).abs()
    error = float(diff.max()) if diff.numel() else 0
    if error > 0.01:
        raise RuntimeError(f"Round-trip GT error {error}px on {sample.path}")
    h, w = sample.shape
    if (not torch.isfinite(boxes).all() or (boxes[:, :4] < 0).any()
            or (boxes[:, :4] > torch.tensor([w, h, w, h])).any()
            or (boxes[:, 2:4] <= boxes[:, :2]).any() or not set(boxes[:, 5].tolist()) <= set(range(5))):
        raise RuntimeError(f"Invalid original-space detections: {sample.path}")
    best = {}
    for cls in sample.classes.unique().int().tolist():
        gt = sample.original[sample.classes.flatten() == cls]
        pred = boxes[boxes[:, 5] == cls, :4]
        best[cls] = float(box_iou(gt, pred).max()) if len(pred) else 0.0
    return {"image": sample.path, "sha256": sha(sample.path), "label_sha256": sha(label_path(cfg, sample.path)),
            "mode": sample.mode, "hw": sample.shape, "ratio_pad": sample.ratio_pad, "transform_equal": True,
            "gt_count": len(sample.boxes), "gt_roundtrip_max_px": error, "best_same_class_iou": best,
            "detection_count": len(boxes), "original_xyxy_conf_cls": boxes.tolist()}


@torch.no_grad()
def exercise(cfg, model, paths):
    from .plugin import Plugin
    from .runtime import sha
    results = []
    for items, b in batches(cfg, paths):
        x = b["img"]
        decoded, raw = infer(model, x)
        boxes = detections(cfg, decoded, items, 0.25)
        for s, pred in zip(items, boxes):
            results.append(inspect_sample(cfg, s, pred))
        initial = Plugin(cfg["sha256"]).eval().install(model)
        with_zero, zero_raw = infer(model, x)
        initial.uninstall(model)
        if not all(torch.equal(a, b) for a, b in ((decoded, with_zero), (raw["scores"], zero_raw["scores"]),
                                                 (raw["boxes"], zero_raw["boxes"]))):
            raise RuntimeError("Zero-initialized plugin changed output")
    if {r["mode"] for r in results} != {"RGB", "L", "RGBA", "I;16"}:
        raise RuntimeError("The four required pixel modes were not exercised")
    return results


def main():
    import json
    from .adapt import frozen_state
    from .data import manifest
    from .model import load_base
    from .plugin import Plugin
    from .runtime import parser, save, sha, start

    p = parser(__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--adapt", type=Path, required=True)
    args = p.parse_args()
    cfg, out = start(args)
    stats = json.loads((args.adapt / "training.json").read_text(encoding="utf-8"))
    artifact = args.adapt / "plugin.pt"
    if not stats["smoke_only"] or sha(artifact) != stats["plugin_sha256"]:
        raise ValueError("Expected the matching engineering-smoke artifact")
    roles = manifest(cfg, args.manifest, smoke=True)
    fit = json.loads((args.adapt / "inputs.json").read_text(encoding="utf-8"))
    paths = [Path(r["image"]) for r in fit]
    if any(roles[p] == "eval" for p in paths):
        raise ValueError("Evaluation image used in the smoke training loop")
    _, b = next(batches(cfg, list(roles)))
    compatibility = export_check(cfg, b["img"])
    save(out / "export_check.json", compatibility)
    model = load_base(cfg)
    pristine = frozen_state(model)
    if pristine != stats["base_before"] or pristine != stats["base_after"]:
        raise RuntimeError("The frozen model differs from a fresh load")
    routes = trace(cfg, model, b["img"])
    observations = exercise(cfg, model, list(roles))
    for r in observations:
        r["role"] = roles[Path(r["image"])]
    save(out / "inference.json", observations)
    pristine_output = snapshot(cfg, model, paths)
    plugin = Plugin.load(model, artifact)
    active_routes = trace(cfg, model, b["img"])
    active = snapshot(cfg, model, paths)
    plugin.set_alpha(0)
    disabled = snapshot(cfg, model, paths)
    plugin.uninstall(model)
    removed = snapshot(cfg, model, paths)
    checks = stats["smoke_checks"]
    gradients = [r["down_up_weight_grad_norms"] for r in stats["history"]]
    verified = {
        "zero_init_exact": True,
        "routes_preserved_with_active_plugin": routes == active_routes,
        "fresh_process_active_exact": active == checks["pre_save_active"],
        "trained_alpha_zero_exact": disabled == pristine_output == checks["alpha0_and_uninstalled"],
        "uninstalled_exact": removed == pristine_output,
        "all_batches_changed_at_alpha_one": all(a["head_sha256"] != b["head_sha256"]
                                                for a, b in zip(active, pristine_output)),
        "base_and_bn_unchanged": frozen_state(model) == pristine,
        "all_up_gradients_nonzero_first_step": all(x[1] > 0 for x in gradients[0].values()),
        "down_zero_first_step": all(x[0] == 0 for x in gradients[0].values()),
        "all_down_gradients_nonzero_after_first": len(gradients) > 1 and all(
            x[0] > 0 for g in gradients[1:] for x in g.values()),
        "all_plugin_tensors_updated": all(v > 0 for v in stats["parameter_max_abs_change"].values()),
        "base_weight_file_sha_unchanged": sha(cfg["weights"]) == cfg["sha256"],
    }
    info = {"checks": verified, "probe": routes, "context_shape": list(model.pe.shape),
            "independent_reload": active, "reference": pristine_output,
            "count": len(observations), "gt_roundtrip_max_px": max(r["gt_roundtrip_max_px"] for r in observations),
            "class_best_iou": {c: max(r["best_same_class_iou"].get(c, 0) for r in observations) for c in range(5)},
            "detected_at_025": sum(r["detection_count"] for r in observations),
            "base_plus_plugin_bytes": artifact.stat().st_size + Path(cfg["weights"]).stat().st_size}
    save(out / "verification.json", info)
    if not all(verified.values()):
        raise RuntimeError(f"Smoke failures: {[k for k, v in verified.items() if not v]}")
    print(f"Fresh-process verification passed on {len(paths)} fit and {len(roles)} probe images -> {out}")


if __name__ == "__main__":
    main()
