"""Select annotated auxiliaries and replay from explicitly separated, small pools."""
import csv
from pathlib import Path
import time

import numpy as np

from . import NAMES, ROOT
from .data import labels, manifest
from .model import load_base
from .retrieval import feature, greedy, replay, similarity
from .runtime import parser, save, sha, start


def check_unique(roles):
    seen = {}
    for p in roles:
        digest = sha(p)
        if digest in seen:
            raise ValueError(f"Repeated image bytes across rows: {seen[digest]} and {p}")
        seen[digest] = p


def build(cfg, args, out):
    roles = manifest(cfg, args.manifest, smoke=args.smoke, fitting=True)
    if not set(roles.values()) <= {"query", "candidate", "history", "eval"}:
        raise ValueError("Expected query/candidate/history and optional eval rows")
    check_unique(roles)
    target = args.target
    ids = {p: set(map(int, labels(cfg, p)[:, 0])) for p in roles if roles[p] != "eval"}
    query = sorted(p for p in ids if roles[p] == "query")
    pool = sorted(p for p in ids if roles[p] == "candidate" and target in ids[p])
    if not query or any(target not in ids[p] for p in query) or not 0 < args.select <= len(pool):
        raise ValueError("Need target-labeled queries and enough target-labeled candidates")
    history = replay({p: ids[p] for p in ids if roles[p] == "history"}, args.replay, target, cfg["seed"])
    cache = ROOT / "runs" / ("smoke_cache" if args.smoke else "pool_cache")
    cache.mkdir(exist_ok=True, parents=True)
    model = load_base(cfg)
    begin = time.perf_counter()
    vectors, records = {}, []
    for path in query + pool:
        vectors[path], key, hit = feature(cfg, model, path, cache)
        records.append({"image": path, "key": key, "hit": hit, "instances": len(vectors[path][1])})
    feature_time = time.perf_counter() - begin
    begin = time.perf_counter()
    def sim(i, j):
        return similarity(vectors[i], vectors[j], target)
    relevance = np.array([[sim(i, j) for j in query] for i in pool])
    kernel = np.eye(len(pool))
    for i, path in enumerate(pool):
        for j in range(i):
            kernel[i, j] = kernel[j, i] = sim(path, pool[j])
    indices, gains = greedy(kernel, relevance, args.select)
    selected = [pool[i] for i in indices]
    select_time = time.perf_counter() - begin
    with (out / "fit.csv").open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["role", "image"])
        for role, paths in (("query", query), ("selected", selected), ("replay", history)):
            writer.writerows((role, p.relative_to(Path(cfg["dataset"]).resolve()).as_posix()) for p in paths)
    save(out / "selection.json", {"smoke_only": args.smoke, "target": NAMES[target], "queries": query,
         "eligible_candidates": pool, "selected": selected, "gains": gains, "query_similarities": relevance.tolist(),
         "replay": history, "cache": cache, "features": records, "dimensions": [512, 1280],
         "features_s": feature_time, "selection_s": select_time, "isolation": "path and raw SHA256 only"})
    print(f"Query {len(query)}, selected {len(selected)}, replay {len(history)} -> {out / 'fit.csv'}")


def main():
    p = parser(__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--target", type=int, required=True, choices=NAMES)
    p.add_argument("--select", type=int, required=True)
    p.add_argument("--replay", type=int, required=True)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    cfg, out = start(args)
    build(cfg, args, out)


if __name__ == "__main__":
    main()
