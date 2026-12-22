"""Held-out place-recognition benchmark (E1-E4).

For each method: thresholds are calibrated on the VALIDATION split (FPR <= 1% on val
pairs) and then applied unchanged to every test split. Test splits are only read here.
Uncertainty: cluster bootstrap over mazes (pairs from one maze are correlated).
"""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from labyrinth.datasets.place_pairs import SplitData, fixed_eval_pairs
from labyrinth.evaluation import baselines as B
from labyrinth.evaluation.metrics import (
    average_precision_score,
    binary_metrics,
    per_kind_rates,
    retrieval_recall_at_k,
    threshold_at_fpr,
)

EVAL_SPLITS = ("test_id", "test_struct", "test_size", "test_appearance")
SPLIT_PAIR_SEEDS = {"val": 1500, "test_id": 3000, "test_struct": 4000, "test_size": 5000,
                    "test_appearance": 6000, "test_odom_noise": 7000}
RENDER_SEED = 77  # deterministic sensor noise for evaluation renders


def cluster_bootstrap_ap(scores: np.ndarray, labels: np.ndarray, groups: np.ndarray, n_boot: int = 200, seed: int = 0):
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    by_g = {g: np.flatnonzero(groups == g) for g in ug}
    stats = []
    for _ in range(n_boot):
        pick = rng.choice(ug, size=len(ug), replace=True)
        idx = np.concatenate([by_g[g] for g in pick])
        y = labels[idx]
        if 0 < y.sum() < len(y):
            stats.append(average_precision_score(y, scores[idx]))
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


class Method:
    """name, category, and a function split -> (pair scores fn, frame embeddings or None)."""

    def __init__(self, name: str, category: str, pair_fn: Callable[[SplitData, Any], np.ndarray],
                 emb_fn: Callable[[SplitData], np.ndarray] | None = None):
        self.name, self.category, self.pair_fn, self.emb_fn = name, category, pair_fn, emb_fn


def build_methods(train: SplitData, checkpoints: list[str], device: str = "cpu",
                  include_baselines: bool = True) -> list[Method]:
    methods: list[Method] = []
    cache: dict[tuple[str, str], np.ndarray] = {}

    def cached_emb(key: str, fn):
        def get(d: SplitData) -> np.ndarray:
            k = (key, d.split)
            if k not in cache:
                cache[k] = fn(d)
            return cache[k]
        return get

    if checkpoints:
        import torch

        from labyrinth.models.inference import embed_split, pair_probabilities
        from labyrinth.training.checkpoints import load_checkpoint

        for ck in checkpoints:
            model, meta = load_checkpoint(ck, device)
            name = f"{model.kind}_s{meta['seed']}"
            emb = cached_emb(name, lambda d, m=model: embed_split(m, d, device=device, seed=RENDER_SEED))
            methods.append(Method(name, "A:visual-only" if model.kind == "cnn" else "A:visual+proprio",
                                  lambda d, p, m=model, e=emb: pair_probabilities(m, e(d), p.i, p.j), emb))
        if include_baselines:
            from labyrinth.training.checkpoints import build_model

            torch.manual_seed(12345)
            arch = {"kind": "cnn", "window": 1, "width": 32, "feat_dim": 128, "emb_dim": 64}
            rnd = build_model(arch).to(device)
            emb = cached_emb("random_cnn", lambda d: embed_split(rnd, d, device=device, seed=RENDER_SEED))
            methods.append(Method("random_cnn", "A:visual-only",
                                  lambda d, p, e=emb: (e(d)[p.i] * e(d)[p.j]).sum(1), emb))
    if include_baselines:
        for bname in ("raw_pixel", "ring_dft"):
            base = B.FeatureBaseline.fit(bname, train)
            emb = cached_emb(bname, lambda d, b=base: B.embed_split_baseline(b, d, seed=RENDER_SEED))
            methods.append(Method(bname, "A:visual-only", lambda d, p, e=emb: (e(d)[p.i] * e(d)[p.j]).sum(1), emb))
        raw = B.FeatureBaseline.fit("raw_pixel", train)
        methods.append(Method("raw_pixel_rot", "A:visual-only",
                              lambda d, p, m=raw.mean: B.raw_rot_pair_scores(d, p.i, p.j, m, seed=RENDER_SEED)))
        methods.append(Method("clean_signature", "C:PRIVILEGED-ceiling", lambda d, p: B.clean_signature_scores(d, p.i, p.j)))
    return methods


def run_benchmark(data_root: Path, checkpoints: list[str], out_root: Path = Path("experiments"),
                  splits=EVAL_SPLITS, n_pairs: int = 6000, device: str = "cpu", tag: str = "benchmark",
                  include_baselines: bool = True, n_boot: int = 200) -> Path:
    t0 = time.time()
    out = out_root / f"{datetime.now():%Y%m%d-%H%M%S}_{tag}"
    out.mkdir(parents=True, exist_ok=False)
    train = SplitData(data_root, "train")
    val = SplitData(data_root, "val")
    methods = build_methods(train, checkpoints, device, include_baselines)
    val_pairs = fixed_eval_pairs(val, n_pairs, SPLIT_PAIR_SEEDS["val"])
    thresholds = {}
    rows: list[dict[str, Any]] = []
    kinds_rows: list[dict[str, Any]] = []
    for m in methods:
        s = m.pair_fn(val, val_pairs)
        thresholds[m.name] = threshold_at_fpr(s, val_pairs.label, 0.01)
        r = binary_metrics(s, val_pairs.label, thresholds[m.name])
        rows.append({"split": "val", "method": m.name, "category": m.category, **r})
        print(f"[bench] val {m.name}: ap={r.get('ap', float('nan')):.4f}", flush=True)
    for split in splits:
        d = SplitData(data_root, split)
        pairs = fixed_eval_pairs(d, n_pairs, SPLIT_PAIR_SEEDS[split])
        traj_csv = pd.read_csv(data_root / split / "trajectories.csv")
        dens = traj_csv.set_index("traj_id")["landmark_density"]
        pair_traj = d.traj_id[pairs.i]
        for m in methods:
            s = m.pair_fn(d, pairs)
            r = binary_metrics(s, pairs.label, thresholds[m.name])
            lo, hi = cluster_bootstrap_ap(s, pairs.label, pair_traj, n_boot=n_boot)
            row = {"split": split, "method": m.name, "category": m.category, **r, "ap_ci_lo": lo, "ap_ci_hi": hi}
            if m.emb_fn is not None:
                row.update(retrieval_recall_at_k(m.emb_fn(d), d.place, d.visit, d.t, d.traj_start, d.traj_end))
            rows.append(row)
            for k, v in per_kind_rates(s, pairs.label, pairs.kind, thresholds[m.name]).items():
                kinds_rows.append({"split": split, "method": m.name, "slice": f"kind={k}", **v})
            # E3 slices: landmark density (fewer landmarks = more aliasing)
            for dv in sorted(dens.unique()):
                mask = dens.loc[pair_traj].to_numpy() == dv
                rr = binary_metrics(s[mask], pairs.label[mask], thresholds[m.name])
                kinds_rows.append({"split": split, "method": m.name, "slice": f"landmark_density={dv}",
                                   "n": rr["n"], "ap": rr.get("ap"), "auroc": rr.get("auroc"),
                                   "recall": rr.get("recall"), "fpr": rr.get("fpr")})
            print(f"[bench] {split} {m.name}: ap={r.get('ap', float('nan')):.4f} [{lo:.3f},{hi:.3f}] "
                  f"auroc={r.get('auroc', float('nan')):.4f} fpr@thr={r['fpr']:.4f} recall@thr={r['recall']:.4f}"
                  + (f" R@1={row.get('recall@1', float('nan')):.3f}" if 'recall@1' in row else ""), flush=True)
        del d
    pd.DataFrame(rows).to_csv(out / "pair_metrics.csv", index=False)
    pd.DataFrame(kinds_rows).to_csv(out / "slice_metrics.csv", index=False)
    meta = {"checkpoints": checkpoints, "thresholds": thresholds, "n_pairs": n_pairs, "splits": list(splits),
            "render_seed": RENDER_SEED, "pair_seeds": SPLIT_PAIR_SEEDS, "threshold_rule": "FPR<=1% on val pairs",
            "dataset_version": train.dataset_version(), "seconds": round(time.time() - t0, 1)}
    (out / "benchmark.json").write_text(json.dumps(meta, indent=2))
    print(f"[bench] wrote {out} in {meta['seconds']}s", flush=True)
    return out
