"""Phase II evaluation: genuine-revisit pairs, retrieval, calibration and mapping.

Protocol: docs/PHASE_II_DESIGN.md. Every parameter and threshold is chosen on ``val_p05``
(``calibrate_mapper``) and then frozen for all test splits.
"""

from __future__ import annotations

import time
import zlib
from typing import Any

import numpy as np
import pandas as pd

from labyrinth.datasets.revisit_sampling import MIN_DT, FusionData, PairSet
from labyrinth.evaluation import calibration as cal
from labyrinth.evaluation.fusion_scorers import Scorer
from labyrinth.evaluation.metrics import binary_metrics, threshold_at_fpr
from labyrinth.models.mapping import build_map, dead_reckoning_map, evaluate_map, oracle_map

MIN_CLOSURE_PRECISION = 0.9
MIN_CLOSURE_RECALL = 0.05  # amendment A3: excludes degenerate "one merge, 100% precision" points
MAX_DEGREE = 4
QUANTILES = (0.5, 0.7, 0.8, 0.85, 0.9, 0.93, 0.95, 0.96, 0.97, 0.98, 0.985, 0.99, 0.993, 0.995,
             0.997, 0.998, 0.999, 0.9995, 0.9998, 0.9999)  # amendment A1: refined from 9 to 20 levels

_FD: dict[tuple[str, str], FusionData] = {}


def get_fd(root: str, split: str) -> FusionData:
    k = (root, split)
    if k not in _FD:
        _FD[k] = FusionData(root, split)
    return _FD[k]


def bench_pairs(fd: FusionData, pool: str = "genuine", seed: int = 4242) -> PairSet:
    """Frozen, seeded pair benchmark of a split (same pairs for every method)."""
    rng = np.random.default_rng([seed, zlib.crc32(fd.d.split.encode()), zlib.crc32(pool.encode())])
    return fd.sample_pairs(rng, pool=pool)


# ----------------------------------------------------------------------------- pairs
def pair_eval(scores: np.ndarray, pairs: PairSet, thr: float | None, probabilistic: bool) -> dict[str, Any]:
    finite = np.where(np.isfinite(scores), scores, np.where(scores > 0, 1e6, -1e6))
    out = binary_metrics(finite, pairs.label, thr)
    for k in ("aliased", "near", "random"):
        m = pairs.kind == k
        if m.any() and thr is not None:
            out[f"fpr_{k}"] = float((finite[m] >= thr).mean())
    m = pairs.far_similar
    if m.any() and thr is not None:
        out["fpr_far_similar"] = float((finite[m] >= thr).mean())
    if probabilistic:
        p = cal.sigmoid(finite)
        out.update({"brier": cal.brier(p, pairs.label), "ece": cal.ece(p, pairs.label),
                    "log_loss": cal.log_loss(p, pairs.label)})
    return out


def recall_at_k(mats: list[np.ndarray], fd: FusionData, ks=(1, 5), max_q: int = 60, seed: int = 0) -> dict[str, float]:
    """Genuine-revisit retrieval: queries with a genuine positive; database = frames >= MIN_DT older."""
    rng = np.random.default_rng(seed)
    d = fd.d
    hits = {k: 0 for k in ks}
    nq = 0
    for tr, M in enumerate(mats):
        s, e = int(d.traj_start[tr]), int(d.traj_end[tr])
        qs = [q for q in np.flatnonzero(fd.arrival[s:e]) + s if len(fd.positives(int(q))[0])]
        if len(qs) > max_q:
            qs = list(rng.choice(qs, size=max_q, replace=False))
        for q in qs:
            r = q - s
            db = np.arange(0, r - MIN_DT + 1)
            if len(db) == 0:
                continue
            row = M[r, db]
            order = db[np.argsort(-row, kind="stable")]
            nq += 1
            for k in ks:
                if (d.place[s + order[:k]] == d.place[q]).any():
                    hits[k] += 1
    return {**{f"recall@{k}": hits[k] / nq if nq else float("nan") for k in ks}, "n_queries": nq}


# ----------------------------------------------------------------------------- mapping
def matrices(scorer: Scorer, fd: FusionData) -> list[np.ndarray]:
    return [scorer.matrix(fd, tr) for tr in range(fd.d.n_traj)]


def run_maps(mats: list[np.ndarray], fd: FusionData, tau: float, margin: float, delta: float,
             path_metrics: bool = True, confirm: bool = False) -> list[dict[str, Any]]:
    d = fd.d
    cells = d.positions()
    out = []
    for tr, M in enumerate(mats):
        s, e = int(d.traj_start[tr]), int(d.traj_end[tr])
        t0 = time.perf_counter()
        res = build_map(M, d.moved[s:e], threshold=tau, margin=margin, defer_threshold=tau - delta, max_degree=MAX_DEGREE,
                        confirm=confirm)
        m = evaluate_map(res, cells[s:e], path_metrics=path_metrics)
        m.update({"traj_id": tr, "map_seconds": time.perf_counter() - t0})
        out.append(m)
    return out


def reference_maps(fd: FusionData, kind: str) -> list[dict[str, Any]]:
    """B0 (exact odometry, PRIVILEGED), B1 (dead reckoning on reported stream), oracle (PRIVILEGED)."""
    d = fd.d
    cells = d.positions()
    lab = np.load(d.root / d.split / "labels.npz")
    out = []
    for tr in range(d.n_traj):
        s, e = int(d.traj_start[tr]), int(d.traj_end[tr])
        if kind == "B1":
            res = dead_reckoning_map(d.prev_action[s:e], d.moved[s:e])
        elif kind == "B0":
            true_eff = lab["true_effect"][s:e] if "true_effect" in lab.files else d.prev_action[s:e]
            res = dead_reckoning_map(true_eff, fd.true_moved[s:e])
        else:
            res = oracle_map(cells[s:e], d.moved[s:e])
        m = evaluate_map(res, cells[s:e])
        m["traj_id"] = tr
        out.append(m)
    return out


def aggregate(per: list[dict[str, Any]]) -> dict[str, Any]:
    df = pd.DataFrame(per)
    out: dict[str, Any] = {}
    for k in ("gt_revisits", "pred_closures", "correct_closures", "incorrect_merges", "missed_revisits",
              "n_conflicts", "n_hypotheses"):
        out[k] = int(df[k].sum())
    out["closure_precision"] = out["correct_closures"] / out["pred_closures"] if out["pred_closures"] else float("nan")
    out["closure_recall"] = out["correct_closures"] / out["gt_revisits"] if out["gt_revisits"] else float("nan")
    out["closure_coverage"] = out["pred_closures"] / out["gt_revisits"] if out["gt_revisits"] else float("nan")
    for k in ("pair_f1", "pair_precision", "pair_recall", "node_ratio", "node_purity", "edge_precision", "edge_recall",
              "fragmentation", "path_ratio_median"):
        if k in df:
            out[k] = float(df[k].mean(skipna=True))
    out["pair_f1_p10"] = float(df["pair_f1"].quantile(0.10))
    out["pair_f1_min"] = float(df["pair_f1"].min())
    out["collapse_freq"] = float(df["collapsed"].mean())
    out["false_merges_per_maze"] = float(df["incorrect_merges"].mean())
    if "map_seconds" in df:
        out["map_seconds_per_maze"] = float(df["map_seconds"].mean())
    out["n_mazes"] = len(df)
    return out


def _margins(mats: list[np.ndarray]) -> tuple[tuple[float, ...], float]:
    vals = np.concatenate([M[np.isfinite(M)][:20000] for M in mats])
    spread = float(np.percentile(vals, 99) - np.percentile(vals, 1)) if len(vals) else 1.0
    if spread <= 2.5:   # cosine-like scores
        return (0.0, 0.02, 0.05), 0.05
    return (0.0, 0.5, 1.0), 1.0  # logits


def calibrate_mapper(mats: list[np.ndarray], fd: FusionData) -> dict[str, Any]:
    """Val-only selection: max closure recall s.t. precision >= 0.9 and recall >= 0.05; else max pair F1."""
    vals = np.concatenate([M[np.isfinite(M)] for M in mats])
    rng = np.random.default_rng(0)
    if len(vals) > 300000:
        vals = rng.choice(vals, 300000, replace=False)
    taus = sorted(set(np.quantile(vals, QUANTILES).tolist()) | ({9.99} if (vals >= 9.99).any() else set()))
    margins, delta = _margins(mats)
    grid, best, fallback = [], None, None
    for tau in taus:
        for mg in margins:
            agg = aggregate(run_maps(mats, fd, tau, mg, delta, path_metrics=False))
            row = {"tau": float(tau), "margin": mg, **{k: agg[k] for k in ("closure_precision", "closure_recall",
                                                                             "closure_coverage", "pair_f1", "collapse_freq")}}
            grid.append(row)
            p, r = agg["closure_precision"], agg["closure_recall"]
            if (np.isfinite(p) and p >= MIN_CLOSURE_PRECISION and r >= MIN_CLOSURE_RECALL
                    and (best is None or r > best[2])):
                best = (float(tau), mg, r)
            if np.isfinite(agg["pair_f1"]) and (fallback is None or agg["pair_f1"] > fallback[2]):
                fallback = (float(tau), mg, agg["pair_f1"])
    chosen = best or fallback
    # secondary (labelled) operating point: max val pair-F1 regardless of precision
    return {"tau": chosen[0], "margin": chosen[1], "delta": delta, "rule": "precision>=0.9" if best else "max_pair_f1",
            "tau_f1": fallback[0], "margin_f1": fallback[1], "grid": grid}


# ----------------------------------------------------------------------------- statistics
def paired_bootstrap(a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = 0) -> dict[str, float]:
    """Mean of per-maze differences a - b with a percentile CI (resampling mazes)."""
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    ok = np.isfinite(diff)
    diff = diff[ok]
    rng = np.random.default_rng(seed)
    boots = np.array([diff[rng.integers(len(diff), size=len(diff))].mean() for _ in range(n_boot)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    sd = diff.std(ddof=1)
    return {"mean_diff": float(diff.mean()), "ci_lo": float(lo), "ci_hi": float(hi), "n_mazes": int(len(diff)),
            "cohens_dz": float(diff.mean() / sd) if sd > 0 else float("nan")}


def threshold_from_val(scores: np.ndarray, labels: np.ndarray, fpr: float = 0.01) -> float:
    finite = np.where(np.isfinite(scores), scores, np.where(scores > 0, 1e6, -1e6))
    return threshold_at_fpr(finite, labels, fpr)
