"""E5: topological mapping from place embeddings.

Mapper hyper-parameters (merge threshold, margin) are selected per method on the
VALIDATION split: the setting with the highest loop-closure recall subject to closure
precision >= 0.9; if no setting reaches that precision, the setting with the highest
pairwise same-place F1 (which penalises both over-merging and fragmentation). They are then
frozen for test splits.
"""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from labyrinth.datasets.place_pairs import SplitData
from labyrinth.models.mapping import build_map, dead_reckoning_map, evaluate_map, oracle_map

MARGINS = (0.0, 0.05, 0.1)
MIN_CLOSURE_PRECISION = 0.9


def _traj_sims(emb: np.ndarray, data: SplitData, tr: int) -> np.ndarray:
    s, e = data.traj_start[tr], data.traj_end[tr]
    E = emb[s:e]
    return E @ E.T


def _aggregate(per_traj: list[dict]) -> dict[str, float]:
    df = pd.DataFrame(per_traj)
    out = {}
    sums = ["gt_revisits", "pred_closures", "correct_closures", "incorrect_merges", "missed_revisits",
            "n_events", "n_gt_places", "n_pred_nodes", "n_hypotheses"]
    for k in sums:
        out[k] = int(df[k].sum())
    out["closure_precision"] = out["correct_closures"] / out["pred_closures"] if out["pred_closures"] else float("nan")
    out["closure_recall"] = out["correct_closures"] / out["gt_revisits"] if out["gt_revisits"] else float("nan")
    for k in ("pair_precision", "pair_recall", "pair_f1", "node_ratio", "node_purity", "edge_precision",
              "edge_recall", "path_ratio_median", "path_abs_err_mean"):
        out[k] = float(df[k].mean(skipna=True))
        out[k + "_std"] = float(df[k].std(skipna=True))
    out["n_traj"] = len(df)
    return out


def map_split(data: SplitData, emb: np.ndarray | None, method: str, thr: float = np.inf, margin: float = 0.0,
              defer: float | None = None, path_metrics: bool = True) -> tuple[list[dict], list]:
    cells = data.positions()  # PRIVILEGED: used only to score the maps
    per, results = [], []
    for tr in range(data.n_traj):
        s, e = int(data.traj_start[tr]), int(data.traj_end[tr])
        moved = data.moved[s:e]
        if method == "dead_reckoning":
            res = dead_reckoning_map(data.prev_action[s:e], moved)
        elif method == "oracle":
            res = oracle_map(cells[s:e], moved)
        elif method == "no_closure":
            res = build_map(np.zeros((e - s, e - s)), moved, threshold=np.inf)
        else:
            res = build_map(_traj_sims(emb, data, tr), moved, threshold=thr, margin=margin, defer_threshold=defer)
        m = evaluate_map(res, cells[s:e], path_metrics=path_metrics)
        m["traj_id"] = tr
        per.append(m)
        results.append(res)
    return per, results


def calibrate(val: SplitData, emb: np.ndarray) -> dict[str, float]:
    # candidate thresholds: high quantiles of similarities between *different-time* frames
    rng = np.random.default_rng(0)
    i = rng.integers(val.n, size=20000)
    j = np.clip(i + rng.integers(-200, 200, size=20000), 0, val.n - 1)
    same_traj = val.traj_id[i] == val.traj_id[j]
    sims = (emb[i[same_traj]] * emb[j[same_traj]]).sum(1)
    cands = np.unique(np.quantile(sims, np.linspace(0.80, 0.9995, 12)))
    best, fallback = None, None
    log = []
    for thr in cands:
        for mg in MARGINS:
            agg = _aggregate(map_split(val, emb, "learned", thr, mg, path_metrics=False)[0])
            log.append({"threshold": float(thr), "margin": mg, **{k: agg[k] for k in ("closure_precision", "closure_recall", "pair_f1")}})
            p, r = agg["closure_precision"], agg["closure_recall"]
            if np.isfinite(p) and p >= MIN_CLOSURE_PRECISION and (best is None or r > best[2]):
                best = (float(thr), mg, r)
            f1 = agg["pair_f1"]
            if np.isfinite(f1) and (fallback is None or f1 > fallback[2]):
                fallback = (float(thr), mg, f1)  # pair-F1 penalises both collapse and fragmentation
    chosen = best or fallback
    return {"threshold": chosen[0], "margin": chosen[1], "met_precision_target": best is not None, "grid": log}


def run_mapping_benchmark(data_root: Path, embedders: dict[str, Callable[[SplitData], np.ndarray]],
                          splits=("test_id", "test_struct", "test_size", "test_appearance", "test_odom_noise"),
                          out_root: Path = Path("experiments"), tag: str = "mapping") -> Path:
    t0 = time.time()
    out = out_root / f"{datetime.now():%Y%m%d-%H%M%S}_{tag}"
    out.mkdir(parents=True, exist_ok=False)
    val = SplitData(data_root, "val")
    calib = {}
    for name, fn in embedders.items():
        calib[name] = calibrate(val, fn(val))
        print(f"[map] calibrated {name}: thr={calib[name]['threshold']:.4f} margin={calib[name]['margin']} "
              f"target_met={calib[name]['met_precision_target']}", flush=True)
    rows, per_rows = [], []
    for split in splits:
        d = SplitData(data_root, split)
        methods = {**{n: ("learned", fn) for n, fn in embedders.items()},
                   "no_closure": ("no_closure", None), "dead_reckoning": ("dead_reckoning", None),
                   "oracle": ("oracle", None)}
        for name, (kind, fn) in methods.items():
            if kind == "learned":
                c = calib[name]
                emb = fn(d)
                per, _ = map_split(d, emb, "learned", c["threshold"], c["margin"], defer=c["threshold"] - 0.05)
            else:
                per, _ = map_split(d, None, kind)
            agg = _aggregate(per)
            cat = {"learned": "A:visual(+moved flag)", "no_closure": "A:moved flag only",
                   "dead_reckoning": "B:proprioceptive odometry + memory", "oracle": "C:PRIVILEGED"}[kind]
            rows.append({"split": split, "method": name, "category": cat, **agg})
            for p in per:
                per_rows.append({"split": split, "method": name, **p})
            print(f"[map] {split} {name}: closureP={agg['closure_precision']:.3f} closureR={agg['closure_recall']:.3f} "
                  f"wrong_merges={agg['incorrect_merges']} pairF1={agg['pair_f1']:.3f} nodes/places={agg['node_ratio']:.2f} "
                  f"edgeP={agg['edge_precision']:.3f}", flush=True)
    pd.DataFrame(rows).to_csv(out / "mapping_metrics.csv", index=False)
    pd.DataFrame(per_rows).to_csv(out / "mapping_per_traj.csv", index=False)
    (out / "mapping.json").write_text(json.dumps({"calibration": calib, "splits": list(splits),
                                                  "seconds": round(time.time() - t0, 1)}, indent=2))
    print(f"[map] wrote {out} in {time.time() - t0:.0f}s", flush=True)
    return out
