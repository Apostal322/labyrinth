"""E2 control: does the temporal model's advantage survive when its input windows cannot overlap?

Two frames close in time share most of their causal 8-frame windows, so a temporal model can
score them as "same" (or "different") from shared inputs rather than from place recognition.
This script re-evaluates every method on pairs whose frames are >= GAP steps apart:

  * positives: revisits only (agent left the cell and came back), |dt| >= GAP
  * negatives: any type, |dt| >= GAP

Thresholds are re-calibrated on val pairs filtered the same way (FPR <= 1%).

    python scripts/e2_overlap_control.py --checkpoints experiments/2026*_s?/best.pt --out experiments/<dir>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from labyrinth.datasets.place_pairs import PairBatch, SplitData, fixed_eval_pairs
from labyrinth.evaluation import baselines as B
from labyrinth.evaluation.benchmark import RENDER_SEED, cluster_bootstrap_ap
from labyrinth.evaluation.metrics import binary_metrics, threshold_at_fpr

GAP = 8


def far_pairs(d: SplitData, n: int, seed: int) -> PairBatch:
    p = fixed_eval_pairs(d, n, seed)
    dt = np.abs(d.t[p.i] - d.t[p.j])
    keep = (dt >= GAP) & ((p.label == 0) | (p.kind == "revisit"))
    return PairBatch(p.i[keep], p.j[keep], p.label[keep], p.kind[keep])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", nargs="+", required=True)
    ap.add_argument("--data", default="data/labyrinth_v1")
    ap.add_argument("--splits", nargs="+", default=["test_id", "test_struct", "test_size", "test_appearance"])
    ap.add_argument("--n-pairs", type=int, default=12000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch  # noqa: F401  (lazy heavy import)

    from labyrinth.models.inference import embed_split, pair_probabilities
    from labyrinth.training.checkpoints import load_checkpoint

    root = Path(a.data)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    train = SplitData(root, "train")
    ring = B.FeatureBaseline.fit("ring_dft", train)
    raw = B.FeatureBaseline.fit("raw_pixel", train)
    models = [load_checkpoint(c, "cpu") for c in a.checkpoints]

    def scores(d: SplitData, p: PairBatch) -> dict[str, np.ndarray]:
        s = {}
        for m, meta in models:
            e = embed_split(m, d, seed=RENDER_SEED)
            s[f"{m.kind}_s{meta['seed']}"] = pair_probabilities(m, e, p.i, p.j)
        e = B.embed_split_baseline(ring, d, seed=RENDER_SEED)
        s["ring_dft"] = (e[p.i] * e[p.j]).sum(1)
        s["raw_pixel_rot"] = B.raw_rot_pair_scores(d, p.i, p.j, raw.mean, seed=RENDER_SEED)
        s["clean_signature"] = B.clean_signature_scores(d, p.i, p.j)
        return s

    val = SplitData(root, "val")
    vp = far_pairs(val, a.n_pairs, 1500)
    thr = {k: threshold_at_fpr(v, vp.label, 0.01) for k, v in scores(val, vp).items()}
    rows = []
    for split in a.splits:
        d = SplitData(root, split)
        p = far_pairs(d, a.n_pairs, {"test_id": 3000, "test_struct": 4000, "test_size": 5000, "test_appearance": 6000}[split])
        for k, v in scores(d, p).items():
            r = binary_metrics(v, p.label, thr[k])
            lo, hi = cluster_bootstrap_ap(v, p.label, d.traj_id[p.i], n_boot=200)
            rows.append({"split": split, "method": k, **r, "ap_ci_lo": lo, "ap_ci_hi": hi})
            print(f"[e2] {split} {k}: n={r['n']} pos={r['n_pos']} ap={r['ap']:.4f} [{lo:.3f},{hi:.3f}] auroc={r['auroc']:.4f} "
                  f"recall@thr={r['recall']:.3f} fpr@thr={r['fpr']:.4f}", flush=True)
    pd.DataFrame(rows).to_csv(out / "e2_far_pairs.csv", index=False)
    (out / "e2_far_pairs.json").write_text(json.dumps({"gap": GAP, "thresholds": thr, "checkpoints": a.checkpoints}, indent=2))


if __name__ == "__main__":
    main()
