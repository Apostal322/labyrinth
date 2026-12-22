"""Failure analysis: pair AP by elapsed time (dt) bins, NSFN vs Prob-gru, train vs test_long ranges."""
import numpy as np
import pandas as pd

from labyrinth.evaluation.fusion_benchmark import bench_pairs, get_fd
from labyrinth.evaluation.metrics import binary_metrics
from labyrinth.phase2 import ROOT, build_baselines, load_nsfn_scorer

rows = []
tr = get_fd(ROOT, "train_p05")
tp = tr.sample_pairs(np.random.default_rng(0), "mixed")
train_dt = tp.q - tp.c
train_nt = tr.turns_cum[tp.q] - tr.turns_cum[tp.c]
print("train pairs dt pct50/90/99:", np.percentile(train_dt, [50, 90, 99]).round(0),
      " turns pct50/90/99:", np.percentile(train_nt, [50, 90, 99]).round(0))
for split in ("test_id_p05", "test_long_p05"):
    fd = get_fd(ROOT, split)
    p = bench_pairs(fd)
    dt = p.q - p.c
    nt = fd.turns_cum[p.q] - fd.turns_cum[p.c]
    print(split, "dt pct50/90/99:", np.percentile(dt, [50, 90, 99]).round(0), " turns pct50/90/99:", np.percentile(nt, [50, 90, 99]).round(0))
    sc = {"NSFN": load_nsfn_scorer("NSFN", 0), "Prob-gru": build_baselines(0, log=False)["Prob-gru"]}
    s = {k: v.pair_scores(fd, p.c, p.q) for k, v in sc.items()}
    bins = [20, 60, 150, 400, 10**6]
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (dt >= lo) & (dt < hi)
        if m.sum() < 50 or p.label[m].sum() == 0:
            continue
        r = {"split": split, "dt_bin": f"[{lo},{hi})", "n": int(m.sum()), "pos_frac": float(p.label[m].mean())}
        for k, v in s.items():
            v = np.where(np.isfinite(v[m]), v[m], np.where(v[m] > 0, 1e6, -1e6))
            r[f"AP_{k}"] = binary_metrics(v, p.label[m])["ap"]
        rows.append(r)
print(pd.DataFrame(rows).round(3).to_string(index=False))
