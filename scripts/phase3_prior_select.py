"""Dev-only choice of the reliability-estimator prior (protocol amendment B1)."""
import numpy as np
import pandas as pd

from labyrinth.models.motion_prior import ReliabilityEstimator
from labyrinth.phase3 import ROOT3, Ctx, get

rows = []
for seed in (0, 1):
    ctx = Ctx(seed)
    for split in ("dev_p00", "dev_p01", "dev_p05", "dev_p10", "dev_long_p05", "dev_var"):
        fd = get(ROOT3, split)
        pk = ctx.ptrack(fd, "K")
        E = ctx.emb.get(fd)
        for name, scale in (("uniform", None), ("exp0.03", 0.03), ("exp0.01", 0.01)):
            est = ReliabilityEstimator(ctx.a, ctx.b, ctx.pos_frac, prior_scale=scale)
            pe = np.empty(fd.d.n)
            for s, e in zip(fd.d.traj_start, fd.d.traj_end):
                pe[s:e], _ = est.estimate(fd.dr[s:e, :2], fd.turns_cum[s:e], fd.arrival[s:e], E[s:e])
            a = fd.arrival
            rows.append({"seed": seed, "split": split, "prior": name, "p_true": pk[a].mean(), "p_hat": pe[a].mean(),
                         "abs_err": np.abs(pe[a] - pk[a]).mean()})
df = pd.DataFrame(rows)
print(df.groupby(["split", "prior"])[["p_true", "p_hat", "abs_err"]].mean().round(4).to_string())
print(df.groupby("prior")["abs_err"].mean().round(4).to_string())
df.to_csv("experiments/phase3/prior_selection_dev.csv", index=False)
