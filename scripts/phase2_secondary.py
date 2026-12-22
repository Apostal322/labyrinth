"""Secondary (non-pre-registered) paired comparisons per split: per-maze F1 differences with
maze-bootstrap 95% CIs. Seed-averaged per maze. Safe operating point; references have none."""
import json
from pathlib import Path

import pandas as pd

from labyrinth.evaluation.fusion_benchmark import paired_bootstrap

OUT = Path("experiments/phase2")
per = pd.read_csv(OUT / "test" / "map_per_maze.csv", keep_default_na=False, na_values=[""])
per = per[per.op.isin(["safe", "n/a"])]
pairs = [("NSFN", "Prob-gru"), ("NSFN", "B1"), ("NSFN-varied", "NSFN"), ("Prob-gru", "B1"), ("NSFN", "LF-gru")]
rows = []
for split in sorted(per.split.unique()):
    d = per[per.split == split]
    for a, b in pairs:
        A = d[d.method == a].groupby("traj_id")[["pair_f1", "incorrect_merges", "n_conflicts"]].mean()
        B = d[d.method == b].groupby("traj_id")[["pair_f1", "incorrect_merges", "n_conflicts"]].mean()
        if A.empty or B.empty:
            continue
        r = paired_bootstrap(A.pair_f1.to_numpy(), B.pair_f1.to_numpy())
        fm = paired_bootstrap(A.incorrect_merges.to_numpy(), B.incorrect_merges.to_numpy())
        wins = float((A.pair_f1.to_numpy() > B.pair_f1.to_numpy()).mean())
        rows.append({"split": split, "a": a, "b": b, "f1_diff": r["mean_diff"], "ci_lo": r["ci_lo"], "ci_hi": r["ci_hi"],
                     "dz": r["cohens_dz"], "maze_win_frac": wins, "false_merge_diff": fm["mean_diff"],
                     "fm_ci_lo": fm["ci_lo"], "fm_ci_hi": fm["ci_hi"], "n": r["n_mazes"]})
df = pd.DataFrame(rows)
df.to_csv(OUT / "secondary_comparisons.csv", index=False)
pd.set_option("display.width", 220)
print(df.round(3).to_string(index=False))
