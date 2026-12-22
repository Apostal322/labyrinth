"""Phase II tables (markdown) and figures from experiments/phase2/test/*.csv. No models are loaded.

    python scripts/phase2_report.py > experiments/phase2/report_tables.md
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = Path("experiments/phase2")
ART = Path("artifacts")
SWEEP = ["test_id_p00", "test_id_p01", "test_id_p03", "test_id_p05", "test_id_p10", "test_id_p15"]
SHIFTS = ["test_id_p05", "test_struct_p05", "test_size_p05", "test_appearance_p05", "test_long_p05", "test_flip_q05"]


def md(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(("-" if pd.isna(v) else f"{v:.3f}") if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(lines)


def ms(g: pd.core.groupby.DataFrameGroupBy, col: str) -> pd.Series:
    m, s, n = g[col].mean(), g[col].std(), g[col].count()
    return pd.Series({k: (f"{m[k]:.3f}" + (f" +/- {s[k]:.3f}" if n[k] > 1 and pd.notna(s[k]) else "")) for k in m.index})


def main() -> None:
    pm = pd.read_csv(OUT / "test" / "pair_metrics.csv")
    mm = pd.read_csv(OUT / "test" / "map_metrics.csv", keep_default_na=False, na_values=[""])  # keep literal "n/a"
    ART.mkdir(exist_ok=True)

    # ---------------- primary split, all methods
    p = pm[(pm.split == "test_id_p05") & (pm.pool == "genuine")]
    g = p.groupby("method")
    t1 = pd.DataFrame({"AP": ms(g, "ap"), "AUROC": ms(g, "auroc"), "R@1": ms(g, "recall@1"), "ECE": ms(g, "ece"),
                       "Brier": ms(g, "brier"), "FPR aliased": ms(g, "fpr_aliased")})
    m = mm[(mm.split == "test_id_p05")]
    safe = m[m.op.isin(["safe", "n/a"])].groupby("method")
    t2 = pd.DataFrame({"F1": ms(safe, "pair_f1"), "closure P": ms(safe, "closure_precision"), "closure R": ms(safe, "closure_recall"),
                       "coverage": ms(safe, "closure_coverage"), "false merges/maze": ms(safe, "false_merges_per_maze"),
                       "collapse": ms(safe, "collapse_freq"), "fragmentation": ms(safe, "fragmentation"),
                       "worst-decile F1": ms(safe, "pair_f1_p10")})
    f1op = m[m.op == "f1"].groupby("method")
    t2["F1 @ max-F1 op (secondary)"] = ms(f1op, "pair_f1")
    print("## Primary split test_id_p05: genuine-revisit pairs\n")
    print(md(t1.reset_index()))
    print("\n## Primary split test_id_p05: maps (safe operating point; references have no threshold)\n")
    print(md(t2.reset_index()))

    # ---------------- short-range diagnostic
    sr = pm[(pm.split == "test_id_p05") & (pm.pool == "short")].groupby("method")
    print("\n## Diagnostic: short-range revisit pairs (not the primary metric)\n")
    print(md(pd.DataFrame({"AP": ms(sr, "ap"), "AUROC": ms(sr, "auroc")}).reset_index()))

    # ---------------- noise sweep
    core = ["B0", "B1", "Prob-gru", "LF-gru", "NSFN", "NSFN-varied"]
    sw = mm[mm.split.isin(SWEEP) & mm.op.isin(["safe", "n/a"]) & mm.method.isin(core)]
    piv = sw.groupby(["method", "split"])["pair_f1"].mean().unstack("split").reindex(columns=SWEEP)
    print("\n## Noise sweep (turn-slip rate), map pair F1 (safe op, seed mean)\n")
    print(md(piv.reset_index()))
    piv_p = sw.groupby(["method", "split"])["closure_precision"].mean().unstack("split").reindex(columns=SWEEP)
    print("\n## Noise sweep, closure precision\n")
    print(md(piv_p.reset_index()))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    xs = [0, 1, 3, 5, 10, 15]
    styles = {"B0": ("k", ":"), "B1": ("#2ca02c", "-"), "Prob-gru": ("#1f77b4", "-"), "LF-gru": ("#9467bd", "-"),
              "NSFN": ("#d62728", "-"), "NSFN-varied": ("#ff7f0e", "--")}
    for meth in core:
        for ax, col in zip(axes, ("pair_f1", "closure_precision")):
            d = sw[sw.method == meth].groupby("split")[col]
            mu, sd = d.mean().reindex(SWEEP), d.std().reindex(SWEEP).fillna(0)
            c, ls = styles[meth]
            ax.errorbar(xs, mu, yerr=sd, color=c, ls=ls, marker="o", ms=3, capsize=2, label=meth)
    axes[0].set_title("map pair F1 vs turn-slip rate (test_id)", fontsize=10)
    axes[1].set_title("loop-closure precision vs turn-slip rate", fontsize=10)
    for ax in axes:
        ax.set_xlabel("silent turn-slip rate (%)")
        ax.axvline(5, color="#bbb", lw=0.8)
    axes[0].legend(fontsize=8)
    fig.text(0.5, 0.005, "NSFN, Prob-gru, LF-gru: trained/calibrated at 5%. NSFN-varied: trained on 1/3/10%, calibrated at 5%.",
             ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(ART / "phase2_noise_sweep.png", dpi=130)

    # ---------------- distribution shifts
    sh = mm[mm.split.isin(SHIFTS) & mm.op.isin(["safe", "n/a"]) & mm.method.isin(["B0", "B1", "Prob-gru", "LF-gru", "NSFN", "NSFN-varied"])]
    for col, title in (("pair_f1", "map pair F1"), ("closure_precision", "closure precision"), ("collapse_freq", "collapse frequency")):
        piv = sh.groupby(["method", "split"])[col].mean().unstack("split").reindex(columns=SHIFTS)
        print(f"\n## Distribution shifts at 5% noise, {title} (safe op)\n")
        print(md(piv.reset_index()))
    shp = pm[pm.split.isin(SHIFTS) & (pm.pool == "genuine") & pm.method.isin(["Prob-gru", "LF-gru", "NSFN", "NSFN-varied"])]
    piv = shp.groupby(["method", "split"])["ap"].mean().unstack("split").reindex(columns=SHIFTS)
    print("\n## Distribution shifts, genuine-revisit pair AP\n")
    print(md(piv.reset_index()))

    # ---------------- reliability diagrams
    rel = json.loads((OUT / "test" / "reliability_test_id_p05.json").read_text())
    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    ax.plot([0, 1], [0, 1], "k:", lw=0.8)
    for key, c in (("NSFN_s0", "#d62728"), ("NSFN-varied_s0", "#ff7f0e"), ("LF-gru_s0", "#9467bd"), ("Prob-gru_s0", "#1f77b4")):
        if key in rel:
            ax.plot(rel[key]["confidence"], rel[key]["frequency"], "o-", ms=3, color=c, label=key)
    ax.set_xlabel("predicted P(same place)")
    ax.set_ylabel("observed frequency")
    ax.set_title("Reliability, test_id_p05 genuine pairs (1:3)", fontsize=9)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(ART / "phase2_reliability.png", dpi=130)

    # ---------------- ablations (primary split)
    ab = ["NSFN", "NSFN-cnn", "NSFN-vis", "NSFN-mot", "NSFN-varied", "LF-gru", "Prob-gru", "V-gru"]
    a1 = p[p.method.isin(ab)].groupby("method")
    a2 = m[m.op.isin(["safe"]) & m.method.isin(ab)].groupby("method")
    print("\n## Ablations on test_id_p05\n")
    print(md(pd.DataFrame({"pair AP": ms(a1, "ap"), "R@1": ms(a1, "recall@1"), "map F1": ms(a2, "pair_f1"),
                           "closure P": ms(a2, "closure_precision"), "closure R": ms(a2, "closure_recall")}).reset_index()))


if __name__ == "__main__":
    main()
