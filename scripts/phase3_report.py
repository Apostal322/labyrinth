"""Phase III protected-evaluation analysis: decision rule, hypotheses, win/tie/loss, figures.

Reads experiments/phase3/protected/*.csv and frozen.json. Applies ONLY the rules fixed in
docs/PHASE_III_PROTOCOL.md section 6 and the hypothesis tests in section 5. Writes
experiments/phase3/protected/analysis.json, report_tables.md and artifacts/phase3_*.png.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from labyrinth.evaluation.fusion_benchmark import paired_bootstrap  # noqa: E402

OUT = Path("experiments/phase3")
PR = OUT / "protected"
SWEEP = ["pt_id_p00", "pt_id_p01", "pt_id_p03", "pt_id_p05", "pt_id_p10", "pt_id_p15"]


def per_maze(per: pd.DataFrame, split: str, method: str, setting: str = "E", mapper: str = "plain") -> pd.DataFrame:
    if method in ("B1", "B0"):
        d = per[(per.split == split) & (per.method == method)]
    else:
        d = per[(per.split == split) & (per.method == method) & (per.setting == setting) & (per.mapper == mapper)]
    return d.groupby("traj_id")[["pair_f1", "incorrect_merges", "correct_closures", "pred_closures", "gt_revisits",
                                 "collapsed"]].mean()


def compare(per, split, a, b, sa="E", sb="E", ma="plain", mb="plain") -> dict:
    A, B = per_maze(per, split, a, sa, ma), per_maze(per, split, b, sb, mb)
    if A.empty or B.empty:
        return {}
    idx = A.index.intersection(B.index)
    A, B = A.loc[idx], B.loc[idx]
    r = paired_bootstrap(A.pair_f1.to_numpy(), B.pair_f1.to_numpy())
    fm = paired_bootstrap(A.incorrect_merges.to_numpy(), B.incorrect_merges.to_numpy())
    prec = lambda D: float(D.correct_closures.sum() / max(D.pred_closures.sum(), 1e-9))
    rec = lambda D: float(D.correct_closures.sum() / max(D.gt_revisits.sum(), 1e-9))
    return {"split": split, "a": a, "b": b, "a_f1": float(A.pair_f1.mean()), "b_f1": float(B.pair_f1.mean()),
            "f1_diff": r["mean_diff"], "ci_lo": r["ci_lo"], "ci_hi": r["ci_hi"], "dz": r["cohens_dz"], "n_mazes": r["n_mazes"],
            "fm_diff": fm["mean_diff"], "fm_ci": [fm["ci_lo"], fm["ci_hi"]], "a_prec": prec(A), "b_prec": prec(B),
            "a_recall": rec(A), "b_recall": rec(B), "a_collapsed": int(A.collapsed.sum()), "b_collapsed": int(B.collapsed.sum()),
            "verdict": "win" if r["ci_lo"] > 0 else ("loss" if r["ci_hi"] < 0 else "tie")}


def seed_spread(per, split, method, setting="E") -> list[float]:
    d = per[(per.split == split) & (per.method == method) & (per.setting == setting) & (per.mapper == "plain")]
    return d.groupby("seed")["pair_f1"].mean().round(4).tolist()


def main() -> None:
    fr = json.loads((OUT / "frozen.json").read_text())
    per = pd.read_csv(PR / "map_per_maze.csv", keep_default_na=False, na_values=[""])
    mm = pd.read_csv(PR / "map_metrics.csv", keep_default_na=False, na_values=[""])
    pm = pd.read_csv(PR / "pair_metrics.csv", keep_default_na=False, na_values=[""])
    F, Bs = fr["final"], fr["baseline"]
    tol = fr["tolerances"]
    res: dict = {"final": F, "baseline": Bs}
    # ---------------- primary
    p = compare(per, "pt_id_p05", F, Bs)
    checks = {"ci_lower_gt_0": p["ci_lo"] > 0, "fm_increase_le_tol": p["fm_diff"] <= tol["fm_increase"],
              "precision_drop_le_tol": (p["b_prec"] - p["a_prec"]) <= tol["precision_drop"],
              "recall_ge_floor": p["a_recall"] >= tol["recall_floor"], "no_more_collapse": p["a_collapsed"] <= p["b_collapsed"]}
    p["checks"] = checks
    p["supported"] = all(checks.values())
    p["tradeoff"] = checks["ci_lower_gt_0"] and not p["supported"]
    p["seed_f1"] = {F: seed_spread(per, "pt_id_p05", F), Bs: seed_spread(per, "pt_id_p05", Bs)}
    res["primary"] = p
    # ---------------- co-primary exact-odometry safety
    f00 = per_maze(per, "pt_id_p00", F)
    res["exact_odometry"] = {"final_f1": float(f00.pair_f1.mean()), "B1_f1": float(per_maze(per, "pt_id_p00", "B1").pair_f1.mean()),
                             "bound": "final >= B1 - 0.01", "passed": bool(f00.pair_f1.mean() >= 1.0 - 0.01),
                             "mazes_below_0.99": int((f00.pair_f1 < 0.99).sum()), "seed_f1": seed_spread(per, "pt_id_p00", F)}
    # ---------------- hypotheses
    H = {}
    h1 = compare(per, "pt_id_p05", F, "A1")
    H["H1"] = {**h1, "falsified": not (h1["ci_lo"] > 0)}
    h2a = compare(per, "pt_long_p05", F, "A1")
    h2b = compare(per, "pt_long_p05", F, fr["short_ablation"])
    gap = json.loads((PR / "long_gap_ap.json").read_text()) if (PR / "long_gap_ap.json").exists() else {}
    long_bins = ("[400,1000)", "[1000,1000000000)")

    def gap_gain(ref: str) -> dict:  # seed-mean AP gain of the final model over `ref` in each dt >= 400 bin
        return {b: round(gap[f"{F}|{b}"]["mean"] - gap[f"{ref}|{b}"]["mean"], 4)
                for b in long_bins if f"{F}|{b}" in gap and f"{ref}|{b}" in gap}

    g_a1, g_short = gap_gain("A1"), gap_gain(fr["short_ablation"])
    improves = lambda g: bool(g) and all(v > 0 for v in g.values())  # noqa: E731
    # Protocol section 5: falsified if there is no improvement in the dt >= 400 bins, or a map-F1 CI includes 0.
    # Both registered references (A1 and the short-trajectory ablation) must be beaten.
    H["H2"] = {"vs_A1": h2a, "vs_short": h2b, "gap_bins": gap, "gap_gain_vs_A1": g_a1, "gap_gain_vs_short": g_short,
               "falsified": not (improves(g_a1) and improves(g_short)
                                 and h2a.get("ci_lo", -1) > 0 and h2b.get("ci_lo", -1) > 0)}
    h3a = compare(per, "pt_var", F, F, "E", "F")
    h3b = compare(per, "pt_id_p00", F, "B1")
    H["H3"] = {"E_vs_F_on_pt_var": h3a, "E_vs_B1_on_p00": h3b,
               "falsified": not (h3a.get("ci_lo", -1) > 0) or (h3b.get("f1_diff", -1) < -0.01)}
    h4 = compare(per, "pt_id_p05", F, F, ma="confirm", mb="plain")
    H["H4"] = {**h4, "falsified": not (h4.get("fm_ci", [0, 0])[1] < 0) or h4.get("a_recall", 0) < tol["recall_floor"]}
    h5a = compare(per, "pt_app_p05", f"{F}@cnn_aug", f"{F}@cnn")
    h5b = compare(per, "pt_id_p05", f"{F}@cnn_aug", f"{F}@cnn")
    h5c = compare(per, "pt_app_noisy_p05", f"{F}@cnn_aug", f"{F}@cnn")
    H["H5"] = {"pt_app": h5a, "pt_id": h5b, "pt_app_noisy": h5c,
               "falsified": not (h5a.get("ci_lo", -1) > 0) or (h5b.get("f1_diff", 0) < -0.01)}
    res["hypotheses"] = H
    # ---------------- win/tie/loss matrix (final vs baseline, vs B1, vs A1)
    wtl = []
    for split in sorted(per.split.unique()):
        for b in (Bs, "B1", "A1", "B5"):
            c = compare(per, split, F, b)
            if c:
                wtl.append({k: c[k] for k in ("split", "b", "a_f1", "b_f1", "f1_diff", "ci_lo", "ci_hi", "verdict", "fm_diff",
                                              "a_prec", "b_prec", "n_mazes")})
    res["win_tie_loss"] = wtl
    (PR / "analysis.json").write_text(json.dumps(res, indent=2, default=float))
    # ---------------- tables
    lines = [f"# Phase III protected evaluation (final={F}, baseline={Bs})\n"]
    W = pd.DataFrame(wtl)
    lines.append("## Win / tie / loss (paired maze bootstrap, map pair F1, setting E)\n")
    lines.append(W.round(3).to_markdown(index=False) if hasattr(W, "to_markdown") and False else W.round(3).to_string(index=False))
    agg = mm[(mm.mapper.isin(["plain", "-"]))].groupby(["split", "method", "setting"])[
        ["pair_f1", "closure_precision", "closure_recall", "false_merges_per_maze", "collapse_freq", "fragmentation"]].mean()
    lines.append("\n## Map metrics (seed mean)\n")
    lines.append(agg.round(3).to_string())
    pa = pm.groupby(["split", "method", "setting"])[["ap", "auroc", "recall@1", "ece", "brier"]].mean()
    lines.append("\n## Genuine-revisit pairs (seed mean)\n")
    lines.append(pa.round(3).to_string())
    (PR / "report_tables.md").write_text("\n".join(lines))
    # ---------------- figures
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    xs = [0, 1, 3, 5, 10, 15]
    for m, c in ((F, "#d62728"), (Bs, "#1f77b4"), ("B1", "#2ca02c")):
        mu, sd = [], []
        for sp in SWEEP:
            if m == "B1":
                v = per_maze(per, sp, "B1").pair_f1
                mu.append(v.mean()); sd.append(0)
            else:
                s = mm[(mm.split == sp) & (mm.method == m) & (mm.setting == "E") & (mm.mapper == "plain")].groupby("seed")["pair_f1"].mean()
                mu.append(s.mean()); sd.append(s.std())
        ax[0].errorbar(xs, mu, yerr=sd, marker="o", color=c, capsize=2, label=m)
    ax[0].set_xlabel("silent turn-slip rate (%)"); ax[0].set_ylabel("map pair F1"); ax[0].legend()
    ax[0].set_title("Protected noise sweep (setting E: online-estimated reliability)", fontsize=9)
    Wf = W[W.b == Bs]
    colors = {"win": "#2ca02c", "tie": "#bbbbbb", "loss": "#d62728"}
    ax[1].barh(Wf.split, Wf.f1_diff, xerr=[Wf.f1_diff - Wf.ci_lo, Wf.ci_hi - Wf.f1_diff], color=[colors[v] for v in Wf.verdict])
    ax[1].axvline(0, color="k", lw=0.8)
    ax[1].set_title(f"{F} minus {Bs}: map F1 difference, 95% CI", fontsize=9)
    fig.tight_layout()
    fig.savefig("artifacts/phase3_protected.png", dpi=130)
    print(json.dumps({k: res[k] for k in ("primary", "exact_odometry")}, indent=1, default=float))
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk in ("falsified", "f1_diff", "ci_lo", "ci_hi")} for k, v in H.items()},
                     indent=1, default=float))
    print(W.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
