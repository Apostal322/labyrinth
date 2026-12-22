"""Aggregate benchmark / mapping CSVs into markdown tables (mean +/- std over training seeds).

    python scripts/summarize.py --bench experiments/<bench_dir> --map experiments/<map_dir> > docs/results_tables.md
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd


def md(df: pd.DataFrame, index: bool = False) -> str:
    """Minimal markdown table writer (avoids the optional 'tabulate' dependency)."""
    if index:
        df = df.reset_index()
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        cells = []
        for v in r:
            if isinstance(v, float):
                cells.append("-" if pd.isna(v) else f"{v:.3f}")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def family(name: str) -> str:
    m = re.match(r"(cnn|gru)_s\d+$", name)
    return {"cnn": "CNN (learned)", "gru": "CNN+GRU (learned)"}[m.group(1)] if m else name


def fmt(mean: float, std: float, n: int) -> str:
    if pd.isna(mean):
        return "-"
    return f"{mean:.3f} +/- {std:.3f}" if n > 1 and pd.notna(std) else f"{mean:.3f}"


def table(df: pd.DataFrame, cols: list[str], index: str = "method") -> str:
    df = df.copy()
    df["family"] = df[index].map(family)
    rows = []
    for (split, fam), d in df.groupby(["split", "family"], sort=False):
        r = {"split": split, "method": fam, "n_seeds": len(d)}
        for c in cols:
            if c in d:
                r[c] = fmt(d[c].mean(), d[c].std(), len(d))
        rows.append(r)
    return md(pd.DataFrame(rows))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--bench", type=Path)
    p.add_argument("--map", type=Path)
    a = p.parse_args()
    if a.bench:
        pm = pd.read_csv(a.bench / "pair_metrics.csv")
        print("## Place recognition (pairs), thresholds calibrated on val at FPR<=1%\n")
        print(table(pm, ["auroc", "ap", "ap_ci_lo", "ap_ci_hi", "recall", "fpr", "recall@1", "recall@5"]))
        sm = pd.read_csv(a.bench / "slice_metrics.csv")
        kinds = sm[sm["slice"].str.startswith("kind=")].copy()
        kinds["metric"] = kinds["recall"].where(kinds["recall"].notna(), kinds["fpr"])
        kinds["family"] = kinds["method"].map(family)
        piv = kinds.groupby(["split", "family", "slice"])["metric"].mean().unstack("slice")
        print("\n## Per pair type at the val operating threshold (recall for positives, FPR for negatives)\n")
        print(md(piv, index=True))
        aur = kinds.groupby(["split", "family", "slice"])["auroc_vs_all_pos"].mean().unstack("slice").dropna(axis=1, how="all")
        print("\n## Separability of each negative type from all positives (AUROC)\n")
        print(md(aur, index=True))
        dens = sm[sm["slice"].str.startswith("landmark_density=")].copy()
        dens["family"] = dens["method"].map(family)
        piv = dens.groupby(["split", "family", "slice"])["ap"].mean().unstack("slice")
        print("\n## AP by landmark density (E3: fewer landmarks = more aliasing)\n")
        print(md(piv, index=True))
    if a.map:
        mm = pd.read_csv(a.map / "mapping_metrics.csv")
        print("\n## Topological mapping (E5)\n")
        print(table(mm, ["closure_precision", "closure_recall", "incorrect_merges", "missed_revisits", "pair_f1",
                         "node_ratio", "node_purity", "edge_precision", "edge_recall", "path_ratio_median"]))


if __name__ == "__main__":
    main()
