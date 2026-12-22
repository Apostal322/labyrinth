"""Figures for docs/RESULTS.md from saved CSVs (no models are loaded).

    python scripts/make_figures.py --bench experiments/<benchmark_dir> --map experiments/<mapping_dir>
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SPLITS = ["test_id", "test_struct", "test_size", "test_appearance"]
LABELS = {"test_id": "in-dist.", "test_struct": "held-out\nfamily", "test_size": "larger\nmazes",
          "test_appearance": "unseen\nthemes"}
METHODS = [("random_cnn", "untrained CNN", "#bdbdbd"), ("raw_pixel_rot", "rot.-aware pixels", "#9ecae1"),
           ("ring_dft", "ring-DFT (handcrafted)", "#4292c6"), ("cnn", "CNN (learned)", "#f16913"),
           ("gru", "CNN+GRU (learned)", "#a63603")]


def fam(s: pd.Series) -> pd.Series:
    return s.str.replace(r"_s\d$", "", regex=True)


def bars(ax, df: pd.DataFrame, metric: str, methods, title: str, ceiling: str | None = "clean_signature"):
    df = df.assign(fam=fam(df.method))
    w = 0.8 / len(methods)
    x = np.arange(len(SPLITS))
    for k, (m, lab, col) in enumerate(methods):
        d = df[df.fam == m].groupby("split")[metric]
        mu = d.mean().reindex(SPLITS)
        sd = d.std().reindex(SPLITS).fillna(0)
        ax.bar(x + (k - (len(methods) - 1) / 2) * w, mu, w, yerr=sd, label=lab, color=col, capsize=2)
    if ceiling is not None:
        c = df[df.fam == ceiling].set_index("split")[metric].reindex(SPLITS)
        for xi, v in zip(x, c):
            ax.plot([xi - 0.42, xi + 0.42], [v, v], "k--", lw=1)
        ax.plot([], [], "k--", lw=1, label="single-frame ceiling (privileged)")
    ax.set_xticks(x, [LABELS[s] for s in SPLITS])
    ax.set_title(title, fontsize=10)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--bench", type=Path, required=True)
    p.add_argument("--map", type=Path)
    p.add_argument("--out", type=Path, default=Path("artifacts"))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    pm = pd.read_csv(a.bench / "pair_metrics.csv")
    e2 = pd.read_csv(a.bench / "e2_control" / "e2_far_pairs.csv")
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    bars(axes[0], pm, "auroc", METHODS, "E1/E4: same-place AUROC, all pairs (6000/split)")
    axes[0].set_ylim(0.4, 1.0)
    bars(axes[1], e2, "auroc", METHODS[1:], "E2 control: AUROC on revisit pairs >= 8 steps apart")
    axes[1].set_ylim(0.4, 1.0)
    bars(axes[2], pm.dropna(subset=["recall@1"]), "recall@1", [m for m in METHODS if m[0] != "raw_pixel_rot"],
         "Loop-closure retrieval Recall@1", ceiling=None)
    axes[2].set_ylim(0, 0.5)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=6, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(a.out / "fig_place_recognition.png", dpi=130)
    print("saved", a.out / "fig_place_recognition.png")

    if a.map:
        mm = pd.read_csv(a.map / "mapping_metrics.csv")
        mm = mm.assign(fam=fam(mm.method))
        order = [("no_closure", "no closure (moved flag only)", "#d9d9d9"), ("ring_dft", "ring-DFT", "#4292c6"),
                 ("cnn", "CNN", "#f16913"), ("gru", "CNN+GRU", "#a63603"),
                 ("dead_reckoning", "dead reckoning (odometry)", "#74c476"), ("oracle", "oracle (privileged)", "#252525")]
        splits = list(dict.fromkeys(mm.split))
        fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
        for ax, metric, title in zip(axes, ["pair_f1", "closure_precision", "node_ratio"],
                                     ["E5: same-place pair F1", "E5: loop-closure precision", "E5: nodes / true places"]):
            w = 0.8 / len(order)
            x = np.arange(len(splits))
            for k, (m, lab, col) in enumerate(order):
                d = mm[mm.fam == m].groupby("split")[metric]
                ax.bar(x + (k - (len(order) - 1) / 2) * w, d.mean().reindex(splits), w,
                       yerr=d.std().reindex(splits).fillna(0), color=col, label=lab, capsize=2)
            ax.set_xticks(x, [s.replace("test_", "") for s in splits], fontsize=8)
            ax.set_title(title, fontsize=10)
        axes[2].axhline(1.0, color="k", lw=0.8)
        h, l = axes[0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=6, fontsize=8, frameon=False)
        fig.tight_layout(rect=(0, 0.07, 1, 1))
        fig.savefig(a.out / "fig_mapping.png", dpi=130)
        print("saved", a.out / "fig_mapping.png")


if __name__ == "__main__":
    main()
