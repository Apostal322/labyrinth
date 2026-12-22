"""Pair-classification, retrieval and threshold metrics (numpy / scikit-learn)."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def threshold_at_fpr(scores: np.ndarray, labels: np.ndarray, target_fpr: float = 0.01) -> float:
    """Smallest threshold whose FPR (score >= thr on negatives) is <= target. Fit on VALIDATION only."""
    neg = np.sort(scores[labels == 0])[::-1]
    if len(neg) == 0:
        return float(np.min(scores))
    k = int(np.floor(target_fpr * len(neg)))
    # predicting positive for score > neg[k] keeps at most k false positives
    thr = neg[k] if k < len(neg) else neg[-1]
    return float(np.nextafter(thr, np.inf))


def binary_metrics(scores: np.ndarray, labels: np.ndarray, threshold: float | None = None) -> dict[str, float]:
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels).astype(int)
    out: dict[str, float] = {"n": int(len(labels)), "n_pos": int(labels.sum())}
    if 0 < labels.sum() < len(labels):
        out["auroc"] = float(roc_auc_score(labels, scores))
        out["ap"] = float(average_precision_score(labels, scores))
    if threshold is not None:
        pred = scores >= threshold
        tp = int((pred & (labels == 1)).sum())
        fp = int((pred & (labels == 0)).sum())
        fn = int((~pred & (labels == 1)).sum())
        tn = int((~pred & (labels == 0)).sum())
        out.update({
            "threshold": float(threshold),
            "precision": tp / (tp + fp) if tp + fp else float("nan"),
            "recall": tp / (tp + fn) if tp + fn else float("nan"),
            "fpr": fp / (fp + tn) if fp + tn else float("nan"),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        })
    return out


def per_kind_rates(scores: np.ndarray, labels: np.ndarray, kinds: np.ndarray, threshold: float) -> dict[str, dict[str, float]]:
    """Recall per positive type and false-positive rate per negative type at a fixed threshold.

    Also AUROC of each negative type against *all* positives (how separable that kind is).
    """
    out: dict[str, dict[str, float]] = {}
    pos_scores = scores[labels == 1]
    for k in np.unique(kinds):
        m = kinds == k
        s = scores[m]
        lab = labels[m]
        rate = float((s >= threshold).mean())
        entry = {"n": int(m.sum()), ("recall" if lab[0] == 1 else "fpr"): rate}
        if lab[0] == 0 and len(pos_scores):
            y = np.r_[np.ones(len(pos_scores)), np.zeros(len(s))]
            entry["auroc_vs_all_pos"] = float(roc_auc_score(y, np.r_[pos_scores, s]))
        out[str(k)] = entry
    return out


def bootstrap_ci(values_fn, n_items: int, n_boot: int = 200, seed: int = 0, alpha: float = 0.05) -> tuple[float, float]:
    """Percentile bootstrap over resampled item indices; ``values_fn(idx) -> float``."""
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(n_boot):
        idx = rng.integers(n_items, size=n_items)
        try:
            stats.append(values_fn(idx))
        except ValueError:
            continue
    lo, hi = np.percentile(stats, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def retrieval_recall_at_k(emb: np.ndarray, place: np.ndarray, visit: np.ndarray, t: np.ndarray,
                          traj_start: np.ndarray, traj_end: np.ndarray, ks=(1, 5), gap: int = 10,
                          max_queries_per_traj: int = 100, seed: int = 0, sim_fn=None) -> dict[str, float]:
    """Loop-closure retrieval: for each revisit query, search only frames >= ``gap`` steps older.

    A query counts if at least one database frame shows the same cell from an earlier visit.
    Recall@K = fraction of queries with a correct place among the top-K most similar frames.
    """
    rng = np.random.default_rng(seed)
    hits = {k: 0 for k in ks}
    n_q = 0
    for s, e in zip(traj_start, traj_end):
        E = emb[s:e]
        P, V, T = place[s:e], visit[s:e], t[s:e]
        S = (E @ E.T) if sim_fn is None else sim_fn(s, e)
        cand = []
        for q in range(len(P)):
            db = T <= T[q] - gap
            if (db & (P == P[q]) & (V != V[q])).any():
                cand.append(q)
        if not cand:
            continue
        if len(cand) > max_queries_per_traj:
            cand = rng.choice(cand, size=max_queries_per_traj, replace=False)
        for q in cand:
            db = np.flatnonzero(T <= T[q] - gap)
            order = db[np.argsort(-S[q, db], kind="stable")]
            n_q += 1
            for k in ks:
                if (P[order[:k]] == P[q]).any():
                    hits[k] += 1
    out = {f"recall@{k}": hits[k] / n_q if n_q else float("nan") for k in ks}
    out["n_queries"] = n_q
    return out
