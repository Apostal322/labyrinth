"""Calibration metrics for probabilistic pair scores."""

from __future__ import annotations

import numpy as np


def sigmoid(x: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=np.float64)))


def brier(p: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((np.asarray(p, dtype=np.float64) - y) ** 2))


def reliability(p: np.ndarray, y: np.ndarray, n_bins: int = 15) -> dict[str, np.ndarray]:
    """Equal-mass bins: mean predicted probability vs observed frequency per bin."""
    p = np.asarray(p, dtype=np.float64)
    order = np.argsort(p, kind="stable")
    bins = np.array_split(order, n_bins)
    conf = np.array([p[b].mean() for b in bins if len(b)])
    freq = np.array([y[b].mean() for b in bins if len(b)])
    count = np.array([len(b) for b in bins if len(b)])
    return {"confidence": conf, "frequency": freq, "count": count}


def ece(p: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    r = reliability(p, y, n_bins)
    w = r["count"] / r["count"].sum()
    return float(np.sum(w * np.abs(r["confidence"] - r["frequency"])))


def log_loss(p: np.ndarray, y: np.ndarray, eps: float = 1e-7) -> float:
    p = np.clip(np.asarray(p, dtype=np.float64), eps, 1 - eps)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
