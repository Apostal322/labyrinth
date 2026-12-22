"""Pair scorers for Phase II. Every method maps (c, q) -> score (higher = same place).

All scorers see the same agent-visible information: frame embeddings (frozen Phase I
encoders or the handcrafted ring-DFT descriptor) and the reported odometry stream. Each one
provides
  * ``pair_scores(fd, c, q)`` for pair benchmarks and
  * ``matrix(fd, tr)``: a (T, T) causal score matrix for one trajectory, with rows only for
    arrival frames (all other rows -inf), consumed by the shared mapper.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from labyrinth.datasets.revisit_sampling import FusionData

CACHE = Path("experiments/phase2/cache")
NEG_INF = -np.inf


# ----------------------------------------------------------------------------- embeddings
class Embeddings:
    """Per-frame embeddings for a split, cached on disk (inference only, no gradients)."""

    def __init__(self, name: str, checkpoint: str | None = None, ring_train_root: str = "data/labyrinth_v1"):
        self.name, self.checkpoint, self.ring_train_root = name, checkpoint, ring_train_root
        self._mem: dict[str, np.ndarray] = {}
        self._model = None
        self._ring = None

    def get(self, fd: FusionData) -> np.ndarray:
        d = fd.d
        key = f"{d.root.name}/{d.split}"
        if key in self._mem:
            return self._mem[key]
        path = CACHE / self.name / d.root.name / f"{d.split}.npy"
        if path.exists():
            e = np.load(path)
        else:
            e = self._compute(fd)
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, e)
        self._mem[key] = e
        return e

    def _compute(self, fd: FusionData) -> np.ndarray:
        from labyrinth.evaluation.benchmark import RENDER_SEED

        if self.checkpoint is None:  # handcrafted ring-DFT descriptor, statistics from v1 TRAIN
            from labyrinth.datasets.place_pairs import SplitData
            from labyrinth.evaluation import baselines as B

            if self._ring is None:
                self._ring = B.FeatureBaseline.fit("ring_dft", SplitData(self.ring_train_root, "train"))
            return B.embed_split_baseline(self._ring, fd.d, seed=RENDER_SEED)
        from labyrinth.models.inference import embed_split
        from labyrinth.training.checkpoints import load_checkpoint

        if self._model is None:
            self._model, _ = load_checkpoint(self.checkpoint, "cuda" if _cuda() else "cpu")
        dev = next(self._model.parameters()).device.type
        return embed_split(self._model, fd.d, device=dev, seed=RENDER_SEED)


def _cuda() -> bool:
    import torch

    return torch.cuda.is_available()


def _causal_rows(fd: FusionData, tr: int) -> tuple[int, int, np.ndarray]:
    s, e = int(fd.d.traj_start[tr]), int(fd.d.traj_end[tr])
    rows = np.flatnonzero(fd.arrival[s:e])
    return s, e, rows


def _blank(T: int) -> np.ndarray:
    return np.full((T, T), NEG_INF, dtype=np.float32)


# ----------------------------------------------------------------------------- scorers
class Scorer:
    name = "scorer"
    category = ""
    probabilistic = False

    def pair_scores(self, fd: FusionData, c: np.ndarray, q: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def matrix(self, fd: FusionData, tr: int) -> np.ndarray:
        """Default: evaluate pair_scores on every causal (q, c) for arrival rows q."""
        s, e, rows = _causal_rows(fd, tr)
        M = _blank(e - s)
        for r in rows:
            if r == 0:
                continue
            c = np.arange(s, s + r)
            M[r, :r] = self.pair_scores(fd, c, np.full(r, s + r))
        return M


@dataclass
class VisualCos(Scorer):
    emb: Embeddings
    category: str = "A:vision"

    @property
    def name(self) -> str:
        return f"V-{self.emb.name}"

    def pair_scores(self, fd, c, q):
        E = self.emb.get(fd)
        return (E[c] * E[q]).sum(1)

    def matrix(self, fd, tr):
        s, e, rows = _causal_rows(fd, tr)
        E = self.emb.get(fd)[s:e]
        S = E @ E.T
        M = _blank(e - s)
        tri = np.tril(np.ones_like(S, dtype=bool), k=-1)
        mask = np.zeros_like(tri)
        mask[rows] = True
        M[mask & tri] = S[mask & tri]
        return M


def _odo_mats(fd: FusionData, tr: int) -> tuple[np.ndarray, np.ndarray]:
    s, e = int(fd.d.traj_start[tr]), int(fd.d.traj_end[tr])
    dr = fd.dr[s:e, :2]
    L1 = np.abs(dr[:, None, :] - dr[None, :, :]).sum(-1)
    tc = fd.turns_cum[s:e]
    N = tc[:, None] - tc[None, :]
    return L1, N


@dataclass
class Gated(Scorer):
    """Odometry-gated visual matching (B2-B4). Non-learned; gate radius r tuned on val.

    * no commanded turn between c and q -> odometry is exact under turn slips:
      score = +BIG if displacement == 0 else -inf (hard constraint)
    * otherwise the candidate is admissible only if L1 displacement <= r; score = visual cosine
    """
    emb: Embeddings
    r: float = 2.0
    category: str = "B:odometry+vision (non-learned)"
    BIG: float = 10.0

    @property
    def name(self) -> str:
        return f"Gated-{self.emb.name}-r{self.r:g}"

    def _combine(self, vis, l1, n):
        out = np.where(l1 <= self.r, vis, NEG_INF)
        exact = n == 0
        return np.where(exact, np.where(l1 == 0, self.BIG, NEG_INF), out).astype(np.float32)

    def pair_scores(self, fd, c, q):
        E = self.emb.get(fd)
        l1, n = fd.odometry_terms(c, q)
        return self._combine((E[c] * E[q]).sum(1), l1, n)

    def matrix(self, fd, tr):
        V = VisualCos(self.emb).matrix(fd, tr)
        L1, N = _odo_mats(fd, tr)
        valid = np.isfinite(V)
        return np.where(valid, self._combine(V, L1, N), NEG_INF).astype(np.float32)


@dataclass
class Probabilistic(Scorer):
    """Probabilistic fusion with a hand-specified slip likelihood (B5).

    log-odds = a*cos + b                         (Platt-scaled visual evidence, 2 params fit on train)
             + log LR_odo(displacement, n turns; p_hat, eps)
    LR_odo = (1-p)^n * 1[d=0] / eps + (1 - (1-p)^n)   (no slip -> d must be 0; a slip makes d uninformative)
    With n = 0 this gives +log(1/eps) for d = 0 and -inf for d != 0.
    """
    emb: Embeddings
    a: float = 10.0
    b: float = -5.0
    p_hat: float = 0.05
    eps: float = 0.01
    category: str = "B:odometry+vision (hand-specified likelihood)"
    probabilistic: bool = True

    @property
    def name(self) -> str:
        return f"Prob-{self.emb.name}"

    def _lr(self, l1, n):
        q0 = (1 - self.p_hat) ** np.maximum(n, 0)  # n < 0 only in the masked non-causal triangle
        with np.errstate(divide="ignore"):
            return np.where(l1 == 0, np.log(q0 / self.eps + (1 - q0)), np.log(1 - q0))

    def pair_scores(self, fd, c, q):
        E = self.emb.get(fd)
        l1, n = fd.odometry_terms(c, q)
        return (self.a * (E[c] * E[q]).sum(1) + self.b + self._lr(l1, n)).astype(np.float32)

    def matrix(self, fd, tr):
        V = VisualCos(self.emb).matrix(fd, tr)
        L1, N = _odo_mats(fd, tr)
        valid = np.isfinite(V)
        out = np.where(valid, self.a * np.where(valid, V, 0) + self.b + self._lr(L1, N), NEG_INF)
        return out.astype(np.float32)


def linear_features(cos: np.ndarray, mot: np.ndarray) -> np.ndarray:
    """Handcrafted features for the linear-fusion control (LF)."""
    zero, l1, lnt, ldt = mot[:, 3], mot[:, 2], mot[:, 8], mot[:, 10]
    return np.column_stack([cos, zero, l1, lnt, zero * lnt, cos * zero, cos * lnt, ldt]).astype(np.float32)


@dataclass
class LinearFusion(Scorer):
    """Logistic regression on handcrafted pair features (learned control for NSFN)."""
    emb: Embeddings
    model: object = None
    category: str = "L:learned linear fusion"
    probabilistic: bool = True

    @property
    def name(self) -> str:
        return f"LF-{self.emb.name}"

    def features(self, fd, c, q):
        E = self.emb.get(fd)
        return linear_features((E[c] * E[q]).sum(1), fd.motion_features(c, q))

    def fit(self, fds: list[FusionData], pairs: list) -> "LinearFusion":
        from sklearn.linear_model import LogisticRegression

        X = np.concatenate([self.features(fd, p.c, p.q) for fd, p in zip(fds, pairs)])
        y = np.concatenate([p.label for p in pairs])
        self.model = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000).fit(X, y)
        return self

    def pair_scores(self, fd, c, q):
        return self.model.decision_function(self.features(fd, c, q)).astype(np.float32)


@dataclass
class NSFNScorer(Scorer):
    emb: Embeddings
    model: object = None
    tag: str = "NSFN"
    category: str = "N:neural fusion"
    probabilistic: bool = True

    @property
    def name(self) -> str:
        return self.tag

    def pair_scores(self, fd, c, q):
        from labyrinth.models.neural_fusion import nsfn_logits

        E = self.emb.get(fd)
        return nsfn_logits(self.model, E[c], E[q], fd.motion_features(c, q))


def fingerprint(scorer: Scorer) -> str:
    return hashlib.sha1(repr(scorer.__dict__.get("r", "")).encode() + scorer.name.encode()).hexdigest()[:8]
