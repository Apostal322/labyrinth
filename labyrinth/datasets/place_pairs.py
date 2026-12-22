"""Split loading, place labels, pair sampling and temporal windows.

Model inputs are built only from ``obs.npz`` (codes, prev_action, moved, theme).
Labels (place identity, visit identity, aliasing signature, negative type) come from
the PRIVILEGED ``labels.npz`` and are used only as training/evaluation targets.

Pair definitions (all pairs are within one trajectory = one maze):
  positive / same_visit : same cell, same contiguous stay (different heading or time)
  positive / revisit    : same cell, different visits (agent left and came back)
  negative / near       : different cells at Manhattan distance 1-2
  negative / aliased    : different cells whose clean rotation-invariant views are identical
                          (indistinguishable from one clean frame)
  negative / random     : any different cell in the same maze
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from labyrinth.environments.observations import NoiseConfig, canonical_signature, render_batch
from labyrinth.environments.simulator import NO_ACTION

POS_TYPES = ("same_visit", "revisit")


def guard_protected(root: Path, split: str) -> None:
    """Phase III protected test splits may only be opened for the final, pre-registered evaluation.

    A split is protected if its directory holds a ``PROTECTED`` marker file. Opening one requires
    the environment variable LABYRINTH_PROTECTED_EVAL=1 (set only by the final evaluation command).
    """
    import os

    if (Path(root) / split / "PROTECTED").exists() and os.environ.get("LABYRINTH_PROTECTED_EVAL") != "1":
        raise PermissionError(f"{split} is a protected Phase III test split; set LABYRINTH_PROTECTED_EVAL=1 "
                              "only for the frozen final evaluation")
NEG_TYPES = ("near", "aliased", "random")


class SplitData:
    def __init__(self, root: Path | str, split: str):
        self.root = Path(root)
        self.split = split
        d = self.root / split
        guard_protected(self.root, split)
        obs = np.load(d / "obs.npz")
        self.codes = obs["codes"]
        self.prev_action = obs["prev_action"].astype(np.int64)
        self.moved = obs["moved"].astype(bool)
        self.traj_id = obs["traj_id"].astype(np.int64)
        self.t = obs["t"].astype(np.int64)
        self.theme = obs["theme"].astype(np.int64)
        lab = np.load(d / "labels.npz")  # PRIVILEGED
        self._pos = lab["pos"].astype(np.int64)
        self._heading = lab["heading"].astype(np.int64)
        self.meta = json.loads((self.root / "dataset.json").read_text())
        self.noise = NoiseConfig.from_dict(self.meta["config"].get("noise"))
        override = d / "render_noise.json"  # Phase III: per-split sensor-noise override
        if override.exists():
            self.noise = NoiseConfig.from_dict(json.loads(override.read_text()))
        self.n = len(self.codes)
        self.n_traj = int(self.traj_id.max()) + 1
        self.traj_start = np.searchsorted(self.traj_id, np.arange(self.n_traj))
        self.traj_end = np.append(self.traj_start[1:], self.n)
        self._build_labels()

    # ---------------------------------------------------------------- privileged labels
    def _build_labels(self) -> None:
        tid, pos = self.traj_id, self._pos
        self.place = tid * 10_000 + pos[:, 0] * 100 + pos[:, 1]
        change = np.ones(self.n, dtype=bool)
        change[1:] = (self.place[1:] != self.place[:-1]) | (tid[1:] != tid[:-1])
        self.visit = np.cumsum(change) - 1
        sig_ids: dict[bytes, int] = {}
        self.sig = np.array([sig_ids.setdefault(canonical_signature(c), len(sig_ids)) for c in self.codes], dtype=np.int64)
        self.place_frames: dict[int, np.ndarray] = {}
        groups: dict[int, list[int]] = defaultdict(list)
        for i, p in enumerate(self.place.tolist()):
            groups[p].append(i)
        self.place_frames = {p: np.asarray(v) for p, v in groups.items()}

    def positions(self) -> np.ndarray:
        """PRIVILEGED ground-truth cell of each frame (evaluation / visualization only)."""
        return self._pos

    def headings(self) -> np.ndarray:
        return self._heading

    def dataset_version(self) -> str:
        return self.meta["version"]

    # ---------------------------------------------------------------- rendering
    def render(self, idx: np.ndarray, rng: np.random.Generator | None, banks: np.ndarray | None = None) -> np.ndarray:
        """``banks``: optional per-row appearance (len(idx) rows; broadcast over window columns)."""
        idx = np.asarray(idx)
        flat = idx.reshape(-1)
        safe = np.where(flat < 0, 0, flat)
        if banks is not None and idx.ndim == 2:
            banks = np.repeat(banks, idx.shape[1], axis=0)
        img = render_batch(self.codes[safe], self.theme[safe], self.noise, rng, banks=banks)
        img[flat < 0] = 0.0
        return img.reshape(*idx.shape, *img.shape[1:])

    def render_eval(self, idx: np.ndarray, seed: int = 0) -> np.ndarray:
        """Deterministic noisy rendering: noise depends only on (frame index, seed)."""
        idx = np.asarray(idx).reshape(-1)
        out = np.empty((len(idx), 3, self.codes.shape[1] * 4, self.codes.shape[2] * 4), dtype=np.float32)
        for k, i in enumerate(idx):
            if i < 0:
                out[k] = 0
                continue
            rng = np.random.default_rng([seed, int(i)])
            out[k] = render_batch(self.codes[i:i + 1], self.theme[i:i + 1], self.noise, rng)[0]
        return out

    def windows(self, idx: np.ndarray, T: int) -> np.ndarray:
        """(B, T) frame indices of the causal window ending at idx (-1 = padding before t=0)."""
        idx = np.asarray(idx)
        offs = np.arange(-(T - 1), 1)
        w = idx[:, None] + offs[None, :]
        start = self.traj_start[self.traj_id[idx]]
        return np.where(w >= start[:, None], w, -1)

    def window_proprio(self, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        safe = np.where(w < 0, 0, w)
        a = np.where(w < 0, NO_ACTION, self.prev_action[safe])
        m = np.where(w < 0, False, self.moved[safe])
        return a, m


@dataclass
class PairBatch:
    i: np.ndarray
    j: np.ndarray
    label: np.ndarray   # 1 = same place
    kind: np.ndarray    # string labels from POS_TYPES / NEG_TYPES


class PairSampler:
    """Samples balanced same/different-place pairs with hard negatives."""

    def __init__(self, data: SplitData, revisit_frac: float = 0.5,
                 neg_mix: tuple[float, float, float] = (1 / 3, 1 / 3, 1 / 3)):
        self.d = data
        self.revisit_frac = revisit_frac
        self.neg_mix = np.asarray(neg_mix) / np.sum(neg_mix)
        d = data
        sizes = np.array([len(d.place_frames[p]) for p in d.place])
        self.pos_anchor = np.flatnonzero(sizes >= 2)
        # per-trajectory structures for negatives
        self.traj_frames = [np.arange(s, e) for s, e in zip(d.traj_start, d.traj_end)]
        pos = d.positions()
        self.near: dict[int, np.ndarray] = {}
        self.sig_frames: dict[tuple[int, int], np.ndarray] = {}
        for tr, frames in enumerate(self.traj_frames):
            places = np.unique(d.place[frames])
            ppos = np.stack([(places % 10_000) // 100, places % 100], axis=1)
            dist = np.abs(ppos[:, None, :] - ppos[None, :, :]).sum(-1)
            for a, p in enumerate(places):
                nb = places[(dist[a] >= 1) & (dist[a] <= 2)]
                if len(nb):
                    self.near[int(p)] = np.concatenate([d.place_frames[int(q)] for q in nb])
            groups: dict[int, list[int]] = defaultdict(list)
            for f in frames:
                groups[int(d.sig[f])].append(int(f))
            for s, v in groups.items():
                self.sig_frames[(tr, s)] = np.asarray(v)
        del pos

    def _positive(self, rng: np.random.Generator) -> tuple[int, int, str]:
        d = self.d
        i = int(self.pos_anchor[rng.integers(len(self.pos_anchor))])
        cand = d.place_frames[int(d.place[i])]
        cand = cand[cand != i]
        if rng.random() < self.revisit_frac:
            other = cand[d.visit[cand] != d.visit[i]]
            if len(other):
                return i, int(other[rng.integers(len(other))]), "revisit"
        j = int(cand[rng.integers(len(cand))])
        return i, j, ("same_visit" if d.visit[j] == d.visit[i] else "revisit")

    def _negative(self, rng: np.random.Generator) -> tuple[int, int, str]:
        d = self.d
        tr = int(rng.integers(d.n_traj))
        frames = self.traj_frames[tr]
        kind = NEG_TYPES[rng.choice(3, p=self.neg_mix)]
        for _ in range(20):
            i = int(frames[rng.integers(len(frames))])
            if kind == "near":
                c = self.near.get(int(d.place[i]))
            elif kind == "aliased":
                c = self.sig_frames[(tr, int(d.sig[i]))]
                c = c[d.place[c] != d.place[i]]
            else:
                c = frames[d.place[frames] != d.place[i]]
            if c is not None and len(c):
                return i, int(c[rng.integers(len(c))]), kind
        c = frames[d.place[frames] != d.place[i]]
        return i, int(c[rng.integers(len(c))]), "random"

    def sample(self, n: int, rng: np.random.Generator, pos_frac: float = 0.5) -> PairBatch:
        n_pos = int(round(n * pos_frac))
        out = [self._positive(rng) for _ in range(n_pos)] + [self._negative(rng) for _ in range(n - n_pos)]
        i, j, kind = zip(*out)
        label = np.array([1] * n_pos + [0] * (n - n_pos), dtype=np.float32)
        return PairBatch(np.array(i), np.array(j), label, np.array(kind))


def fixed_eval_pairs(data: SplitData, n: int, seed: int) -> PairBatch:
    """Deterministic evaluation pair set for a split."""
    return PairSampler(data).sample(n, np.random.default_rng([seed, 991]))
