"""Non-learned place-recognition baselines and a privileged ceiling.

Information categories
----------------------
A. partial visual observations only (same inputs as the CNN):
   - ``random_cnn``     : untrained CNN with the same architecture (random embeddings)
   - ``raw_pixel``      : cosine similarity of mean-centred raw pixels
   - ``raw_pixel_rot``  : max cosine over the 4 rotations of frame B (rotation-aware raw matching)
   - ``ring_dft``       : handcrafted rotation-invariant descriptor: per colour channel, the
                          DFT magnitude of each square ring of cells around the agent
                          (90-degree rotations are circular shifts of a ring -> invariant)
C. PRIVILEGED (not comparable; information ceiling only):
   - ``clean_signature`` : 1 if the noise-free rotation-invariant views are identical. A pair of
                           different cells with identical clean views is indistinguishable from a
                           single frame by *any* single-frame method.
"""

from __future__ import annotations

import numpy as np

from labyrinth.datasets.place_pairs import SplitData

TILE = 4


def _cell_means(img: np.ndarray) -> np.ndarray:
    """(N, 3, 28, 28) -> (N, 3, 7, 7) mean colour per cell."""
    N, C, H, W = img.shape
    return img.reshape(N, C, H // TILE, TILE, W // TILE, TILE).mean(axis=(3, 5))


def _ring_indices(v: int = 7) -> list[np.ndarray]:
    c = v // 2
    rings = []
    for r in range(1, c + 1):
        coords = []
        # clockwise walk around the ring starting top-left
        for x in range(c - r, c + r):
            coords.append((c - r, x))
        for y in range(c - r, c + r):
            coords.append((y, c + r))
        for x in range(c + r, c - r, -1):
            coords.append((c + r, x))
        for y in range(c + r, c - r, -1):
            coords.append((y, c - r))
        rings.append(np.array([y * v + x for y, x in coords]))
    return rings


def ring_dft_features(img: np.ndarray) -> np.ndarray:
    cm = _cell_means(img)
    N, C = cm.shape[:2]
    flat = cm.reshape(N, C, -1)
    feats = [flat[:, :, 24]]  # centre cell colour
    for idx in _ring_indices(7):
        seq = flat[:, :, idx]
        feats.append(np.abs(np.fft.rfft(seq, axis=-1)).reshape(N, -1) / len(idx))
    return np.concatenate([f.reshape(N, -1) for f in feats], axis=1).astype(np.float32)


def _normalize(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)


class FeatureBaseline:
    """Embeds frames into vectors; similarity = cosine."""

    def __init__(self, name: str, mean: np.ndarray | None = None, std: np.ndarray | None = None):
        self.name = name
        self.mean, self.std = mean, std

    def features(self, img: np.ndarray) -> np.ndarray:
        if self.name == "raw_pixel":
            f = img.reshape(len(img), -1)
        elif self.name == "ring_dft":
            f = ring_dft_features(img)
        else:
            raise ValueError(self.name)
        if self.mean is not None:
            f = (f - self.mean) / self.std
        return _normalize(f)

    @classmethod
    def fit(cls, name: str, train: SplitData, n: int = 5000, seed: int = 0) -> "FeatureBaseline":
        """Standardisation statistics from TRAIN frames only."""
        rng = np.random.default_rng(seed)
        idx = rng.choice(train.n, size=min(n, train.n), replace=False)
        img = train.render_eval(idx, seed=seed)
        tmp = cls(name)
        f = tmp.features(img) if name != "raw_pixel" else img.reshape(len(img), -1)
        if name == "raw_pixel":
            return cls(name, f.mean(0), np.ones(f.shape[1], dtype=np.float32))
        raw = ring_dft_features(img)
        del f
        return cls(name, raw.mean(0), raw.std(0) + 1e-6)


def embed_split_baseline(base: FeatureBaseline, data: SplitData, seed: int = 0, batch: int = 2048) -> np.ndarray:
    out = None
    for b in range(0, data.n, batch):
        idx = np.arange(b, min(b + batch, data.n))
        f = base.features(data.render_eval(idx, seed))
        if out is None:
            out = np.empty((data.n, f.shape[1]), dtype=np.float32)
        out[idx] = f
    return out


def raw_rot_pair_scores(data: SplitData, i: np.ndarray, j: np.ndarray, mean: np.ndarray, seed: int = 0) -> np.ndarray:
    """max_k cos(A, rot90(B, k)) on mean-centred pixels."""
    a = data.render_eval(i, seed)
    b = data.render_eval(j, seed)
    m = mean.reshape(1, *a.shape[1:])
    A = _normalize((a - m).reshape(len(a), -1))
    best = np.full(len(a), -np.inf, dtype=np.float32)
    for k in range(4):
        bk = np.rot90(b, k, axes=(2, 3))
        Bk = _normalize((bk - np.rot90(m, k, axes=(2, 3))).reshape(len(b), -1))
        best = np.maximum(best, (A * Bk).sum(1))
    return best


def clean_signature_scores(data: SplitData, i: np.ndarray, j: np.ndarray) -> np.ndarray:
    """PRIVILEGED ceiling: uses noise-free view codes."""
    return (data.sig[i] == data.sig[j]).astype(np.float32)
