"""Genuine-revisit labels, dead-reckoned motion features and dt-matched pair sampling.

Definitions are frozen in docs/PHASE_II_DESIGN.md section 4:

* query q: an arrival frame (reported moved = True)
* genuine revisit: same true cell, t_q - t_c >= MIN_DT (20) and the agent reached
  geodesic distance >= MIN_DEPARTURE (3) from the cell between c and q
* short-range revisit: same cell, earlier visit, but not genuine
* negatives share q and are dt-matched to the positive: |t_c- - t_c+| <= max(5, 0.25 dt+)

Motion features use ONLY the reported stream (commanded actions + reported moved). Labels
use privileged positions and maze geometry.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from labyrinth.datasets.noisy_trajectories import dead_reckon
from labyrinth.datasets.place_pairs import SplitData
from labyrinth.environments.maze import HEADING_DELTAS
from labyrinth.environments.simulator import LEFT, RIGHT

MIN_DT = 20
MIN_DEPARTURE = 3
NEG_TYPES = ("aliased", "near", "random")
N_MOTION_FEATS = 11


def _bfs(grid: np.ndarray, src: tuple[int, int]) -> np.ndarray:
    n = grid.shape[0]
    dist = np.full(grid.shape, -1, dtype=np.int32)
    dist[src] = 0
    q = deque([src])
    while q:
        r, c = q.popleft()
        for dr, dc in HEADING_DELTAS:
            nr, nc = r + int(dr), c + int(dc)
            if 0 <= nr < n and 0 <= nc < n and grid[nr, nc] == 0 and dist[nr, nc] < 0:
                dist[nr, nc] = dist[r, c] + 1
                q.append((nr, nc))
    return dist


@dataclass
class PairSet:
    c: np.ndarray        # earlier (candidate) frame
    q: np.ndarray        # later (query) frame
    label: np.ndarray    # 1 = same cell
    kind: np.ndarray     # genuine | short | aliased | near | random
    far_similar: np.ndarray  # aliased negatives at geodesic >= 5


class FusionData:
    """A v2 split with reported-odometry tracks and privileged revisit labels."""

    def __init__(self, root: Path | str, split: str):
        self.d = SplitData(root, split)
        d = self.d
        lab = np.load(Path(root) / split / "labels.npz")
        self.true_moved = lab["true_moved"] if "true_moved" in lab.files else d.moved
        # ---- agent-visible odometry (reported stream) ----
        self.dr = np.zeros((d.n, 3), dtype=np.int64)
        turn = np.isin(d.prev_action, (LEFT, RIGHT)) & (d.t > 0)
        self.turns_cum = np.zeros(d.n, dtype=np.int64)
        self.moves_cum = np.zeros(d.n, dtype=np.int64)
        for s, e in zip(d.traj_start, d.traj_end):
            self.dr[s:e] = dead_reckon(d.prev_action[s:e], d.moved[s:e])
            self.turns_cum[s:e] = np.cumsum(turn[s:e])
            self.moves_cum[s:e] = np.cumsum(d.moved[s:e] & (d.t[s:e] > 0))
        self.arrival = d.moved & (d.t > 0)
        # ---- privileged geometry (labels only) ----
        z = np.load(Path(root) / split / "mazes.npz")
        pos = d.positions()
        self.cell_index = np.zeros(d.n, dtype=np.int64)
        self.geo: list[np.ndarray] = []
        for tr, (s, e) in enumerate(zip(d.traj_start, d.traj_end)):
            size = int(z["sizes"][tr])
            grid = z["grids"][tr, :size, :size]
            keys = pos[s:e, 0] * 1000 + pos[s:e, 1]
            uniq, inv = np.unique(keys, return_inverse=True)
            self.cell_index[s:e] = inv
            cells = [(int(k // 1000), int(k % 1000)) for k in uniq]
            G = np.empty((len(cells), len(cells)), dtype=np.int32)
            for a, src in enumerate(cells):
                dist = _bfs(grid, src)
                G[a] = [dist[r, c] for r, c in cells]
            self.geo.append(G)

    # ------------------------------------------------------------------ motion features
    def motion_features(self, c: np.ndarray, q: np.ndarray) -> np.ndarray:
        """(n, 11) agent-visible features of the reported motion from frame c to frame q (c < q)."""
        c, q = np.asarray(c), np.asarray(q)
        d = self.dr[q, :2] - self.dr[c, :2]
        hc = self.dr[c, 2]
        dx, dy = d[:, 0].astype(np.float64), d[:, 1].astype(np.float64)
        for k in range(1, 4):  # rotate into c's dead-reckoned heading frame: (dr, dc) -> (-dc, dr) per step
            m = hc >= k
            dx[m], dy[m] = -dy[m], dx[m].copy()
        l1 = np.abs(dx) + np.abs(dy)
        dh = (self.dr[q, 2] - hc) % 4
        nt = (self.turns_cum[q] - self.turns_cum[c]).astype(np.float64)
        nm = (self.moves_cum[q] - self.moves_cum[c]).astype(np.float64)
        dt = (q - c).astype(np.float64)
        f = np.column_stack([dx / 10, dy / 10, l1 / 10, (l1 == 0).astype(np.float64),
                             np.eye(4)[dh], np.log1p(nt), np.log1p(nm), np.log1p(dt)])
        return f.astype(np.float32)

    def odometry_terms(self, c: np.ndarray, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(L1 displacement, number of commanded turns) from c to q, reported stream."""
        d = np.abs(self.dr[q, :2] - self.dr[c, :2]).sum(1)
        return d, self.turns_cum[q] - self.turns_cum[c]

    # ------------------------------------------------------------------ privileged labels
    def _traj(self, i: int) -> int:
        return int(self.d.traj_id[i])

    def departure(self, c: int, q: int) -> int:
        """Max geodesic distance from cell(c) reached strictly between c and q."""
        if q - c < 2:
            return 0
        G = self.geo[self._traj(c)]
        return int(G[self.cell_index[c], self.cell_index[c + 1:q]].max())

    def geodesic(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        tr = self.d.traj_id[a]
        return np.array([self.geo[int(t)][self.cell_index[i], self.cell_index[j]] for t, i, j in zip(tr, a, b)])

    def positives(self, q: int) -> tuple[np.ndarray, np.ndarray]:
        """(genuine, short) positive candidate frames for query q."""
        d = self.d
        s = int(d.traj_start[d.traj_id[q]])
        cand = np.arange(s, q)
        same = cand[(d.place[cand] == d.place[q]) & (d.visit[cand] != d.visit[q])]
        if len(same) == 0:
            return same, same
        G = self.geo[self._traj(q)]
        row = G[self.cell_index[q]]
        far = row[self.cell_index[s:q]]  # distance from the cell at every earlier frame
        # suffix max: max distance reached in (c, q)
        suffix = np.maximum.accumulate(far[::-1])[::-1]
        dep = np.array([suffix[c - s + 1] if c - s + 1 < len(suffix) else 0 for c in same])
        genuine = (q - same >= MIN_DT) & (dep >= MIN_DEPARTURE)
        return same[genuine], same[~genuine]

    def revisit_counts(self) -> dict[str, int]:
        d = self.d
        out = {"arrivals": 0, "any_earlier_same_cell_visit": 0, "dt_ge_20": 0, "genuine": 0}
        for q in np.flatnonzero(self.arrival):
            g, sh = self.positives(int(q))
            allp = np.r_[g, sh]
            out["arrivals"] += 1
            if len(allp):
                out["any_earlier_same_cell_visit"] += 1
                if (q - allp >= MIN_DT).any():
                    out["dt_ge_20"] += 1
            if len(g):
                out["genuine"] += 1
        del d
        return out

    def sample_pairs(self, rng: np.random.Generator, pool: str = "genuine", max_queries: int | None = None,
                     mix: float = 0.5) -> PairSet:
        """One positive per query (+ up to 3 dt-matched negatives: aliased, near, random).

        pool: 'genuine' | 'short' | 'mixed' (genuine with prob ``mix`` when both exist).
        """
        d = self.d
        qs = np.flatnonzero(self.arrival)
        rng.shuffle(qs)
        C, Q, L, K, F = [], [], [], [], []
        used = 0
        for q in qs:
            q = int(q)
            g, sh = self.positives(q)
            if pool == "genuine":
                cands, kind = g, "genuine"
            elif pool == "short":
                cands, kind = sh, "short"
            else:
                if len(g) and (not len(sh) or rng.random() < mix):
                    cands, kind = g, "genuine"
                else:
                    cands, kind = sh, "short"
            if len(cands) == 0:
                continue
            cp = int(cands[rng.integers(len(cands))])
            C.append(cp); Q.append(q); L.append(1); K.append(kind); F.append(False)
            dtp = q - cp
            s = int(d.traj_start[d.traj_id[q]])
            win = max(5, int(0.25 * dtp))
            lo, hi = max(s, cp - win), min(q - 1, cp + win)
            pool_c = np.arange(lo, hi + 1)
            pool_c = pool_c[d.place[pool_c] != d.place[q]]
            if len(pool_c):
                geo = self.geo[self._traj(q)][self.cell_index[q], self.cell_index[pool_c]]
                types = {
                    "aliased": pool_c[d.sig[pool_c] == d.sig[q]],
                    "near": pool_c[(geo >= 1) & (geo <= 2)],
                    "random": pool_c,
                }
                for t in NEG_TYPES:
                    cc = types[t]
                    if len(cc):
                        cn = int(cc[rng.integers(len(cc))])
                        gd = self.geo[self._traj(q)][self.cell_index[q], self.cell_index[cn]]
                        C.append(cn); Q.append(q); L.append(0); K.append(t)
                        F.append(bool(t == "aliased" and gd >= 5))
            used += 1
            if max_queries and used >= max_queries:
                break
        return PairSet(np.array(C, dtype=np.int64), np.array(Q, dtype=np.int64), np.array(L, dtype=np.float32),
                       np.array(K), np.array(F, dtype=bool))
