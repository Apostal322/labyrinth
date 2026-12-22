"""The agent's metric belief map, kept in its own estimated frame (Phase IV).

The agent starts at believed pose (0, 0, heading 0). Every observation is written into the
belief at the *believed* pose, so pose errors corrupt the map exactly as they would for a
real agent. Nothing here reads privileged state.

Cell states: 0 unknown, 1 free, 2 wall. Latest observation wins (observations carry no
label noise, only missing cells; conflicts therefore come from pose errors).

Frontier: a free, not-yet-visited cell with at least one unknown 4-neighbour.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

UNKNOWN, FREE, WALL = 0, 1, 2
DELTAS = ((-1, 0), (0, 1), (1, 0), (0, -1))  # heading 0 = believed north, clockwise


def rot_cw(d: tuple[int, int], k: int) -> tuple[int, int]:
    """Rotate a (row, col) displacement clockwise by k quarter-turns."""
    r, c = d
    for _ in range(k % 4):
        r, c = c, -r
    return r, c


def world_aligned(view: np.ndarray, heading: int) -> np.ndarray:
    """Egocentric view -> view aligned with the believed frame (inverse of ``egocentric``)."""
    return np.rot90(view, k=-int(heading))


def view_agreement(a: np.ndarray, b: np.ndarray) -> tuple[float, int]:
    """Fraction of mutually known cells on which two aligned code views agree, and their count."""
    both = (a != 0) & (b != 0)
    n = int(both.sum())
    return (float((a[both] == b[both]).mean()) if n else 0.0), n


@dataclass
class Candidate:
    cell: tuple[int, int]        # representative frontier cell (closest of its cluster)
    cost: int                    # path length in cells through believed-free space
    size: int                    # number of frontier cells in the cluster
    discovered: int              # step at which the representative cell was first seen free


class BeliefMap:
    def __init__(self, radius: int = 160, memory: int | None = None):
        """``memory``: None = persistent map; K = forget everything not observed in the last K steps."""
        self.R, self.memory = radius, memory
        n = 2 * radius + 1
        self.state = np.zeros((n, n), dtype=np.int8)
        self.visited = np.zeros((n, n), dtype=np.int32)
        self.seen_t = np.full((n, n), -1, dtype=np.int32)
        self.disc_t = np.full((n, n), -1, dtype=np.int32)
        self.exit: tuple[int, int] | None = None
        self.box = [radius, radius, radius, radius]  # rmin, rmax, cmin, cmax (array indices) of known cells
        self.resets = 0
        # believed coordinates of the buffer centre; (0, 0) until the believed position leaves the buffer
        self.origin = (0, 0)

    # ------------------------------------------------------------------ updates
    def _ix(self, r: int, c: int) -> tuple[int, int]:
        return r - self.origin[0] + self.R, c - self.origin[1] + self.R

    def in_bounds(self, r: int, c: int, margin: int = 5) -> bool:
        return abs(r - self.origin[0]) < self.R - margin and abs(c - self.origin[1]) < self.R - margin

    def integrate(self, view: np.ndarray, exit_mask: np.ndarray, pose: tuple[int, int, int], t: int) -> None:
        r, c, h = pose
        if not self.in_bounds(r, c):
            # believed position drifted out of the buffer: start a fresh map centred on it
            self.reset()
            self.origin = (int(r), int(c))
        W = world_aligned(view, h)
        k = view.shape[0] // 2
        i, j = self._ix(r, c)
        sl = (slice(i - k, i + k + 1), slice(j - k, j + k + 1))
        known = W != 0
        new = np.where(W == 1, FREE, WALL).astype(np.int8)
        st = self.state[sl]
        newly_free = known & (new == FREE) & (st != FREE)
        st[known] = new[known]
        self.seen_t[sl][known] = t
        d = self.disc_t[sl]
        d[newly_free & (d < 0)] = t
        self.visited[i, j] += 1
        b = self.box
        self.box = [min(b[0], i - k), max(b[1], i + k), min(b[2], j - k), max(b[3], j + k)]
        if exit_mask.any():
            er, ec = np.argwhere(world_aligned(exit_mask, h))[0]
            self.exit = (r + int(er) - k, c + int(ec) - k)
        if self.memory is not None:
            stale = (self.seen_t >= 0) & (self.seen_t < t - self.memory)
            if stale.any():
                self.state[stale] = UNKNOWN
                self.visited[stale] = 0
                self.seen_t[stale] = -1
                self.disc_t[stale] = -1
            if self.exit is not None and self.state[self._ix(*self.exit)] == UNKNOWN:
                self.exit = None

    def mark_wall(self, r: int, c: int) -> bool:
        """Reported bump: the cell is a wall. Returns True if this contradicted the belief."""
        i, j = self._ix(r, c)
        contradiction = self.state[i, j] == FREE
        self.state[i, j] = WALL
        return bool(contradiction)

    def reset(self) -> None:
        self.state[:] = UNKNOWN
        self.visited[:] = 0
        self.seen_t[:] = -1
        self.disc_t[:] = -1
        self.exit = None
        self.box = [self.R, self.R, self.R, self.R]
        self.resets += 1

    def get(self, r: int, c: int) -> int:
        i, j = self._ix(r, c)
        n = self.state.shape[0]
        return int(self.state[i, j]) if (0 <= i < n and 0 <= j < n) else UNKNOWN   # outside the buffer: unknown

    def n_known_free(self) -> int:
        return int((self.state == FREE).sum())

    # ------------------------------------------------------------------ planning primitives
    def bfs(self, src: tuple[int, int]) -> tuple[dict, dict]:
        """Distances and parents over believed-free cells reachable from ``src`` (4-connected)."""
        dist = {src: 0}
        parent: dict = {}
        q = deque([src])
        st, R0, R1 = self.state, self.R - self.origin[0], self.R - self.origin[1]
        while q:
            cur = q.popleft()
            d = dist[cur] + 1
            for dr, dc in DELTAS:
                nxt = (cur[0] + dr, cur[1] + dc)
                if nxt not in dist and st[nxt[0] + R0, nxt[1] + R1] == FREE:
                    dist[nxt] = d
                    parent[nxt] = cur
                    q.append(nxt)
        return dist, parent

    @staticmethod
    def path(parent: dict, src: tuple[int, int], dst: tuple[int, int]) -> list[tuple[int, int]]:
        out = [dst]
        while out[-1] != src:
            out.append(parent[out[-1]])
        return out[::-1]

    def frontier_mask(self) -> tuple[np.ndarray, tuple[int, int]]:
        """Frontier mask on the known bounding box (+1 margin) and that window's (row, col) origin."""
        r0, r1, c0, c1 = self.box
        r0, r1 = max(r0 - 1, 1), min(r1 + 1, 2 * self.R - 1)
        c0, c1 = max(c0 - 1, 1), min(c1 + 1, 2 * self.R - 1)
        st = self.state[r0 - 1:r1 + 2, c0 - 1:c1 + 2]
        unk = st == UNKNOWN
        near_unknown = unk[:-2, 1:-1] | unk[2:, 1:-1] | unk[1:-1, :-2] | unk[1:-1, 2:]
        core = st[1:-1, 1:-1]
        m = (core == FREE) & near_unknown & (self.visited[r0:r1 + 1, c0:c1 + 1] == 0)
        return m, (r0 - self.R + self.origin[0], c0 - self.R + self.origin[1])

    def candidates(self, src: tuple[int, int], dist: dict, max_candidates: int = 16) -> list[Candidate]:
        """Reachable frontier clusters (8-connected), each represented by its closest cell."""
        m, (or_, oc) = self.frontier_mask()
        cells = [(int(r) + or_, int(c) + oc) for r, c in np.argwhere(m)]
        cells = [x for x in cells if x in dist]
        todo, out = set(cells), []
        while todo:
            seed = todo.pop()
            comp, q = [seed], deque([seed])
            while q:
                a = q.popleft()
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        b = (a[0] + dr, a[1] + dc)
                        if b in todo:
                            todo.remove(b)
                            comp.append(b)
                            q.append(b)
            rep = min(comp, key=lambda x: (dist[x], x))
            out.append(Candidate(rep, dist[rep], len(comp), int(self.disc_t[self._ix(*rep)])))
        out.sort(key=lambda k: (k.cost, k.cell))
        return out[:max_candidates]
