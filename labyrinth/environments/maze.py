"""Maze data structure and validity checks.

Grid convention
---------------
``grid`` is a square ``uint8`` array of odd side ``size``: ``1`` = wall, ``0`` = free.
"Lattice cells" sit at odd (row, col); the cells between them are either carved
passages or walls. The outer border is always wall. Movement is 4-connected over
free cells, so the movement graph is the 4-neighbourhood graph of free cells.

``decor`` has the same shape and stores an optional landmark type (1..K) for wall
cells (0 = plain wall). Landmark types are *shared* across many walls in a maze, so
they are partial cues, never unique location identifiers.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np

WALL = 1
FREE = 0

# Heading convention: 0 = north (row - 1), 1 = east, 2 = south, 3 = west.
HEADING_DELTAS = np.array([[-1, 0], [0, 1], [1, 0], [0, -1]], dtype=np.int64)


@dataclass
class Maze:
    grid: np.ndarray
    start: tuple[int, int]
    goal: tuple[int, int]
    decor: np.ndarray
    generator: str
    seed: int
    params: dict[str, Any] = field(default_factory=dict)

    @property
    def size(self) -> int:
        return int(self.grid.shape[0])

    def is_free(self, r: int, c: int) -> bool:
        return 0 <= r < self.size and 0 <= c < self.size and self.grid[r, c] == FREE

    def free_cells(self) -> np.ndarray:
        return np.argwhere(self.grid == FREE)

    def neighbors(self, r: int, c: int) -> list[tuple[int, int]]:
        out = []
        for dr, dc in HEADING_DELTAS:
            nr, nc = r + int(dr), c + int(dc)
            if self.is_free(nr, nc):
                out.append((nr, nc))
        return out


class MazeValidationError(ValueError):
    pass


def bfs_distances(grid: np.ndarray, source: tuple[int, int]) -> np.ndarray:
    """Unweighted shortest-path distances over free cells (-1 = unreachable)."""
    n = grid.shape[0]
    dist = np.full(grid.shape, -1, dtype=np.int32)
    if grid[source] != FREE:
        return dist
    dist[source] = 0
    q = deque([source])
    while q:
        r, c = q.popleft()
        d = dist[r, c] + 1
        for dr, dc in HEADING_DELTAS:
            nr, nc = r + int(dr), c + int(dc)
            if 0 <= nr < n and 0 <= nc < n and grid[nr, nc] == FREE and dist[nr, nc] < 0:
                dist[nr, nc] = d
                q.append((nr, nc))
    return dist


def shortest_path(grid: np.ndarray, a: tuple[int, int], b: tuple[int, int]) -> list[tuple[int, int]]:
    """BFS shortest path from a to b inclusive (empty list if unreachable)."""
    dist = bfs_distances(grid, b)
    if dist[a] < 0:
        return []
    path = [a]
    cur = a
    while cur != b:
        r, c = cur
        for dr, dc in HEADING_DELTAS:
            nr, nc = r + int(dr), c + int(dc)
            if 0 <= nr < grid.shape[0] and 0 <= nc < grid.shape[1] and dist[nr, nc] == dist[r, c] - 1:
                cur = (nr, nc)
                break
        path.append(cur)
    return path


def validate_maze(maze: Maze) -> None:
    """Raise MazeValidationError if any structural invariant is violated.

    Checked with graph search, not assumed from the generation algorithm.
    """
    g = maze.grid
    if g.ndim != 2 or g.shape[0] != g.shape[1]:
        raise MazeValidationError(f"grid must be square, got {g.shape}")
    n = g.shape[0]
    if n < 5 or n % 2 == 0:
        raise MazeValidationError(f"size must be odd and >= 5, got {n}")
    if not np.isin(g, (FREE, WALL)).all():
        raise MazeValidationError("grid contains values other than 0/1")
    if not (g[0] == WALL).all() or not (g[-1] == WALL).all() \
            or not (g[:, 0] == WALL).all() or not (g[:, -1] == WALL).all():
        raise MazeValidationError("outer border must be wall")
    if maze.decor.shape != g.shape:
        raise MazeValidationError("decor shape mismatch")
    if (maze.decor[g == FREE] != 0).any():
        raise MazeValidationError("landmark decor placed on a free cell")
    if maze.start == maze.goal:
        raise MazeValidationError("start and goal coincide")
    for name, p in (("start", maze.start), ("goal", maze.goal)):
        if not maze.is_free(*p):
            raise MazeValidationError(f"{name} {p} is not a free cell")
    dist = bfs_distances(g, maze.start)
    if dist[maze.goal] < 0:
        raise MazeValidationError("goal unreachable from start")
    free = g == FREE
    if (dist[free] < 0).any():
        raise MazeValidationError("maze has disconnected free regions")
