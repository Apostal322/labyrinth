"""Structural descriptors of a maze's movement graph.

These are *candidate* difficulty descriptors recorded as metadata; they are not
validated measures of difficulty for a learned model.
"""

from __future__ import annotations

from collections import Counter

import numpy as np

from labyrinth.environments.maze import FREE, HEADING_DELTAS, Maze, bfs_distances
from labyrinth.environments.observations import canonical_signature, world_view


def _degree_map(grid: np.ndarray) -> np.ndarray:
    free = (grid == FREE).astype(np.int32)
    deg = np.zeros_like(free)
    deg[1:, :] += free[:-1, :]
    deg[:-1, :] += free[1:, :]
    deg[:, 1:] += free[:, :-1]
    deg[:, :-1] += free[:, 1:]
    return deg * free


def _corridor_lengths(grid: np.ndarray, deg: np.ndarray) -> list[int]:
    """Edge-lengths of maximal chains through degree-2 cells between non-degree-2 cells."""
    n = grid.shape[0]
    lengths = []
    seen_edges: set[tuple[tuple[int, int], tuple[int, int]]] = set()
    nodes = [tuple(map(int, p)) for p in np.argwhere((grid == FREE) & (deg != 2))]
    for a in nodes:
        for dr, dc in HEADING_DELTAS:
            prev, cur = a, (a[0] + int(dr), a[1] + int(dc))
            if not (0 <= cur[0] < n and 0 <= cur[1] < n) or grid[cur] != FREE:
                continue
            if (prev, cur) in seen_edges:
                continue
            seen_edges.add((prev, cur))
            length = 1
            while deg[cur] == 2:
                nxt = None
                for dr2, dc2 in HEADING_DELTAS:
                    cand = (cur[0] + int(dr2), cur[1] + int(dc2))
                    if cand != prev and grid[cand] == FREE:
                        nxt = cand
                        break
                prev, cur = cur, nxt
                seen_edges.add((prev, cur))
                length += 1
            seen_edges.add((cur, prev))
            lengths.append(length)
    return lengths


def _all_pairs_eccentricity(grid: np.ndarray) -> int:
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import shortest_path

    cells = np.argwhere(grid == FREE)
    index = -np.ones(grid.shape, dtype=np.int64)
    index[cells[:, 0], cells[:, 1]] = np.arange(len(cells))
    rows, cols = [], []
    for dr, dc in ((0, 1), (1, 0)):
        a = cells
        b = cells + np.array([dr, dc])
        ok = (b[:, 0] < grid.shape[0]) & (b[:, 1] < grid.shape[1])
        a, b = a[ok], b[ok]
        ok = grid[b[:, 0], b[:, 1]] == FREE
        rows.append(index[a[ok, 0], a[ok, 1]])
        cols.append(index[b[ok, 0], b[ok, 1]])
    r = np.concatenate(rows)
    c = np.concatenate(cols)
    m = csr_matrix((np.ones(len(r)), (r, c)), shape=(len(cells), len(cells)))
    d = shortest_path(m, directed=False, unweighted=True)
    return int(d[np.isfinite(d)].max())


def analyze_maze(maze: Maze, view: int = 7) -> dict[str, float]:
    g = maze.grid
    deg = _degree_map(g)
    free_mask = g == FREE
    n_free = int(free_mask.sum())
    n_edges = int(deg.sum() // 2)
    dist = bfs_distances(g, maze.start)
    components = 1  # validated mazes are connected
    corridors = _corridor_lengths(g, deg)
    if n_free <= 3000:
        diameter = _all_pairs_eccentricity(g)
    else:  # double-sweep lower bound for very large mazes
        far = tuple(np.unravel_index(np.argmax(dist), dist.shape))
        diameter = int(bfs_distances(g, far).max())
    # Perceptual aliasing: how many free cells share their clean, rotation-invariant view.
    sigs = [canonical_signature(world_view(maze, int(r), int(c), view)) for r, c in np.argwhere(free_mask)]
    counts = Counter(sigs)
    aliased_cells = sum(v for v in counts.values() if v > 1)
    spl = int(dist[maze.goal])
    return {
        "size": maze.size,
        "n_free": n_free,
        "n_edges": n_edges,
        "shortest_path": spl,
        "dead_ends": int(((deg == 1) & free_mask).sum()),
        "junctions": int(((deg >= 3) & free_mask).sum()),
        "mean_degree": float(deg[free_mask].mean()),
        "cycle_rank": int(n_edges - n_free + components),
        "diameter": diameter,
        "corridor_mean": float(np.mean(corridors)) if corridors else 0.0,
        "corridor_max": int(np.max(corridors)) if corridors else 0,
        "n_corridors": len(corridors),
        "start_goal_manhattan": int(abs(maze.start[0] - maze.goal[0]) + abs(maze.start[1] - maze.goal[1])),
        "path_over_size": float(spl / maze.size),
        "path_over_diameter": float(spl / max(diameter, 1)),
        "unique_views": len(counts),
        "aliased_cell_frac": float(aliased_cells / n_free),
    }
