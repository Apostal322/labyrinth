"""Maze sources for Labyrinth-POMDP: the legacy families, a repeated-block family and exit placement.

The legacy generator (``environments/generator.py``) is not modified: its outputs are part of
frozen manifests. New behaviour lives here.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from labyrinth.environments.generator import GENERATORS, _choose_start_goal, _place_decor, generate_maze
from labyrinth.environments.maze import FREE, WALL, Maze, bfs_distances, validate_maze

FAMILIES = (*GENERATORS, "tiled")
EXIT_MODES = ("uniform", "distance_band")


def tiled_maze(size: int, seed: int, block: int = 3, extra_doors: float = 0.15,
               landmark_density: float = 0.0, landmark_types: int = 3) -> Maze:
    """A maze made of one small random block repeated across the grid.

    Every block has the same internal corridors, and doors between blocks sit at the same
    relative position, so most local views occur many times (aliasing by construction).
    Blocks are joined by a random spanning tree plus ``extra_doors`` additional doors.
    Same arguments -> identical maze.
    """
    if size < 7 or size % 2 == 0:
        raise ValueError(f"size must be odd and >= 7, got {size}")
    ss = np.random.SeedSequence([int(seed), size, 9001, block])
    rng, rng_decor, rng_sg = (np.random.default_rng(s) for s in ss.spawn(3))
    n = (size - 1) // 2
    grid = np.full((size, size), WALL, dtype=np.uint8)
    grid[1::2, 1::2] = FREE
    # motif: random spanning tree on a block x block lattice (iterative depth-first)
    right = np.zeros((block, block), dtype=bool)   # edge (i, j) - (i, j + 1)
    down = np.zeros((block, block), dtype=bool)    # edge (i, j) - (i + 1, j)
    seen = {(0, 0)}
    stack = [(0, 0)]
    while stack:
        i, j = stack[-1]
        nb = [(i + di, j + dj) for di, dj in ((0, 1), (1, 0), (0, -1), (-1, 0))
              if 0 <= i + di < block and 0 <= j + dj < block and (i + di, j + dj) not in seen]
        if not nb:
            stack.pop()
            continue
        a, b = nb[int(rng.integers(len(nb)))]
        if a == i:
            right[i, min(j, b)] = True
        else:
            down[min(i, a), j] = True
        seen.add((a, b))
        stack.append((a, b))
    for i in range(n):
        for j in range(n):
            bi, bj = i % block, j % block
            if j + 1 < n and bj < block - 1 and right[bi, bj]:
                grid[2 * i + 1, 2 * j + 2] = FREE
            if i + 1 < n and bi < block - 1 and down[bi, bj]:
                grid[2 * i + 2, 2 * j + 1] = FREE
    # doors between blocks, always at the same offset
    nb_blocks = -(-n // block)
    door_h, door_v = int(rng.integers(block)), int(rng.integers(block))

    def open_door(bi: int, bj: int, horizontal: bool) -> None:
        if horizontal:      # between block (bi, bj) and (bi, bj + 1)
            i, j = min(bi * block + door_h, n - 1), bj * block + block - 1
            if j + 1 < n:
                grid[2 * i + 1, 2 * j + 2] = FREE
        else:               # between block (bi, bj) and (bi + 1, bj)
            i, j = bi * block + block - 1, min(bj * block + door_v, n - 1)
            if i + 1 < n:
                grid[2 * i + 2, 2 * j + 1] = FREE

    edges = [(bi, bj, True) for bi in range(nb_blocks) for bj in range(nb_blocks - 1)]
    edges += [(bi, bj, False) for bi in range(nb_blocks - 1) for bj in range(nb_blocks)]
    order = rng.permutation(len(edges))
    parent = list(range(nb_blocks * nb_blocks))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for k in order:
        bi, bj, hor = edges[int(k)]
        a = bi * nb_blocks + bj
        b = a + 1 if hor else a + nb_blocks
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
            open_door(bi, bj, hor)
        elif rng.random() < extra_doors:
            open_door(bi, bj, hor)
    # truncated border blocks can be cut off: join remaining components through random walls
    while True:
        dist = bfs_distances(grid, (1, 1))
        cut = [(r, c) for r in range(1, size - 1) for c in range(1, size - 1)
               if grid[r, c] == WALL and (r % 2) != (c % 2)
               and ((r % 2 == 1 and (dist[r, c - 1] >= 0) != (dist[r, c + 1] >= 0))
                    or (r % 2 == 0 and (dist[r - 1, c] >= 0) != (dist[r + 1, c] >= 0)))]
        if not cut:
            break
        grid[cut[int(rng.integers(len(cut)))]] = FREE
    decor = _place_decor(grid, landmark_density, landmark_types, rng_decor)
    start, goal = _choose_start_goal(grid, rng_sg)
    maze = Maze(grid=grid, start=start, goal=goal, decor=decor, generator="tiled", seed=int(seed),
                params={"block": block, "extra_doors": extra_doors, "landmark_density": landmark_density,
                        "landmark_types": landmark_types})
    validate_maze(maze)
    return maze


def make_maze(family: str, size: int, seed: int, landmark_density: float = 0.0, landmark_types: int = 3) -> Maze:
    if family == "tiled":
        return tiled_maze(size, seed, landmark_density=landmark_density, landmark_types=landmark_types)
    if family not in GENERATORS:
        raise ValueError(f"unknown family {family!r}; choose from {FAMILIES}")
    return generate_maze(size, family, seed, landmark_density=landmark_density, landmark_types=landmark_types)


def exit_candidates(maze: Maze, mode: str = "uniform", band: tuple[float, float] = (0.0, 1.0)) -> list[tuple[int, int]]:
    """Eligible exit cells: free lattice cells other than the start.

    ``uniform``: all of them. ``distance_band``: those whose path distance from the start, as a
    fraction of the maximum, lies in ``band`` (inclusive)."""
    cells = [(int(r), int(c)) for r, c in np.argwhere(maze.grid == FREE) if r % 2 == 1 and c % 2 == 1]
    cells = [p for p in cells if p != tuple(maze.start)]
    if mode == "uniform":
        return cells
    if mode != "distance_band":
        raise ValueError(f"unknown exit mode {mode!r}; choose from {EXIT_MODES}")
    dist = bfs_distances(maze.grid, tuple(maze.start))
    dmax = max(int(dist.max()), 1)
    return [p for p in cells if band[0] <= dist[p] / dmax <= band[1]]


def place_exit(maze: Maze, seed: int, mode: str = "uniform", band: tuple[float, float] = (0.0, 1.0)) -> Maze:
    """A copy of ``maze`` whose exit is drawn from ``exit_candidates`` with its own random stream.

    The draw depends only on ``seed``, the mode and the sorted candidate list, never on the order
    in which the generator created cells."""
    cands = sorted(exit_candidates(maze, mode, band))
    if not cands:
        raise ValueError("no eligible exit cell for this band")
    rng = np.random.default_rng([int(seed), 7717, EXIT_MODES.index(mode)])
    out = replace(maze, goal=cands[int(rng.integers(len(cands)))],
                  params={**maze.params, "exit_mode": mode, "exit_band": list(band)})
    validate_maze(out)
    return out
