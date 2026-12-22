"""Procedural maze generators (deterministic given a seed).

Families
--------
- ``dfs``    : randomized depth-first backtracker -> perfect maze, long corridors.
- ``prim``   : randomized Prim -> perfect maze, many short dead ends.
- ``loopy``  : DFS maze with a fraction of interior walls removed -> cycles.
- ``rooms``  : DFS maze with identical rectangular rooms carved in (with a regular
               pillar pattern) -> repeated geometry, i.e. deliberate perceptual aliasing.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from labyrinth.environments.maze import FREE, WALL, Maze, bfs_distances, validate_maze

GENERATORS = ("dfs", "prim", "loopy", "rooms")
_LATTICE_DIRS = ((-2, 0), (0, 2), (2, 0), (0, -2))


def _lattice(size: int) -> list[tuple[int, int]]:
    return [(r, c) for r in range(1, size - 1, 2) for c in range(1, size - 1, 2)]


def _dfs_grid(size: int, rng: np.random.Generator) -> np.ndarray:
    grid = np.ones((size, size), dtype=np.uint8)
    cells = _lattice(size)
    start = cells[rng.integers(len(cells))]
    grid[start] = FREE
    stack = [start]
    while stack:
        r, c = stack[-1]
        options = [(r + dr, c + dc, dr, dc) for dr, dc in _LATTICE_DIRS
                   if 0 < r + dr < size - 1 and 0 < c + dc < size - 1 and grid[r + dr, c + dc] == WALL]
        if not options:
            stack.pop()
            continue
        nr, nc, dr, dc = options[rng.integers(len(options))]
        grid[r + dr // 2, c + dc // 2] = FREE
        grid[nr, nc] = FREE
        stack.append((nr, nc))
    return grid


def _prim_grid(size: int, rng: np.random.Generator) -> np.ndarray:
    grid = np.ones((size, size), dtype=np.uint8)
    cells = _lattice(size)
    start = cells[rng.integers(len(cells))]
    grid[start] = FREE
    # frontier entries: (wall_r, wall_c, cell_r, cell_c)
    frontier: list[tuple[int, int, int, int]] = []

    def add_frontier(r: int, c: int) -> None:
        for dr, dc in _LATTICE_DIRS:
            nr, nc = r + dr, c + dc
            if 0 < nr < size - 1 and 0 < nc < size - 1 and grid[nr, nc] == WALL:
                frontier.append((r + dr // 2, c + dc // 2, nr, nc))

    add_frontier(*start)
    while frontier:
        i = int(rng.integers(len(frontier)))
        frontier[i], frontier[-1] = frontier[-1], frontier[i]
        wr, wc, nr, nc = frontier.pop()
        if grid[nr, nc] == FREE:
            continue
        grid[wr, wc] = FREE
        grid[nr, nc] = FREE
        add_frontier(nr, nc)
    return grid


def _removable_walls(grid: np.ndarray) -> list[tuple[int, int]]:
    """Interior walls separating two free lattice cells (horizontally or vertically)."""
    n = grid.shape[0]
    out = []
    for r in range(1, n - 1):
        for c in range(1, n - 1):
            if grid[r, c] != WALL or (r % 2) == (c % 2):
                continue
            if r % 2 == 1:  # between (r, c-1) and (r, c+1)
                if grid[r, c - 1] == FREE and grid[r, c + 1] == FREE:
                    out.append((r, c))
            else:  # between (r-1, c) and (r+1, c)
                if grid[r - 1, c] == FREE and grid[r + 1, c] == FREE:
                    out.append((r, c))
    return out


def _add_loops(grid: np.ndarray, fraction: float, rng: np.random.Generator) -> int:
    walls = _removable_walls(grid)
    k = int(round(fraction * len(walls)))
    if k == 0:
        return 0
    idx = rng.choice(len(walls), size=k, replace=False)
    for i in idx:
        grid[walls[i]] = FREE
    return k


def _carve_rooms(grid: np.ndarray, n_rooms: int, room_cells: int, rng: np.random.Generator) -> int:
    """Carve identical square rooms (room_cells x room_cells lattice cells) with pillars.

    Pillars sit at the even interior points of the room, giving every room the same
    internal geometry -> repeated local views (aliasing by construction).
    """
    n = grid.shape[0]
    span = 2 * room_cells - 1  # grid cells covered by the room interior
    max_origin = n - 1 - span
    if max_origin < 1:
        return 0
    carved = 0
    taken = np.zeros_like(grid, dtype=bool)
    for _ in range(n_rooms * 10):
        if carved >= n_rooms:
            break
        r0 = 1 + 2 * int(rng.integers((max_origin - 1) // 2 + 1))
        c0 = 1 + 2 * int(rng.integers((max_origin - 1) // 2 + 1))
        if taken[max(r0 - 1, 0):r0 + span + 1, max(c0 - 1, 0):c0 + span + 1].any():
            continue
        grid[r0:r0 + span, c0:c0 + span] = FREE
        for r in range(r0 + 1, r0 + span, 2):
            for c in range(c0 + 1, c0 + span, 2):
                grid[r, c] = WALL  # pillar (does not disconnect: room cells stay 4-connected)
        taken[r0:r0 + span, c0:c0 + span] = True
        carved += 1
    return carved


def _place_decor(grid: np.ndarray, density: float, n_types: int, rng: np.random.Generator) -> np.ndarray:
    """Assign shared landmark types to a random subset of walls that border free space."""
    decor = np.zeros_like(grid, dtype=np.uint8)
    if density <= 0 or n_types <= 0:
        return decor
    n = grid.shape[0]
    wall = grid == WALL
    free = grid == FREE
    border = np.zeros_like(wall)
    border[1:, :] |= free[:-1, :]
    border[:-1, :] |= free[1:, :]
    border[:, 1:] |= free[:, :-1]
    border[:, :-1] |= free[:, 1:]
    candidates = np.argwhere(wall & border)
    if len(candidates) == 0:
        return decor
    k = int(round(density * len(candidates)))
    if k == 0:
        return decor
    idx = rng.choice(len(candidates), size=k, replace=False)
    types = rng.integers(1, n_types + 1, size=k)
    for (r, c), t in zip(candidates[idx], types):
        decor[r, c] = t
    del n
    return decor


def _choose_start_goal(grid: np.ndarray, rng: np.random.Generator, min_frac: float = 0.5) -> tuple[tuple[int, int], tuple[int, int]]:
    cells = [tuple(int(v) for v in p) for p in np.argwhere(grid == FREE) if p[0] % 2 == 1 and p[1] % 2 == 1]
    start = cells[rng.integers(len(cells))]
    dist = bfs_distances(grid, start)
    dmax = int(dist.max())
    far = [p for p in cells if dist[p] >= max(1, int(min_frac * dmax))]
    goal = far[rng.integers(len(far))]
    return start, goal


def generate_maze(
    size: int,
    generator: str,
    seed: int,
    loop_fraction: float = 0.15,
    n_rooms: int = 3,
    room_cells: int = 3,
    landmark_density: float = 0.0,
    landmark_types: int = 3,
) -> Maze:
    """Generate and validate one maze. Same arguments -> identical maze."""
    if size < 5 or size % 2 == 0:
        raise ValueError(f"size must be odd and >= 5, got {size}")
    if generator not in GENERATORS:
        raise ValueError(f"unknown generator {generator!r}; choose from {GENERATORS}")
    # Separate streams for structure and decoration so decor settings never change topology.
    ss = np.random.SeedSequence([int(seed), size, GENERATORS.index(generator)])
    rng_struct, rng_decor, rng_sg = (np.random.default_rng(s) for s in ss.spawn(3))
    params: dict[str, Any] = {"landmark_density": landmark_density, "landmark_types": landmark_types}
    if generator == "prim":
        grid = _prim_grid(size, rng_struct)
    else:
        grid = _dfs_grid(size, rng_struct)
    if generator == "loopy":
        params["loop_fraction"] = loop_fraction
        params["walls_removed"] = _add_loops(grid, loop_fraction, rng_struct)
    elif generator == "rooms":
        params["n_rooms"] = n_rooms
        params["room_cells"] = room_cells
        params["rooms_carved"] = _carve_rooms(grid, n_rooms, room_cells, rng_struct)
    decor = _place_decor(grid, landmark_density, landmark_types, rng_decor)
    start, goal = _choose_start_goal(grid, rng_sg)
    maze = Maze(grid=grid, start=start, goal=goal, decor=decor, generator=generator, seed=int(seed), params=params)
    validate_maze(maze)
    return maze


def maze_to_ascii(maze: Maze) -> str:
    chars = {WALL: "#", FREE: " "}
    rows = []
    for r in range(maze.size):
        row = []
        for c in range(maze.size):
            if (r, c) == maze.start:
                row.append("S")
            elif (r, c) == maze.goal:
                row.append("G")
            elif maze.decor[r, c]:
                row.append(str(int(maze.decor[r, c])))
            else:
                row.append(chars[int(maze.grid[r, c])])
        rows.append("".join(row))
    return "\n".join(rows)
