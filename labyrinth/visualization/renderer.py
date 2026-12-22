"""Static rendering helpers (no effect on simulation or training)."""

from __future__ import annotations

import numpy as np

from labyrinth.environments.maze import Maze

FLOOR = np.array([0.93, 0.93, 0.90])
WALL = np.array([0.20, 0.22, 0.26])
LANDMARKS = np.array([[0.85, 0.2, 0.2], [0.2, 0.55, 0.85], [0.95, 0.8, 0.15]])


def maze_rgb(maze: Maze, agent: tuple[int, int] | None = None, heading: int | None = None,
             visited: np.ndarray | None = None) -> np.ndarray:
    """(H, W, 3) uint8 developer view of the full maze (privileged)."""
    g = maze.grid
    img = np.where(g[..., None] == 1, WALL, FLOOR).astype(np.float32)
    for k in range(1, 4):
        img[maze.decor == k] = LANDMARKS[k - 1]
    if visited is not None:
        img[visited & (g == 0)] = [0.75, 0.85, 0.95]
    img[maze.start] = [0.3, 0.75, 0.3]
    img[maze.goal] = [0.9, 0.5, 0.1]
    if agent is not None:
        img[agent] = [0.8, 0.1, 0.6]
    scale = max(1, 256 // maze.size)
    big = np.kron(img, np.ones((scale, scale, 1)))
    if agent is not None and heading is not None:
        r, c = agent
        dr, dc = ((-1, 0), (0, 1), (1, 0), (0, -1))[heading]
        cy, cx = r * scale + scale // 2, c * scale + scale // 2
        for s in range(scale // 2):
            big[cy + dr * s, cx + dc * s] = [1, 1, 1]
    return (big * 255).astype(np.uint8)
