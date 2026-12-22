"""Partially observable navigation environment with an unknown exit (Phase IV).

Agent-visible observation (dict):
  view        (V, V) uint8 egocentric cell codes with line-of-sight occlusion and cell dropout
              (0 unknown, 1 floor, 2 wall, 2+k wall with shared landmark type k)
  exit_mask   (V, V) bool, True at the exit cell ONLY when that cell is currently visible
  prev_action commanded action that led to this observation (3 = none, at reset)
  moved       reported translation flag
  image       optional (3, 28, 28) float32 rendering of ``view`` for the frozen visual encoder
              (the exit is NOT drawn, so encoder inputs stay in-distribution)

Never visible: the maze, true position/heading, the exit location (until seen), slip events.
Privileged state is available only through ``privileged()`` for labels, metrics and oracles.

Actions: 0 forward, 1 turn left, 2 turn right. Silent turn slips with probability
``turn_slip`` (the commanded turn is reported but not executed).
Episode: terminated when the agent stands on the exit; truncated at ``max_steps`` actions.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from labyrinth.environments.maze import HEADING_DELTAS, Maze
from labyrinth.environments.observations import NoiseConfig, local_codes, render_batch
from labyrinth.environments.simulator import FORWARD, LEFT, NO_ACTION, RIGHT

VIEW = 7


@dataclass
class Privileged:
    maze: Maze
    pos: tuple[int, int]
    heading: int
    start: tuple[int, int]
    start_heading: int
    exit: tuple[int, int]
    slipped: bool  # whether the last commanded turn silently failed


def optimal_actions(maze: Maze, start: tuple[int, int], heading: int, goal: tuple[int, int]) -> int:
    """PRIVILEGED reference: minimum number of actions (moves + turns) from the start pose to the exit."""
    seen = {(start[0], start[1], heading)}
    q = deque([(start[0], start[1], heading, 0)])
    while q:
        r, c, h, d = q.popleft()
        if (r, c) == goal:
            return d
        dr, dc = HEADING_DELTAS[h]
        nxt = [(r, c, (h - 1) % 4), (r, c, (h + 1) % 4)]
        if maze.is_free(r + int(dr), c + int(dc)):
            nxt.append((r + int(dr), c + int(dc), h))
        for s in nxt:
            if s not in seen:
                seen.add(s)
                q.append((*s, d + 1))
    raise ValueError("exit unreachable")


class NavEnv:
    """Gymnasium-style API (reset/step); headless and deterministic given ``seed``."""

    def __init__(self, maze: Maze, *, turn_slip: float = 0.0, budget_factor: float = 8.0, seed: int = 0,
                 theme: int = 0, dropout: float = 0.05, render_images: bool = False,
                 noise: NoiseConfig | None = None):
        self.maze, self.turn_slip, self.theme = maze, float(turn_slip), int(theme)
        self.dropout, self.render_images = float(dropout), render_images
        self.n_free = int((maze.grid == 0).sum())
        self.max_steps = int(np.ceil(budget_factor * self.n_free))
        self.seed = int(seed)
        base = noise or NoiseConfig()
        # dropout is applied to the codes here, so the renderer must not drop cells again
        self._img_noise = NoiseConfig(dropout=0.0, brightness=base.brightness, pixel_std=base.pixel_std)
        self.reset()

    # ------------------------------------------------------------------ core
    def reset(self) -> dict:
        ss = np.random.SeedSequence([self.seed, 4104])
        self._rng_motion, self._rng_obs = (np.random.default_rng(s) for s in ss.spawn(2))
        self.pos = self.maze.start
        self.heading = int(np.random.default_rng([self.seed, 77]).integers(4))
        self._start_heading = self.heading
        self.t = 0
        self._slipped = False
        return self._obs(NO_ACTION, False)

    def _obs(self, prev_action: int, moved: bool) -> dict:
        codes = local_codes(self.maze, self.pos[0], self.pos[1], self.heading, VIEW).copy()
        if self.dropout > 0:
            drop = self._rng_obs.random(codes.shape) < self.dropout
            drop[VIEW // 2, VIEW // 2] = False
            codes[drop] = 0
        # exit visibility: the exit cell must lie inside the window AND be visible (non-zero code)
        mask = np.zeros((VIEW, VIEW), dtype=bool)
        d = np.array(self.maze.goal) - np.array(self.pos)
        if np.abs(d).max() <= VIEW // 2:
            w = np.zeros((VIEW, VIEW), dtype=bool)
            w[d[0] + VIEW // 2, d[1] + VIEW // 2] = True
            mask = np.ascontiguousarray(np.rot90(w, k=self.heading)) & (codes != 0)
        obs = {"view": codes, "exit_mask": mask, "prev_action": int(prev_action), "moved": bool(moved)}
        if self.render_images:
            obs["image"] = render_batch(codes[None], np.array([self.theme]), self._img_noise, self._rng_obs)[0]
        return obs

    def step(self, action: int):
        if action not in (FORWARD, LEFT, RIGHT):
            raise ValueError(f"invalid action {action}")
        moved, self._slipped = False, False
        if action == FORWARD:
            dr, dc = HEADING_DELTAS[self.heading]
            nxt = (self.pos[0] + int(dr), self.pos[1] + int(dc))
            if self.maze.is_free(*nxt):
                self.pos, moved = nxt, True
        elif self.turn_slip > 0 and self._rng_motion.random() < self.turn_slip:
            self._slipped = True
        else:
            self.heading = (self.heading + (-1 if action == LEFT else 1)) % 4
        self.t += 1
        terminated = self.pos == self.maze.goal
        truncated = (not terminated) and self.t >= self.max_steps
        return self._obs(action, moved), (1.0 if terminated else 0.0), terminated, truncated, {"t": self.t}

    # ------------------------------------------------------------------ privileged
    def privileged(self) -> Privileged:
        return Privileged(self.maze, self.pos, self.heading, self.maze.start, self._start_heading, self.maze.goal,
                          self._slipped)
