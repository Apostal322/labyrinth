"""Grid simulator with privileged state kept separate from agent-visible observations.

Actions: 0 = move forward, 1 = turn left, 2 = turn right.

Proprioception (agent-visible): the *commanded* previous action and a ``moved`` flag
(did a forward translation happen). Exact by default. Optional ``turn_slip_prob``
makes a commanded turn silently fail while still being reported as executed, so
integrating odometry (dead reckoning) drifts; the ``moved`` flag stays accurate.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from labyrinth.environments.generator import generate_maze
from labyrinth.environments.maze import HEADING_DELTAS, Maze
from labyrinth.environments.observations import (
    NoiseConfig,
    local_codes,
    render_batch,
)

FORWARD, LEFT, RIGHT = 0, 1, 2
NO_ACTION = 3  # "previous action" token at t = 0
N_ACTIONS = 3


@dataclass
class PrivilegedState:
    """Ground truth. Usable for labels/evaluation only, never as model input."""
    pos: tuple[int, int]
    heading: int
    t: int


@dataclass
class StepResult:
    codes: np.ndarray          # agent-visible egocentric view codes
    prev_action: int           # agent-visible (commanded)
    moved: bool                # agent-visible translation flag
    true_action_effect: int    # privileged: action actually executed (differs on slip)


class MazeSimulator:
    def __init__(self, maze: Maze, view: int = 7, turn_slip_prob: float = 0.0,
                 rng: np.random.Generator | None = None, start_heading: int | None = None):
        self.maze = maze
        self.view = view
        self.turn_slip_prob = float(turn_slip_prob)
        self.rng = rng if rng is not None else np.random.default_rng(maze.seed)
        self.pos = maze.start
        self.heading = int(self.rng.integers(4)) if start_heading is None else int(start_heading)
        self.t = 0

    # -- privileged ---------------------------------------------------------------
    def privileged_state(self) -> PrivilegedState:
        return PrivilegedState(pos=self.pos, heading=self.heading, t=self.t)

    # -- agent-visible --------------------------------------------------------------
    def observe(self) -> np.ndarray:
        return local_codes(self.maze, self.pos[0], self.pos[1], self.heading, self.view)

    def step(self, action: int) -> StepResult:
        if action not in (FORWARD, LEFT, RIGHT):
            raise ValueError(f"invalid action {action}")
        executed = action
        moved = False
        if action == FORWARD:
            dr, dc = HEADING_DELTAS[self.heading]
            nr, nc = self.pos[0] + int(dr), self.pos[1] + int(dc)
            if self.maze.is_free(nr, nc):
                self.pos = (nr, nc)
                moved = True
        else:
            if self.turn_slip_prob > 0 and self.rng.random() < self.turn_slip_prob:
                executed = NO_ACTION  # slip: no rotation, but reported as the commanded turn
            elif action == LEFT:
                self.heading = (self.heading - 1) % 4
            else:
                self.heading = (self.heading + 1) % 4
        self.t += 1
        return StepResult(codes=self.observe(), prev_action=action, moved=moved, true_action_effect=executed)


class LabyrinthEnv(gym.Env):
    """Gymnasium wrapper. Observations contain only agent-visible information.

    ``info`` contains only non-privileged bookkeeping; ground truth is available via
    ``env.unwrapped.privileged_state()`` for evaluation code that is allowed to use it.
    Reward: +1 on reaching the (invisible) goal, ``step_penalty`` otherwise. The env
    exists for API compatibility and future navigation phases; Phase I learning is
    supervised place recognition on trajectories from this simulator.
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 8}

    def __init__(self, size: int = 9, generator: str = "dfs", theme: int = 0, view: int = 7,
                 tile: int = 4, max_steps: int = 500, step_penalty: float = -0.001,
                 noise: dict | None = None, turn_slip_prob: float = 0.0,
                 landmark_density: float = 0.0, render_mode: str | None = None):
        self.size, self.generator, self.theme = size, generator, theme
        self.view, self.tile, self.max_steps = view, tile, max_steps
        self.step_penalty = step_penalty
        self.noise = NoiseConfig.from_dict(noise)
        self.turn_slip_prob = turn_slip_prob
        self.landmark_density = landmark_density
        self.render_mode = render_mode
        px = view * tile
        self.observation_space = spaces.Dict({
            "image": spaces.Box(0, 255, shape=(px, px, 3), dtype=np.uint8),
            "prev_action": spaces.Discrete(4),
            "moved": spaces.MultiBinary(1),
        })
        self.action_space = spaces.Discrete(N_ACTIONS)
        self.sim: MazeSimulator | None = None

    def _obs(self, codes: np.ndarray, prev_action: int, moved: bool) -> dict[str, Any]:
        img = render_batch(codes, np.array([self.theme]), self.noise, self.np_random, self.tile)[0]
        img = (img.transpose(1, 2, 0) * 255).round().astype(np.uint8)
        return {"image": img, "prev_action": int(prev_action), "moved": np.array([int(moved)], dtype=np.int8)}

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        options = options or {}
        maze = options.get("maze")
        if maze is None:
            maze_seed = int(self.np_random.integers(2**31 - 1))
            maze = generate_maze(self.size, self.generator, maze_seed, landmark_density=self.landmark_density)
        self.sim = MazeSimulator(maze, self.view, self.turn_slip_prob, rng=self.np_random)
        return self._obs(self.sim.observe(), NO_ACTION, False), {"t": 0}

    def step(self, action):
        assert self.sim is not None, "call reset() first"
        res = self.sim.step(int(action))
        terminated = self.sim.pos == self.sim.maze.goal
        truncated = (not terminated) and self.sim.t >= self.max_steps
        reward = 1.0 if terminated else self.step_penalty
        return self._obs(res.codes, res.prev_action, res.moved), reward, terminated, truncated, {"t": self.sim.t}

    def privileged_state(self) -> PrivilegedState:
        assert self.sim is not None
        return self.sim.privileged_state()

    def render(self):
        if self.sim is None:
            return None
        from labyrinth.visualization.renderer import maze_rgb
        return maze_rgb(self.sim.maze, agent=self.sim.pos, heading=self.sim.heading)

    def close(self):
        self.sim = None
