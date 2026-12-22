"""Labyrinth-POMDP environment (Phase V). Specification: docs/PHASE_V_ENVIRONMENT.md.

Agent-visible observation (dict) - the complete observation contract:
  view        (7, 7) uint8 egocentric codes inside the forward field of view, after sensor noise
  exit_mask   (7, 7) bool, True at the exit cell only while that cell is observed in this frame
  prev_action commanded action that led to this observation (3 = none, at reset)
  moved       reported movement flag of a forward command (noisy); False after turns
  image       optional (3, 28, 28) float32 rendering of ``view``

Never visible: the maze, true position or heading, the executed motion, slip indicators, the exit
location before it is observed. ``privileged()`` exposes them to labelling and scoring code only.

Actions: 0 forward, 1 turn left, 2 turn right. The legacy environments (MazeSimulator, NavEnv) are
unchanged; this is a separate class.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from labyrinth.environments.maze import HEADING_DELTAS, Maze
from labyrinth.environments.simulator import FORWARD, LEFT, NO_ACTION, RIGHT
from labyrinth.pomdp.model import (FLOOR, RAD, VIEW, MotionConfig, SensorConfig, clean_view, forward_outcomes,
                                   sample_view, turn_outcomes)

OBS_KEYS = ("view", "exit_mask", "prev_action", "moved")


@dataclass
class Privileged:
    maze: Maze
    pos: tuple[int, int]
    heading: int
    start: tuple[int, int]
    start_heading: int
    exit: tuple[int, int]
    outcome: int          # executed quarter turns (0/1/2) or cells moved (0/1/2) of the last command
    nominal: int          # what the command would have done without motion noise
    slipped: bool         # outcome != nominal
    blank: bool           # the last frame was a blank frame


class PomdpEnv:
    """Headless simulator; deterministic given the maze, the configuration and ``seed``."""

    def __init__(self, maze: Maze, sensor: SensorConfig | None = None, motion: MotionConfig | None = None, *,
                 seed: int = 0, budget_factor: float = 8.0, theme: int = 0, render_images: bool = False,
                 terminate_on_exit: bool = True, max_steps: int | None = None):
        self.maze = maze
        self.sensor, self.motion = sensor or SensorConfig(), motion or MotionConfig()
        self.seed, self.theme, self.render_images = int(seed), int(theme), render_images
        self.terminate_on_exit = terminate_on_exit
        self.n_free = int((maze.grid == 0).sum())
        self.max_steps = int(max_steps) if max_steps is not None else int(np.ceil(budget_factor * self.n_free))
        self.reset()

    # ------------------------------------------------------------------ core
    def reset(self) -> dict:
        ss = np.random.SeedSequence([self.seed, 5105])
        self._rng_motion, self._rng_obs, self._rng_report, rng_h = (np.random.default_rng(s) for s in ss.spawn(4))
        self.pos = tuple(int(v) for v in self.maze.start)
        self.heading = int(rng_h.integers(4))
        self._start_heading = self.heading
        self.t = 0
        self._outcome, self._nominal, self._blank = 0, 0, False
        return self._obs(NO_ACTION, False)

    def _free(self, k: int) -> bool:
        dr, dc = HEADING_DELTAS[self.heading]
        return self.maze.is_free(self.pos[0] + k * int(dr), self.pos[1] + k * int(dc))

    def _obs(self, prev_action: int, reported: bool) -> dict:
        clean = clean_view(self.maze, self.pos[0], self.pos[1], self.heading, self.sensor)
        view = sample_view(clean, self.sensor, self._rng_obs)
        self._blank = bool((view != 0).sum() <= 1 and (clean != 0).sum() > 1)
        mask = np.zeros((VIEW, VIEW), dtype=bool)
        d = np.array(self.maze.goal) - np.array(self.pos)
        if np.abs(d).max() <= RAD:
            w = np.zeros((VIEW, VIEW), dtype=bool)
            w[d[0] + RAD, d[1] + RAD] = True
            # the exit is seen only where the sensor actually returned a reading for that cell
            mask = np.ascontiguousarray(np.rot90(w, k=self.heading)) & (clean != 0) & (view != 0)
        obs = {"view": view, "exit_mask": mask, "prev_action": int(prev_action), "moved": bool(reported)}
        if self.render_images:
            from labyrinth.environments.observations import NoiseConfig, render_batch

            noise = NoiseConfig(dropout=0.0)
            obs["image"] = render_batch(view[None], np.array([self.theme]), noise, self._rng_obs)[0]
        return obs

    def step(self, action: int):
        if action not in (FORWARD, LEFT, RIGHT):
            raise ValueError(f"invalid action {action}")
        reported = False
        u = self._rng_motion.random()
        if action == FORWARD:
            free1, free2 = self._free(1), self._free(2)
            self._nominal = 1 if free1 else 0
            outcomes = forward_outcomes(self.motion, free1, free2)
        else:
            self._nominal = 1
            outcomes = turn_outcomes(self.motion)
        acc, k = 0.0, outcomes[-1][0]
        for value, p in outcomes:
            acc += p
            if u < acc:
                k = value
                break
        self._outcome = int(k)
        if action == FORWARD:
            dr, dc = HEADING_DELTAS[self.heading]
            self.pos = (self.pos[0] + k * int(dr), self.pos[1] + k * int(dc))
            flip = self._rng_report.random() < self.motion.report_flip
            reported = (k >= 1) != flip
        else:
            self.heading = (self.heading + (-1 if action == LEFT else 1) * k) % 4
        self.t += 1
        terminated = self.terminate_on_exit and self.pos == tuple(self.maze.goal)
        truncated = (not terminated) and self.t >= self.max_steps
        return self._obs(action, reported), (1.0 if terminated else 0.0), bool(terminated), bool(truncated), {"t": self.t}

    # ------------------------------------------------------------------ privileged
    def privileged(self) -> Privileged:
        return Privileged(self.maze, self.pos, self.heading, tuple(self.maze.start), self._start_heading,
                          tuple(self.maze.goal), self._outcome, self._nominal, self._outcome != self._nominal, self._blank)


def make_gym_env(**kwargs):
    """Gymnasium wrapper around ``PomdpEnv`` (imported lazily so headless runs do not need gymnasium)."""
    import gymnasium as gym
    from gymnasium import spaces

    from labyrinth.pomdp.generators import make_maze, place_exit

    class LabyrinthPOMDPEnv(gym.Env):
        """Observation = the documented contract; ``info`` carries only the step counter.

        ``reset(options={"maze": Maze})`` uses a given maze; otherwise one is generated from
        ``family``/``size`` with a uniformly placed exit."""

        metadata = {"render_modes": []}

        def __init__(self, family: str = "dfs", size: int = 15, sensor: SensorConfig | None = None,
                     motion: MotionConfig | None = None, landmark_density: float = 0.05, landmark_types: int = 3,
                     budget_factor: float = 8.0, exit_mode: str = "uniform"):
            self.family, self.size, self.exit_mode = family, size, exit_mode
            self.sensor, self.motion = sensor or SensorConfig(), motion or MotionConfig()
            self.landmark_density, self.landmark_types, self.budget_factor = landmark_density, landmark_types, budget_factor
            self.observation_space = spaces.Dict({
                "view": spaces.Box(0, 2 + landmark_types, shape=(VIEW, VIEW), dtype=np.uint8),
                "exit_mask": spaces.MultiBinary((VIEW, VIEW)),
                "prev_action": spaces.Discrete(4),
                "moved": spaces.Discrete(2),
            })
            self.action_space = spaces.Discrete(3)
            self.sim: PomdpEnv | None = None

        @staticmethod
        def _pack(obs: dict) -> dict:
            return {"view": obs["view"], "exit_mask": obs["exit_mask"].astype(np.int8),
                    "prev_action": int(obs["prev_action"]), "moved": int(obs["moved"])}

        def reset(self, *, seed: int | None = None, options: dict | None = None):
            super().reset(seed=seed)
            maze = (options or {}).get("maze")
            env_seed = int(self.np_random.integers(2**31 - 1))
            if maze is None:
                maze_seed = int(self.np_random.integers(2**31 - 1))
                maze = make_maze(self.family, self.size, maze_seed, self.landmark_density, self.landmark_types)
                maze = place_exit(maze, maze_seed, self.exit_mode)
            self.sim = PomdpEnv(maze, self.sensor, self.motion, seed=env_seed, budget_factor=self.budget_factor)
            return self._pack(self.sim.reset()), {"t": 0}

        def step(self, action):
            obs, reward, terminated, truncated, info = self.sim.step(int(action))
            return self._pack(obs), reward, terminated, truncated, info

    return LabyrinthPOMDPEnv(**kwargs)


__all__ = ["OBS_KEYS", "PomdpEnv", "Privileged", "make_gym_env", "FLOOR"]
