"""Sensor and motion models of Labyrinth-POMDP (Phase V). Specification: docs/PHASE_V_ENVIRONMENT.md.

Everything an estimator may legitimately know about the world's *statistics* lives here:
the field-of-view geometry, the per-cell emission probabilities and the transition
distribution. The sampled hidden outcomes never leave the environment.

View codes (unchanged from Phases I-IV): 0 unknown, 1 floor, 2 plain wall, 2+k wall with
landmark type k. Egocentric layout: 7x7, the agent at the centre, heading towards row 0.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from labyrinth.environments.maze import FREE as _FREE
from labyrinth.environments.maze import Maze
from labyrinth.environments.observations import local_codes

VIEW, RAD = 7, 3
CENTRE = RAD * VIEW + RAD
FLOOR, WALL = 1, 2


@dataclass(frozen=True)
class SensorConfig:
    fov_deg: float = 90.0        # forward field of view; 360 reproduces the legacy omnidirectional sensor
    range: int = 3               # sensing range in cells (Chebyshev), at most 3
    dropout: float = 0.10        # a visible cell is missing (code 0), independently per cell
    flip_near: float = 0.02      # wall/floor confusion at distance 1 ...
    flip_far: float = 0.06       # ... rising linearly to this value at distance 3
    landmark_miss: float = 0.20  # a landmark wall is reported as a plain wall
    blackout: float = 0.02       # the whole frame is missing
    flanks: bool = False         # also sense cells 4-adjacent to a floor cell seen by line of sight (protocol A1)

    def flip_at(self, d: int) -> float:
        if d <= 0:
            return 0.0
        return float(self.flip_near + (self.flip_far - self.flip_near) * (min(d, RAD) - 1) / (RAD - 1))


@dataclass(frozen=True)
class MotionConfig:
    turn_under: float = 0.05     # a commanded quarter turn is not executed
    turn_over: float = 0.03      # a commanded quarter turn becomes a half turn
    fwd_fail: float = 0.05       # a forward command into a free cell does not move the agent
    fwd_over: float = 0.03       # a forward command moves two cells (if the second cell is free)
    report_flip: float = 0.05    # the reported 'moved' flag of a forward command is wrong


# ----------------------------------------------------------------------------- geometry
@lru_cache(maxsize=None)
def chebyshev() -> np.ndarray:
    i, j = np.indices((VIEW, VIEW))
    return np.maximum(np.abs(i - RAD), np.abs(j - RAD))


@lru_cache(maxsize=None)
def fov_mask(fov_deg: float, rng: int) -> np.ndarray:
    """(7, 7) bool: cells inside the sensing cone and range. The agent's own cell is always included."""
    i, j = np.indices((VIEW, VIEW))
    fwd, lat = RAD - i, j - RAD
    m = chebyshev() <= int(rng)
    if fov_deg < 360:
        ang = np.degrees(np.abs(np.arctan2(lat, fwd)))
        m &= (fwd > 0) & (ang <= fov_deg / 2 + 1e-9)
    m = m.copy()
    m[RAD, RAD] = True
    m.setflags(write=False)
    return m


@lru_cache(maxsize=None)
def flip_map(sensor: SensorConfig) -> np.ndarray:
    """(7, 7) wall/floor confusion probability of every view cell."""
    return np.vectorize(sensor.flip_at)(chebyshev()).astype(float)


def clean_view(maze: Maze, r: int, c: int, heading: int, sensor: SensorConfig) -> np.ndarray:
    """Noise-free observation: line-of-sight codes restricted to the field of view."""
    codes = local_codes(maze, r, c, heading, VIEW)
    cone = fov_mask(sensor.fov_deg, sensor.range)
    if not sensor.flanks:
        return np.where(cone, codes, 0).astype(np.uint8)
    # flank rule: walls and openings beside a floor cell that is seen by line of sight are sensed too.
    # Nothing behind them is revealed: the rule does not chain.
    floor = cone & (codes == FLOOR)
    near = np.zeros_like(floor)
    near[1:, :] |= floor[:-1, :]
    near[:-1, :] |= floor[1:, :]
    near[:, 1:] |= floor[:, :-1]
    near[:, :-1] |= floor[:, 1:]
    sensed = cone & ((codes != 0) | near)
    return np.where(sensed, true_window(maze, r, c, heading), 0).astype(np.uint8)


def true_window(maze: Maze, r: int, c: int, heading: int) -> np.ndarray:
    """PRIVILEGED: egocentric codes of the 7x7 window with no occlusion (used only inside the sensor model)."""
    pad = RAD + 1
    grid = np.pad(maze.grid, pad, constant_values=1)
    decor = np.pad(maze.decor, pad, constant_values=0)
    R, C = r + pad, c + pad
    win = grid[R - RAD:R + RAD + 1, C - RAD:C + RAD + 1]
    dwin = decor[R - RAD:R + RAD + 1, C - RAD:C + RAD + 1]
    codes = np.where(win == _FREE, FLOOR, WALL + dwin.astype(np.int64))
    return np.ascontiguousarray(np.rot90(codes, k=int(heading)))


def sample_view(clean: np.ndarray, sensor: SensorConfig, rng: np.random.Generator) -> np.ndarray:
    """Apply the sensor noise to a clean view. Draw order is fixed (reproducibility):
    blank frame, then per cell: dropout, wall/floor flip, landmark miss."""
    out = clean.copy()
    blank = rng.random() < sensor.blackout
    u = rng.random((3, VIEW, VIEW))
    if blank:
        out[:] = 0
        out[RAD, RAD] = FLOOR
        return out
    flip_p = flip_map(sensor)
    vis = clean != 0
    drop = vis & (u[0] < sensor.dropout)
    flip = vis & ~drop & (u[1] < flip_p)
    miss = vis & ~drop & ~flip & (clean > WALL) & (u[2] < sensor.landmark_miss)
    out[flip & (clean == FLOOR)] = WALL
    out[flip & (clean >= WALL)] = FLOOR
    out[miss] = WALL
    out[drop] = 0
    out[RAD, RAD] = clean[RAD, RAD]
    return out


# ----------------------------------------------------------------------------- observation model
def emission(sensor: SensorConfig, n_types: int) -> np.ndarray:
    """E[d, t, o] = P(observed code o | true visible code t, distance d), d = 0..3.

    t = 0 means "not visible from this pose" and always yields o = 0. Matches ``sample_view`` exactly
    (blank frames are handled separately by the caller)."""
    C = 3 + n_types
    E = np.zeros((RAD + 1, C, C))
    E[:, 0, 0] = 1.0
    E[0, 1:, :] = 0.0
    for t in range(1, C):
        E[0, t, t] = 1.0      # the agent's own cell is reported exactly
    for d in range(1, RAD + 1):
        dr, f, m = sensor.dropout, sensor.flip_at(d), sensor.landmark_miss
        keep = 1.0 - dr
        E[d, 1, 0], E[d, 1, 1], E[d, 1, 2] = dr, keep * (1 - f), keep * f
        E[d, 2, 0], E[d, 2, 2], E[d, 2, 1] = dr, keep * (1 - f), keep * f
        for t in range(3, C):
            E[d, t, 0], E[d, t, 1] = dr, keep * f
            E[d, t, t], E[d, t, 2] = keep * (1 - f) * (1 - m), keep * (1 - f) * m
    return E


def loglik_table(sensor: SensorConfig, n_types: int) -> np.ndarray:
    """T[q, t, o]: log P(o | t) for view cell q (flat index). Impossible pairs get -1e3."""
    E = emission(sensor, n_types)
    with np.errstate(divide="ignore"):
        L = np.where(E > 0, np.log(np.maximum(E, 1e-300)), -1e3)
    return L[chebyshev().reshape(-1)]


def frame_loglik(view: np.ndarray, clean_stack: np.ndarray, table: np.ndarray) -> np.ndarray:
    """log P(frame | state) for every hypothesised clean view (S, 49), ignoring the blank-frame mixture."""
    o = view.reshape(-1)
    return table[np.arange(VIEW * VIEW)[None, :], clean_stack, o[None, :]].sum(axis=1)


def is_blank(view: np.ndarray) -> bool:
    return int((view != 0).sum()) <= 1


# ----------------------------------------------------------------------------- transition model
def turn_outcomes(motion: MotionConfig) -> tuple[tuple[int, float], ...]:
    """((quarter turns executed, probability), ...) for a commanded quarter turn."""
    return ((0, motion.turn_under), (1, 1.0 - motion.turn_under - motion.turn_over), (2, motion.turn_over))


def forward_outcomes(motion: MotionConfig, free1: bool, free2: bool) -> tuple[tuple[int, float], ...]:
    """((cells moved, probability), ...) for a forward command, given the two cells ahead."""
    if not free1:
        return ((0, 1.0), (1, 0.0), (2, 0.0))
    p2 = motion.fwd_over if free2 else 0.0   # an overshoot against a wall stops after one cell
    return ((0, motion.fwd_fail), (1, 1.0 - motion.fwd_fail - p2), (2, p2))


def report_prob(motion: MotionConfig, displacement: int, reported: bool) -> float:
    """P(reported 'moved' flag | true displacement) for a forward command."""
    return 1.0 - motion.report_flip if bool(reported) == (displacement >= 1) else motion.report_flip
