"""Trajectory collection.

Collection policy ``privileged_dfs_explorer`` (documented as PRIVILEGED):
it plans on the true maze graph using true position/heading. It is a *data
collector* only, never evaluated as an agent. Behaviour:

1. Depth-first exploration with backtracking over the true graph (visits dead ends
   and revisits junctions from the opposite direction while backtracking).
2. With probability ``look_prob`` at each arrival it performs 1-3 in-place turns
   ("look-around") -> same place observed under several headings.
3. After exploration is complete it walks BFS shortest paths to random target cells
   -> long-range revisits approached from different directions.

The recorded observation codes are clean (noise-free); sensor noise is applied at
render time so that two visits of the same cell yield different images.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from labyrinth.environments.maze import HEADING_DELTAS, Maze, shortest_path
from labyrinth.environments.simulator import FORWARD, LEFT, NO_ACTION, RIGHT, MazeSimulator

COLLECTION_POLICY = "privileged_dfs_explorer_v1"


@dataclass
class Trajectory:
    # agent-visible
    codes: np.ndarray        # (T, V, V) uint8
    prev_action: np.ndarray  # (T,) int8, commanded action that led to this frame (3 at t=0)
    moved: np.ndarray        # (T,) bool
    # privileged labels
    pos: np.ndarray          # (T, 2) int16
    heading: np.ndarray      # (T,) int8
    true_effect: np.ndarray  # (T,) int8 (3 = slip/no-op or t=0)


def _direction_to(a: tuple[int, int], b: tuple[int, int]) -> int:
    d = (b[0] - a[0], b[1] - a[1])
    for h, (dr, dc) in enumerate(HEADING_DELTAS):
        if (int(dr), int(dc)) == d:
            return h
    raise ValueError(f"{a} and {b} are not adjacent")


def collect_trajectory(maze: Maze, n_steps: int, rng: np.random.Generator, view: int = 7,
                       look_prob: float = 0.2, turn_slip_prob: float = 0.0) -> Trajectory:
    sim = MazeSimulator(maze, view=view, turn_slip_prob=turn_slip_prob, rng=rng)
    codes = [sim.observe()]
    prev_action, moved, pos, heading, effect = [NO_ACTION], [False], [sim.pos], [sim.heading], [NO_ACTION]

    visited = {sim.pos}
    stack = [sim.pos]
    targets: list[tuple[int, int]] = []   # queue of adjacent cells to move into
    pending_turns = 0
    exploring = True
    free_cells = [tuple(map(int, p)) for p in maze.free_cells()]

    def plan_next() -> None:
        nonlocal exploring, pending_turns
        if rng.random() < look_prob:
            pending_turns = int(rng.integers(1, 4))
        if exploring:
            here = stack[-1]
            unvisited = [n for n in maze.neighbors(*here) if n not in visited]
            if unvisited:
                nxt = unvisited[rng.integers(len(unvisited))]
                targets.append(nxt)
                return
            stack.pop()
            if stack:
                targets.append(stack[-1])
                return
            exploring = False
        goal = free_cells[rng.integers(len(free_cells))]
        path = shortest_path(maze.grid, sim.pos, goal)
        targets.extend(path[1:])

    while len(codes) < n_steps:
        if pending_turns == 0 and not targets:
            plan_next()
        if pending_turns > 0:
            action = LEFT if rng.random() < 0.5 else RIGHT
            pending_turns -= 1
        elif targets:
            want = _direction_to(sim.pos, targets[0])
            diff = (want - sim.heading) % 4
            if diff == 0:
                action = FORWARD
            elif diff == 1:
                action = RIGHT
            elif diff == 3:
                action = LEFT
            else:
                action = LEFT if rng.random() < 0.5 else RIGHT
        else:
            continue
        res = sim.step(action)
        if res.moved:
            arrived = targets.pop(0)
            assert arrived == sim.pos
            if exploring and arrived not in visited:
                visited.add(arrived)
                stack.append(arrived)
        codes.append(res.codes)
        prev_action.append(res.prev_action)
        moved.append(res.moved)
        pos.append(sim.pos)
        heading.append(sim.heading)
        effect.append(res.true_action_effect)

    return Trajectory(
        codes=np.stack(codes).astype(np.uint8),
        prev_action=np.asarray(prev_action, dtype=np.int8),
        moved=np.asarray(moved, dtype=bool),
        pos=np.asarray(pos, dtype=np.int16),
        heading=np.asarray(heading, dtype=np.int8),
        true_effect=np.asarray(effect, dtype=np.int8),
    )
