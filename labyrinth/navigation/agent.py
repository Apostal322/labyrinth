"""Navigation agent: pose estimator -> belief map -> frontier policy -> local planner (Phase IV).

Information budget of every component:

  pose estimators
    dr        dead reckoning on the reported action stream (reported moved flag, commanded turns)
    vo        dead reckoning + consecutive-view turn check: after a commanded turn the new view
              must equal the old view rotated by a quarter-turn; if it instead equals the old view,
              the turn is treated as slipped. Uses only two successive agent-visible views.
    oracle    PRIVILEGED true pose (upper bound / clean setting for policy learning)
  relocalizer (optional): corrects the pose when a loop closure is accepted (see online_mapping.py)
  belief      metric map in the believed frame (persistent, or limited to the last K steps)
  policy      chooses among reachable frontier candidates; a BFS planner executes the route

Metrics use privileged state for scoring only.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from labyrinth.environments.simulator import FORWARD, LEFT, RIGHT
from labyrinth.navigation.belief import DELTAS, FREE, BeliefMap, rot_cw, view_agreement
from labyrinth.navigation.env import NavEnv, optimal_actions
from labyrinth.navigation.explore import MAX_CANDIDATES, Decision, Policy, candidate_features


def turn_slipped(prev_view: np.ndarray, view: np.ndarray, action: int) -> bool:
    """Agent-side slip check from two consecutive views (no privileged input).

    A successful LEFT turn maps the old egocentric view V to rot90(V, -1), RIGHT to rot90(V, +1).
    A slipped turn leaves it unchanged. Ties (rotation-symmetric surroundings) trust the report.
    """
    k = -1 if action == LEFT else 1
    # whole-view equality, unknown cells included: which cells are visible is itself evidence
    rotated = int((view == np.rot90(prev_view, k=k)).sum())
    same = int((view == prev_view).sum())
    return same > rotated


class NavAgent:
    def __init__(self, policy: Policy | None, *, pose: str = "dr", memory: int | None = None, relocalizer=None,
                 seed: int = 0, recorder: list | None = None, label_policy: Policy | None = None):
        """``policy=None`` is the no-map random-walk baseline. ``recorder`` collects decision records;
        ``label_policy`` (training only) adds the choice another policy would make in the same state."""
        if pose not in ("dr", "vo", "oracle"):
            raise ValueError(pose)
        self.policy, self.pose_mode, self.memory, self.relocalizer = policy, pose, memory, relocalizer
        self.seed, self.recorder, self.label_policy = seed, recorder, label_policy

    # ------------------------------------------------------------------ helpers
    def _wander(self, view: np.ndarray) -> int:
        if view[2, 3] == 1 and self.rng.random() < 0.75:  # cell ahead is floor in the current view
            return FORWARD
        return LEFT if self.rng.random() < 0.5 else RIGHT

    def _follow(self) -> int | None:
        """Next action along the cached path, or None if the path is exhausted or broken."""
        r, c, h = self.pose
        p = self.path
        if not p or (r, c) not in p:
            return None
        i = p.index((r, c))
        if i + 1 >= len(p):
            return None
        nxt = p[i + 1]
        if self.belief.get(*nxt) != FREE:
            return None
        d = DELTAS.index((nxt[0] - r, nxt[1] - c))
        diff = (d - h) % 4
        return FORWARD if diff == 0 else (RIGHT if diff == 1 else LEFT)

    def _target_valid(self) -> bool:
        if self.target is None:
            return False
        if self.belief.exit is not None:
            return self.target == self.belief.exit
        b, (tr, tc) = self.belief, self.target
        if b.get(tr, tc) != FREE or b.visited[b._ix(tr, tc)] > 0:
            return False
        return any(b.get(tr + dr, tc + dc) == 0 for dr, dc in DELTAS)

    def act(self, obs: dict, t: int) -> int:
        if self.policy is None:
            return self._wander(obs["view"])
        if self._target_valid():
            a = self._follow()
            if a is not None:
                return a
        self.target, self.path = None, None
        b, src = self.belief, self.pose[:2]
        dist, parent = b.bfs(src)
        if b.exit is not None and b.exit in dist:        # route planning after exit discovery
            self.target = b.exit
            self.path = b.path(parent, src, b.exit)
            a = self._follow()
            return a if a is not None else self._wander(obs["view"])
        cands = b.candidates(src, dist, MAX_CANDIDATES)
        if not cands:
            self.stuck += 1
            if self.memory is None and b.exit is None and self.stuck >= 8:
                b.reset()   # persistent map exhausted without finding the exit: it must be wrong -> fresh map
                b.integrate(obs["view"], obs["exit_mask"], self.pose, t)
                self.stuck = 0
            return self._wander(obs["view"])
        self.stuck = 0
        dec = Decision(b, self.pose, cands, dist, parent, t)
        idx = int(self.policy.select(dec, self.rng))
        self.n_decisions += 1
        if self.recorder is not None:  # features are computed now: the belief keeps changing afterwards
            rec = {"feats": candidate_features(dec), "cells": [k.cell for k in cands], "choice": idx, "t": t}
            if self.label_policy is not None:
                rec["label"] = int(self.label_policy.select(dec, self.rng))
            self.recorder.append(rec)
        self.target = cands[idx].cell
        self.path = b.path(parent, src, self.target)
        scores = self.policy.scores(dec) if hasattr(self.policy, "scores") else None
        self.last_decision = {"cells": [k.cell for k in cands], "choice": idx, "t": t,
                              "scores": None if scores is None else [float(x) for x in scores]}
        a = self._follow()
        return a if a is not None else self._wander(obs["view"])

    # ------------------------------------------------------------------ episode
    def run(self, env: NavEnv, on_decision=None, trace: list | None = None) -> dict[str, Any]:
        """Roll out one episode. ``on_decision(dec, env)`` may attach labels (training only);
        ``trace`` (optional list) receives per-step snapshots for replays."""
        t0 = time.perf_counter()
        self.rng = np.random.default_rng([self.seed, env.seed, 9])
        self.belief = BeliefMap(memory=self.memory)
        self.pose, self.target, self.path = (0, 0, 0), None, None
        self.n_decisions = self.stuck = 0
        self.last_decision = None
        obs = env.reset()
        pv = env.privileged()
        start, h0, goal = pv.start, pv.start_heading, pv.exit
        if self.relocalizer is not None:
            self.relocalizer.reset(obs, self.pose)
        self.belief.integrate(obs["view"], obs["exit_mask"], self.pose, 0)
        visited_true = {start}
        moves = revisits = contradictions = 0
        sight_t = sight_cov = None
        max_err, head_err_steps, fail, recovered, ok_run = 0, 0, False, False, 0
        n_rec0 = len(self.recorder) if self.recorder is not None else 0
        terminated = truncated = False
        t = 0
        while not (terminated or truncated):
            action = self.act(obs, t)
            if on_decision is not None and self.recorder is not None and len(self.recorder) > n_rec0:
                on_decision(self.recorder[-1], env)
                n_rec0 = len(self.recorder)
            prev_view = obs["view"]
            obs, _, terminated, truncated, _ = env.step(action)
            t += 1
            r, c, h = self.pose
            if action == FORWARD:
                if obs["moved"]:
                    r, c = r + DELTAS[h][0], c + DELTAS[h][1]
                else:
                    contradictions += self.belief.mark_wall(r + DELTAS[h][0], c + DELTAS[h][1])
            elif not (self.pose_mode == "vo" and turn_slipped(prev_view, obs["view"], action)):
                h = (h + (-1 if action == LEFT else 1)) % 4
            self.pose = (r, c, h)
            pv = env.privileged()
            if self.pose_mode == "oracle":  # PRIVILEGED pose
                d = rot_cw((pv.pos[0] - start[0], pv.pos[1] - start[1]), -h0)
                self.pose = (d[0], d[1], (pv.heading - h0) % 4)
            if self.relocalizer is not None:
                self.pose = self.relocalizer.update(obs, self.pose, action, t)
            self.belief.integrate(obs["view"], obs["exit_mask"], self.pose, t)
            # ---------------- scoring (privileged) ----------------
            if action == FORWARD and obs["moved"]:
                moves += 1
                revisits += pv.pos in visited_true
                visited_true.add(pv.pos)
            est = rot_cw(self.pose[:2], h0)
            err = abs(start[0] + est[0] - pv.pos[0]) + abs(start[1] + est[1] - pv.pos[1])
            max_err = max(max_err, err)
            head_err_steps += ((self.pose[2] + h0) % 4) != pv.heading
            if err >= 2:
                fail, ok_run = True, 0
            elif fail and err == 0:
                ok_run += 1
                recovered = recovered or ok_run >= 10
            if sight_t is None and self.belief.exit is not None:
                sight_t, sight_cov = t, len(visited_true) / env.n_free
            if trace is not None:
                b = self.belief
                r0, r1, c0, c1 = b.box
                trace.append({"t": t, "pos": pv.pos, "heading": pv.heading, "pose": self.pose, "target": self.target,
                              "path": list(self.path) if self.path else None, "view": obs["view"],
                              "exit_known": b.exit, "belief": b.state[r0:r1 + 1, c0:c1 + 1].copy(),
                              "origin": (r0 - b.R + b.origin[0], c0 - b.R + b.origin[1]), "decision": self.last_decision,
                              "pos_err": err, "coverage": len(visited_true) / env.n_free})
        opt = optimal_actions(pv.maze, start, h0, goal)
        success = bool(terminated)
        return {
            "success": success, "steps": t, "n_free": env.n_free, "opt_actions": opt,
            "steps_norm": t / env.n_free, "path_eff": (opt / t) if success else 0.0,
            "coverage": len(visited_true) / env.n_free, "revisit_rate": revisits / max(moves, 1),
            "steps_to_sight": sight_t if sight_t is not None else -1,
            "coverage_at_sight": sight_cov if sight_cov is not None else float("nan"),
            "loc_fail": bool(fail), "loc_recovered": bool(fail and recovered), "max_pos_err": int(max_err),
            "heading_err_frac": head_err_steps / max(t, 1), "map_acc": map_accuracy(self.belief, pv.maze, start, h0),
            "contradictions": int(contradictions), "map_resets": self.belief.resets, "n_decisions": self.n_decisions,
            "seconds": time.perf_counter() - t0,
        }


def map_accuracy(belief: BeliefMap, maze, start: tuple[int, int], h0: int) -> float:
    """PRIVILEGED scoring: fraction of believed-known cells whose state matches the true maze."""
    idx = np.argwhere(belief.state != 0)
    if len(idx) == 0:
        return float("nan")
    ok = 0
    n = maze.size
    for i, j in idx:
        d = rot_cw((int(i) - belief.R + belief.origin[0], int(j) - belief.R + belief.origin[1]), h0)
        tr, tc = start[0] + d[0], start[1] + d[1]
        truth = (1 if maze.grid[tr, tc] == 0 else 2) if (0 <= tr < n and 0 <= tc < n) else 2
        ok += truth == belief.state[i, j]
    return ok / len(idx)
