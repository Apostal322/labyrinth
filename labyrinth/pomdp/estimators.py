"""Non-learned pose estimators for Labyrinth-POMDP (Phase V). Information budgets: docs/PHASE_V_PROTOCOL.md §3.

    DeadReckoning   commanded actions + movement reports
    LegacyViewCheck Phase IV's count-based two-frame turn check, unchanged
    TwoFrame        MAP estimate of the last motion outcome from two consecutive views (known sensor/motion model)
    BeamSlam        multi-hypothesis tracking; every hypothesis builds its own occupancy map (no true map)
    MapFilter       exact discrete Bayes filter on the TRUE map (reference only), with or without views

Estimators that do not know the map work in the agent's own frame: start at (0, 0), heading 0.
``world_pose`` converts with the true start pose, for scoring only.
"""

from __future__ import annotations

import numpy as np

from labyrinth.environments.maze import HEADING_DELTAS, Maze
from labyrinth.environments.simulator import FORWARD, LEFT
from labyrinth.navigation.agent import turn_slipped
from labyrinth.navigation.belief import DELTAS, rot_cw
from labyrinth.pomdp.model import (CENTRE, RAD, VIEW, MotionConfig, SensorConfig, chebyshev, clean_view, emission,
                                   fov_mask, forward_outcomes, frame_loglik, is_blank, loglik_table, turn_outcomes)

_IDX = np.arange(VIEW * VIEW).reshape(VIEW, VIEW)


def _sign(action: int) -> int:
    return -1 if action == LEFT else 1


def to_world(pose: tuple[int, int, int], start: tuple[int, int], h0: int) -> tuple[int, int, int]:
    d = rot_cw(pose[:2], h0)
    return start[0] + d[0], start[1] + d[1], (pose[2] + h0) % 4


class _Relative:
    """Common bookkeeping of estimators that track one pose in the agent's own frame."""

    name = "estimator"

    def reset(self, obs: dict) -> None:
        self.pose = (0, 0, 0)
        self.prev = obs
        self.last_outcome = 1

    def _apply(self, action: int, k: int) -> None:
        r, c, h = self.pose
        if action == FORWARD:
            self.pose = (r + k * DELTAS[h][0], c + k * DELTAS[h][1], h)
        else:
            self.pose = (r, c, (h + _sign(action) * k) % 4)
        self.last_outcome = int(k)

    def world_pose(self, start, h0):
        return to_world(self.pose, start, h0)


class DeadReckoning(_Relative):
    name = "dead_reckoning"

    def step(self, action: int, obs: dict):
        self._apply(action, int(obs["moved"]) if action == FORWARD else 1)
        self.prev = obs
        return self.pose


class LegacyViewCheck(_Relative):
    """Phase IV's ``vo`` tracker: the count-based turn check; forward moves follow the report."""

    name = "legacy_view_check"

    def step(self, action: int, obs: dict):
        if action == FORWARD:
            self._apply(action, int(obs["moved"]))
        else:
            self._apply(action, 0 if turn_slipped(self.prev["view"], obs["view"], action) else 1)
        self.prev = obs
        return self.pose


class TwoFrame(_Relative):
    """MAP outcome of the last command from (previous view, current view, command, report).

    For every outcome hypothesis the previous view is re-expressed in the current egocentric frame.
    Cells observed in both frames contribute log P(a, b) / (P(a) P(b)), with the true cell class
    integrated out under the known emission model. Hypotheses whose frames share no observed cell
    receive no visual evidence and are decided by the motion prior and the report."""

    name = "two_frame"

    def __init__(self, sensor: SensorConfig, motion: MotionConfig, n_types: int = 3, prior_free_ahead: float = 0.8,
                 prior_floor: float = 0.5, prior_landmark: float = 0.1):
        self.sensor, self.motion, self.prior_free_ahead = sensor, motion, prior_free_ahead
        E = emission(sensor, n_types)                       # E[d, t, o]
        C = E.shape[1]
        prior = np.zeros(C)
        prior[1] = prior_floor
        prior[2] = (1 - prior_floor) * (1 - prior_landmark)
        prior[3:] = (1 - prior_floor) * prior_landmark / max(n_types, 1)
        self.prior_t, self.E = prior, E
        joint = np.einsum("t,dta,etb->deab", prior, E, E)   # J[d1, d2, a, b]
        marg = np.einsum("t,dta->da", prior, E)             # M[d, a]
        with np.errstate(divide="ignore", invalid="ignore"):
            self.ratio = np.log(np.maximum(joint, 1e-12)) - np.log(np.maximum(marg[:, None, :, None], 1e-12)) \
                - np.log(np.maximum(marg[None, :, None, :], 1e-12))
        self.post_floor = prior[1] * E[:, 1, :] / np.maximum(marg, 1e-12)   # P(floor | observed code a, distance d)
        d = chebyshev().reshape(-1)
        self.d = d
        self.src_turn = {(a, k): np.rot90(_IDX, k=_sign(a) * k).reshape(-1) for a in (1, 2) for k in (0, 1, 2)}
        self.src_fwd = {}
        for k in (0, 1, 2):
            s = np.full((VIEW, VIEW), -1)
            s[k:, :] = _IDX[:VIEW - k, :]
            self.src_fwd[k] = s.reshape(-1)

    def _score(self, prev: np.ndarray, new: np.ndarray, src: np.ndarray) -> float:
        b = new.reshape(-1)
        ok = (src >= 0) & (b != 0)
        a = np.where(ok, prev.reshape(-1)[np.maximum(src, 0)], 0)
        ok &= a != 0
        if not ok.any():
            return 0.0
        return float(self.ratio[self.d[np.maximum(src, 0)][ok], self.d[ok], a[ok], b[ok]].sum())

    def _p_free(self, code: int, d: int, default: float) -> float:
        return float(self.post_floor[d, code]) if code != 0 else default

    def outcome_logpost(self, prev: np.ndarray, new: np.ndarray, action: int, reported: bool) -> np.ndarray:
        m = self.motion
        if action == FORWARD:
            f1 = self._p_free(int(prev[RAD - 1, RAD]), 1, self.prior_free_ahead)
            f2 = self._p_free(int(prev[RAD - 2, RAD]), 2, float(self.prior_t[1]))
            pr = np.array([(1 - f1) + f1 * m.fwd_fail, f1 * (1 - m.fwd_fail - f2 * m.fwd_over), f1 * f2 * m.fwd_over])
            rep = np.array([m.report_flip if bool(reported) != (k >= 1) else 1 - m.report_flip for k in (0, 1, 2)])
            src = self.src_fwd
            key = lambda k: k  # noqa: E731
        else:
            pr = np.array([p for _, p in turn_outcomes(m)])
            rep = np.ones(3)
            src = self.src_turn
            key = lambda k: (action, k)  # noqa: E731
        with np.errstate(divide="ignore"):
            lp = np.log(np.maximum(pr * rep, 1e-12))
        if not is_blank(new) and not is_blank(prev):
            lp = lp + np.array([self._score(prev, new, src[key(k)]) for k in (0, 1, 2)])
        return lp

    def step(self, action: int, obs: dict):
        lp = self.outcome_logpost(self.prev["view"], obs["view"], action, obs["moved"])
        self._apply(action, int(np.argmax(lp)))
        self.prev = obs
        return self.pose


# ----------------------------------------------------------------------------- multi-hypothesis SLAM
class BeamSlam:
    """Multi-hypothesis tracking without the true map.

    A hypothesis is a pose in the agent's own frame plus a wall log-odds grid and a landmark grid built
    from the views it has explained so far. Each step every hypothesis branches into the three motion
    outcomes; branches are weighted by the motion prior, the report and the agreement of the new view
    with the hypothesis's own map, then the best ``beam`` distinct poses survive.
    Knows the sensor and motion parameters. Never sees the maze or the sampled outcomes."""

    name = "beam_slam"

    def __init__(self, sensor: SensorConfig, motion: MotionConfig, n_types: int = 3, beam: int = 48, radius: int = 40,
                 logit_clip: float = 8.0, prior_landmark: float = 0.1):
        self.sensor, self.motion, self.K, self.R, self.clip = sensor, motion, int(beam), int(radius), float(logit_clip)
        self.G = 2 * self.R + 1
        self.n_types, self.rho = n_types, prior_landmark
        q = np.flatnonzero(fov_mask(sensor.fov_deg, sensor.range).reshape(-1))
        self.q = q
        d = chebyshev().reshape(-1)[q]
        f = np.clip(np.array([sensor.flip_at(int(x)) for x in d]), 1e-3, 0.49)
        f[d == 0] = 1e-3
        self.f = f
        self.llr = np.log((1 - f) / f)
        # offsets of every sensed cell in the hypothesis frame, per heading
        self.off = np.zeros((4, len(q), 2), dtype=np.int64)
        for h in range(4):
            w = np.rot90(_IDX, k=-h)                        # world-aligned index grid
            for n_, cell in enumerate(q):
                i, j = np.argwhere(w == cell)[0]
                self.off[h, n_] = (i - RAD, j - RAD)
        self.centre = int(np.flatnonzero(q == CENTRE)[0])
        self.delta = np.array(DELTAS, dtype=np.int64)

    # -- helpers
    def _cells(self, poses: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        xy = poses[:, None, :2] + self.off[poses[:, 2]] + self.R
        np.clip(xy, 0, self.G - 1, out=xy)
        return xy[..., 0], xy[..., 1]

    def _integrate(self, o: np.ndarray) -> None:
        x, y = self._cells(self.poses)
        ar = np.arange(len(self.poses))[:, None]
        L = self.L[ar, x, y] + np.where(o == 1, -self.llr, np.where(o >= 2, self.llr, 0.0))[None, :]
        L[:, self.centre] = -self.clip
        self.L[ar, x, y] = np.clip(L, -self.clip, self.clip)
        lm = self.lm[ar, x, y]
        self.lm[ar, x, y] = np.where(o[None, :] >= 3, o[None, :], lm)

    def reset(self, obs: dict) -> None:
        self.poses = np.zeros((1, 3), dtype=np.int64)
        self.logw = np.zeros(1)
        self.L = np.zeros((1, self.G, self.G), dtype=np.float32)
        self.lm = np.zeros((1, self.G, self.G), dtype=np.int8)
        self._integrate(obs["view"].reshape(-1)[self.q])
        self.last_outcome = 1

    def step(self, action: int, obs: dict, prior_logp: np.ndarray | None = None, alpha: float = 1.0):
        """``prior_logp`` (3,): optional log-posterior over the motion outcome from a learned model. It replaces
        the motion prior and the report likelihood, raised to the power ``alpha`` (protocol 7.3, `nbn_beam`).
        Map hypotheses, the view likelihood under each hypothesis's map and the beam are unchanged."""
        m, K = self.motion, len(self.poses)
        o = obs["view"].reshape(-1)[self.q]
        par = np.repeat(np.arange(K), 3)
        ks = np.tile(np.arange(3), K)
        cand = self.poses[par].copy()
        if action == FORWARD:
            step = self.delta[self.poses[:, 2]]
            c1, c2 = self.poses[:, :2] + step + self.R, self.poses[:, :2] + 2 * step + self.R
            np.clip(c1, 0, self.G - 1, out=c1)
            np.clip(c2, 0, self.G - 1, out=c2)
            ar = np.arange(K)
            f1 = np.clip(1 / (1 + np.exp(self.L[ar, c1[:, 0], c1[:, 1]])), 0.02, 0.98)
            f2 = np.clip(1 / (1 + np.exp(self.L[ar, c2[:, 0], c2[:, 1]])), 0.02, 0.98)
            pr = np.stack([(1 - f1) + f1 * m.fwd_fail, f1 * (1 - m.fwd_fail - f2 * m.fwd_over), f1 * f2 * m.fwd_over], axis=1)
            rep = np.array([m.report_flip if bool(obs["moved"]) != (k >= 1) else 1 - m.report_flip for k in (0, 1, 2)])
            lp = np.log(np.maximum(pr * rep[None, :], 1e-12)).reshape(-1)
            cand[:, :2] += ks[:, None] * self.delta[cand[:, 2]]
        else:
            lp = np.tile(np.log(np.maximum([p for _, p in turn_outcomes(m)], 1e-12)), K)
            cand[:, 2] = (cand[:, 2] + _sign(action) * ks) % 4
        if prior_logp is not None:
            lp = np.tile(alpha * np.maximum(np.asarray(prior_logp, dtype=float), np.log(1e-4)), K)
        logw = self.logw[par] + lp
        # agreement of the new view with each parent's map, at the candidate pose
        x, y = self._cells(cand)
        pw = np.clip(1 / (1 + np.exp(-self.L[par[:, None], x, y])), 1e-4, 1 - 1e-4)
        f = self.f[None, :]
        ll = np.where(o[None, :] == 1, np.log(pw * f + (1 - pw) * (1 - f)),
                      np.where(o[None, :] >= 2, np.log(pw * (1 - f) + (1 - pw) * f), 0.0))
        lmv = self.lm[par[:, None], x, y]
        miss = max(self.sensor.landmark_miss, 1e-3)
        is_lm = o[None, :] >= 3
        ll += np.where(is_lm & (lmv == o[None, :]), np.log(1 - miss + 1e-9),
                       np.where(is_lm & (lmv == 0), np.log(self.rho / max(self.n_types, 1)),
                                np.where(is_lm, np.log(1e-3), 0.0)))
        ll += np.where((o[None, :] == 2) & (lmv >= 3), np.log(miss), 0.0)
        logw = logw + ll.sum(axis=1)
        order = np.argsort(-logw, kind="stable")
        keep, seen = [], set()
        for i in order:
            key = (int(cand[i, 0]), int(cand[i, 1]), int(cand[i, 2]))
            if key not in seen:
                seen.add(key)
                keep.append(int(i))
                if len(keep) == self.K:
                    break
        keep = np.array(keep)
        self.poses, self.logw = cand[keep], logw[keep] - logw[keep[0]]
        self.L, self.lm = self.L[par[keep]], self.lm[par[keep]]
        self._integrate(o)
        self.last_outcome = int(ks[keep[0]])
        return tuple(int(v) for v in self.poses[0])

    @property
    def pose(self) -> tuple[int, int, int]:
        return tuple(int(v) for v in self.poses[0])

    def pose_probability(self) -> float:
        """Normalised weight of the best pose among the surviving hypotheses (an uncalibrated confidence)."""
        w = np.exp(self.logw - self.logw.max())
        return float(w[0] / w.sum())

    def world_pose(self, start, h0):
        return to_world(self.pose, start, h0)


# ----------------------------------------------------------------------------- exact filter on the true map
class MapFilter:
    """Exact Bayes filter over (cell, heading) on the TRUE maze, started at the true start pose.

    ``use_views=False`` gives the motion-only reference: transition model and movement reports, no vision.
    These are references for what the data contain. An agent in an unseen maze cannot run them."""

    def __init__(self, maze: Maze, start: tuple[int, int], heading0: int, sensor: SensorConfig, motion: MotionConfig,
                 n_types: int = 3, use_views: bool = True):
        self.name = "map_filter" if use_views else "motion_filter"
        self.motion, self.use_views = motion, use_views
        cells = [tuple(int(v) for v in p) for p in np.argwhere(maze.grid == 0)]
        self.cells = cells
        index = {p: i for i, p in enumerate(cells)}
        n = len(cells)
        self.S = 4 * n
        self.nxt_f = np.zeros((self.S, 3), dtype=np.int64)
        self.p_f = np.zeros((self.S, 3))
        for i, (r, c) in enumerate(cells):
            for h in range(4):
                dr, dc = int(HEADING_DELTAS[h][0]), int(HEADING_DELTAS[h][1])
                free1, free2 = maze.is_free(r + dr, c + dc), maze.is_free(r + 2 * dr, c + 2 * dc)
                s = 4 * i + h
                for k, p in forward_outcomes(motion, free1, free1 and free2):
                    self.p_f[s, k] = p
                    self.nxt_f[s, k] = 4 * index[(r + k * dr, c + k * dc)] + h if p > 0 else s
        base = np.arange(self.S)
        cell, head = base // 4, base % 4
        self.nxt_t = {a: np.stack([4 * cell + (head + _sign(a) * k) % 4 for k in (0, 1, 2)], axis=1) for a in (1, 2)}
        self.p_t = np.array([p for _, p in turn_outcomes(motion)])
        if use_views:
            clean = np.zeros((self.S, VIEW * VIEW), dtype=np.int64)
            for i, (r, c) in enumerate(cells):
                for h in range(4):
                    clean[4 * i + h] = clean_view(maze, r, c, h, sensor).reshape(-1)
            self.clean, self.table = clean, loglik_table(sensor, n_types)
            self.blank_odds = sensor.blackout / max(1 - sensor.blackout, 1e-9)
        self.start_state = 4 * index[tuple(start)] + int(heading0)

    def reset(self, obs: dict) -> None:
        self.b = np.zeros(self.S)
        self.b[self.start_state] = 1.0
        self.last_outcome = 1

    def step(self, action: int, obs: dict):
        nb = np.zeros(self.S)
        if action == FORWARD:
            for k in (0, 1, 2):
                rp = self.motion.report_flip if bool(obs["moved"]) != (k >= 1) else 1 - self.motion.report_flip
                np.add.at(nb, self.nxt_f[:, k], self.b * self.p_f[:, k] * rp)
        else:
            for k in (0, 1, 2):
                np.add.at(nb, self.nxt_t[action][:, k], self.b * self.p_t[k])
        if self.use_views:
            ll = frame_loglik(obs["view"], self.clean, self.table)
            lik = np.exp(ll - ll[nb > 0].max()) if (nb > 0).any() else np.ones(self.S)
            if is_blank(obs["view"]):
                lik = lik + self.blank_odds * np.exp(-ll[nb > 0].max())
            post = nb * lik
            nb = post if post.sum() > 0 else nb
        self.b = nb / nb.sum()
        return self.pose

    @property
    def pose(self) -> tuple[int, int, int]:
        s = int(np.argmax(self.b))
        return (*self.cells[s // 4], s % 4)

    def probability_of(self, pos: tuple[int, int], heading: int) -> float:
        return float(self.b[4 * self.cells.index(tuple(pos)) + int(heading)])

    def world_pose(self, start, h0):
        return self.pose
