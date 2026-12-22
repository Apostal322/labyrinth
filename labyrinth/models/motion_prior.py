"""Analytic motion-reliability model for silent turn slips (Phase III, B6) and an online
reliability estimator. Everything here uses only the reported stream and frozen visual scores.

Slip geometry
-------------
A slipped LEFT command leaves the true heading one quarter-turn clockwise of the believed
heading for every later move; a slipped RIGHT, anticlockwise. In (row, col) coordinates a
clockwise quarter-turn maps a displacement (dr, dc) -> (dc, -dr).

For candidate frame c, query q, believed (dead-reckoned) positions P and commanded turns j:
  0 slips in (c, q]:   same place  <=>  P_q - P_c = 0
  1 slip at turn j:    same place  <=>  P_c = P_j + R_j (P_q - P_j)
  >= 2 slips:          treated as uninformative

  LR_odo = [ (1-p)^n 1(D=0) + p (1-p)^(n-1) m1 ] / eps  +  (1 - (1-p)^n - n p (1-p)^(n-1))

where m1 is the number of single-slip explanations. Computed in log space.
"""

from __future__ import annotations

import numpy as np

from labyrinth.environments.simulator import LEFT, RIGHT

_KEY_OFF, _KEY_MUL = 1 << 14, 1 << 15
P_GRID = np.array([0.0, 0.0025, 0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3])


def _key(xy: np.ndarray) -> np.ndarray:
    return (xy[..., 0].astype(np.int64) + _KEY_OFF) * _KEY_MUL + (xy[..., 1].astype(np.int64) + _KEY_OFF)


def rotate(d: np.ndarray, sign: np.ndarray) -> np.ndarray:
    """sign +1: clockwise quarter-turn (LEFT slipped); -1: anticlockwise (RIGHT slipped)."""
    out = np.empty_like(d)
    cw = sign > 0
    out[cw, 0], out[cw, 1] = d[cw, 1], -d[cw, 0]
    out[~cw, 0], out[~cw, 1] = -d[~cw, 1], d[~cw, 0]
    return out


def one_slip_counts(P: np.ndarray, actions: np.ndarray, t0: np.ndarray, q: int) -> np.ndarray:
    """m1(c, q) for every c in [0, q): number of commanded turns j in (c, q] whose single slip
    would place c at the same true cell as q. ``P``: (T, 2) believed positions of ONE trajectory;
    ``actions``: commanded actions; ``t0``: bool, True where the frame is not a trajectory start."""
    j = np.flatnonzero((np.isin(actions[: q + 1], (LEFT, RIGHT))) & t0[: q + 1])
    if len(j) == 0 or q == 0:
        return np.zeros(q, dtype=np.int64)
    sign = np.where(actions[j] == LEFT, 1, -1)
    X = P[j] + rotate(P[q][None, :] - P[j], sign)
    comp = np.sort(_key(X) * 8192 + j)  # (key, turn index) lexicographic; T < 8192 frames per trajectory
    kc = _key(P[:q])
    c = np.arange(q)
    hi = np.searchsorted(comp, kc * 8192 + 8191, side="right")
    lo = np.searchsorted(comp, kc * 8192 + c, side="right")  # turns with index > c
    return (hi - lo).astype(np.int64)


def log_lr_odo(delta_zero: np.ndarray, m1: np.ndarray, n: np.ndarray, p: np.ndarray | float,
               eps: float = 0.01, eps0: float | None = None) -> np.ndarray:
    """log of the odometry likelihood ratio (same vs different place); stable for large n.

    ``eps``: P(displacement explained | different place). With ``eps0`` set (Phase III amendment
    B2), that probability depends on reliability: eps_eff = eps0 + (1 - (1-p)^n) * eps. Without
    slips a *different* place essentially cannot show zero displacement, so with p -> 0 the
    evidence approaches exact dead reckoning. ``eps0=None`` keeps the constant-eps model.
    """
    n = np.maximum(np.asarray(n, dtype=np.float64), 0)
    p = np.broadcast_to(np.asarray(p, dtype=np.float64), n.shape)
    with np.errstate(divide="ignore", invalid="ignore"):
        log1mp = np.log1p(-p)
        logP0 = n * log1mp
        logp = np.log(p)
        logP1 = np.where(n >= 1, logp + (n - 1) * log1mp, -np.inf)       # one specific turn slips
        a = np.where(np.asarray(delta_zero, bool), logP0, -np.inf)
        b = np.where(m1 > 0, logP1 + np.log(np.maximum(m1, 1)), -np.inf)
        if eps0 is None:
            log_eps = np.log(eps)
        else:
            log_eps = np.log(eps0 + (-np.expm1(logP0)) * eps)
        num = np.logaddexp(a, b) - log_eps
        # remaining mass: P(>= 2 slips) = 1 - P0 - n*P1, uninformative (ratio 1)
        rest_lin = -np.expm1(logP0) - np.where(n >= 1, n * np.exp(logP1), 0.0)
        rest = np.where(rest_lin > 1e-300, np.log(np.maximum(rest_lin, 1e-300)), -np.inf)
        return np.logaddexp(num, rest)


class ReliabilityEstimator:
    """Causal grid-Bayesian estimate of the slip rate p from agent-visible evidence only.

    Evidence events: an arrival q whose most recent earlier frame c with zero dead-reckoned
    displacement is separated from q by n >= 1 commanded turns. The visual likelihood ratio
    r = LR_vis(e_c, e_q) (Platt model fit on TRAIN) gives
        P(r | p)  proportional to  (1-p)^n * r + (1 - (1-p)^n)
    Exponential forgetting (half-life ``half_life`` events) lets the estimate track changes.
    """

    def __init__(self, platt_a: float, platt_b: float, train_pos_frac: float, half_life: float = 150.0,
                 grid: np.ndarray = P_GRID, prior_scale: float | None = None):
        """``prior_scale``: None = uniform prior over the grid; else prior proportional to
        exp(-p / prior_scale), which favours small slip rates when evidence is scarce."""
        self.a, self.b = platt_a, platt_b
        self.prior_logodds = np.log(train_pos_frac / (1 - train_pos_frac))
        self.decay = 0.5 ** (1.0 / half_life)
        self.grid = grid
        self.log_prior = np.zeros(len(grid)) if prior_scale is None else -grid / prior_scale

    def log_lr_vis(self, cos: np.ndarray) -> np.ndarray:
        return self.a * cos + self.b - self.prior_logodds

    def estimate(self, P: np.ndarray, turns_cum: np.ndarray, arrival: np.ndarray, E: np.ndarray
                 ) -> tuple[np.ndarray, np.ndarray]:
        """Per-frame (p_hat, posterior std) for ONE trajectory; value at t uses events up to t."""
        T = len(P)
        logpost = np.zeros(len(self.grid))
        last_at: dict[int, int] = {}
        keys = _key(P)
        p_hat, p_sd = np.empty(T), np.empty(T)
        with np.errstate(divide="ignore"):
            log1mp = np.log1p(-self.grid)
        for t in range(T):
            if arrival[t]:
                c = last_at.get(int(keys[t]))
                if c is not None:
                    n = turns_cum[t] - turns_cum[c]
                    if n >= 1:
                        lr = float(np.exp(np.clip(self.log_lr_vis(float(E[c] @ E[t])), -30, 30)))
                        q0 = np.exp(n * log1mp)
                        logpost = self.decay * logpost + np.log(q0 * lr + (1 - q0))
            last_at[int(keys[t])] = t
            lp = logpost + self.log_prior
            w = np.exp(lp - lp.max())
            w /= w.sum()
            p_hat[t] = float(w @ self.grid)
            p_sd[t] = float(np.sqrt(w @ (self.grid - p_hat[t]) ** 2))
        return p_hat, p_sd
