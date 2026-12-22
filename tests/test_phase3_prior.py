"""Phase III: analytic slip likelihood (B6), log-space stability, reliability estimator, protection."""

import os

import numpy as np
import pytest

from labyrinth.datasets.noisy_trajectories import dead_reckon, inject_motion_noise
from labyrinth.datasets.trajectories import collect_trajectory
from labyrinth.environments.generator import generate_maze
from labyrinth.environments.simulator import LEFT, RIGHT
from labyrinth.models.motion_prior import ReliabilityEstimator, log_lr_odo, one_slip_counts, rotate


def _noisy(seed, p, size=15, steps=600):
    m = generate_maze(size, "loopy", seed)
    tr = collect_trajectory(m, steps, np.random.default_rng(seed))
    T = len(tr.codes)
    a = {"codes": tr.codes, "prev_action": tr.prev_action.astype(np.int64), "moved": tr.moved,
         "theme": np.zeros(T, np.int8), "pos": tr.pos.astype(np.int64), "heading": tr.heading.astype(np.int64),
         "true_effect": tr.true_effect.astype(np.int64)}
    return inject_motion_noise(a, p, 0.0, np.random.default_rng(seed + 1))


def test_rotation_matches_heading_convention():
    north, east = np.array([[-1, 0]]), np.array([[0, 1]])
    assert (rotate(north, np.array([1])) == east).all()        # clockwise: N -> E
    assert (rotate(east, np.array([-1])) == north).all()       # anticlockwise: E -> N


def test_single_slip_explains_every_same_place_pair():
    """Ground truth check: across exactly one slip, the one-slip geometry finds the true revisit."""
    checked = 0
    for seed in range(12):
        out = _noisy(seed, 0.04)
        ph = np.flatnonzero(out["phantom"])
        if len(ph) == 0:
            continue
        dr = dead_reckon(out["prev_action"], out["moved"])
        P, acts = dr[:, :2], out["prev_action"]
        t0 = np.arange(len(acts)) > 0
        keys = out["pos"][:, 0] * 1000 + out["pos"][:, 1]
        for q in np.flatnonzero(out["moved"])[::5]:
            m1 = one_slip_counts(P, acts, t0, int(q))
            for c in range(q):
                n_slips = int(out["phantom"][c + 1:q + 1].sum())
                if keys[c] == keys[q] and n_slips == 1:
                    assert m1[c] >= 1
                    checked += 1
                if n_slips == 0 and keys[c] == keys[q]:
                    assert (P[c] == P[q]).all()   # no slip: dead reckoning is exact
    assert checked > 10


def test_one_slip_counts_against_brute_force():
    out = _noisy(3, 0.1, steps=300)
    P = dead_reckon(out["prev_action"], out["moved"])[:, :2]
    acts = out["prev_action"]
    t0 = np.arange(len(acts)) > 0
    for q in (50, 150, len(acts) - 1):
        fast = one_slip_counts(P, acts, t0, q)
        slow = np.zeros(q, dtype=int)
        for c in range(q):
            for j in range(c + 1, q + 1):
                if acts[j] in (LEFT, RIGHT) and t0[j]:
                    sign = np.array([1 if acts[j] == LEFT else -1])
                    X = P[j] + rotate((P[q] - P[j])[None, :], sign)[0]
                    slow[c] += int((X == P[c]).all())
        assert np.array_equal(fast, slow)


def test_log_lr_limits_and_stability():
    # p = 0: exact odometry -> D=0 strongly positive, D!=0 impossible
    l = log_lr_odo(np.array([True, False]), np.array([0, 3]), np.array([5, 5]), 0.0, eps=0.01)
    assert np.isclose(l[0], np.log(100)) and l[1] == -np.inf
    # n = 0: odometry exact regardless of p
    l = log_lr_odo(np.array([True, False]), np.array([0, 0]), np.array([0, 0]), 0.1, eps=0.01)
    assert np.isclose(l[0], np.log(100)) and l[1] == -np.inf
    # huge n: no overflow / nan, tends to log(1) = 0 (odometry uninformative)
    l = log_lr_odo(np.array([True, False]), np.array([2, 0]), np.array([1e6, 1e6]), 0.05)
    assert np.all(np.isfinite(l)) and np.allclose(l, 0.0, atol=1e-6)
    # monotone: more turns -> less evidence from D=0
    n = np.arange(0, 200)
    l = log_lr_odo(np.ones(200, bool), np.zeros(200, int), n, 0.05)
    assert np.all(np.diff(l) <= 1e-12) and np.all(np.isfinite(l))
    # a single-slip explanation adds evidence when D != 0
    a = log_lr_odo(np.array([False]), np.array([1]), np.array([10]), 0.05)
    b = log_lr_odo(np.array([False]), np.array([0]), np.array([10]), 0.05)
    assert a[0] > b[0]


def test_reliability_dependent_denominator():
    """Amendment B2: with p -> 0 a zero displacement is near-conclusive; at 5% it matches eps."""
    dz, m1, n = np.array([True]), np.array([0]), np.array([30])
    exact = log_lr_odo(dz, m1, n, 0.0, eps=0.01, eps0=1e-4)
    assert np.isclose(exact[0], np.log(1e4))
    five = log_lr_odo(dz, m1, n, 0.05, eps=0.01, eps0=1e-4)
    const = log_lr_odo(dz, m1, n, 0.05, eps=0.01)
    assert abs(five[0] - const[0]) < 0.5            # nearly unchanged at realistic noise
    assert exact[0] > five[0] + 2                    # far stronger when odometry is reliable
    big = log_lr_odo(np.array([True, False]), np.array([0, 1]), np.array([1e6, 1e6]), 0.05, eps0=1e-4)
    assert np.all(np.isfinite(big))


def test_reliability_estimator_tracks_noise_and_stays_calibrated_in_width():
    """With an informative visual signal, the estimate separates p = 0 from p = 0.1."""
    rng = np.random.default_rng(0)
    est = ReliabilityEstimator(platt_a=10.0, platt_b=-5.0, train_pos_frac=0.25, half_life=1e9)
    for p_true in (0.0, 0.1):
        T = 3000
        P = np.zeros((T, 2), dtype=np.int64)
        P[:, 0] = rng.integers(0, 6, T)          # revisit a handful of positions repeatedly
        turns = np.cumsum(rng.random(T) < 0.5)
        arrival = np.ones(T, bool)
        E = np.zeros((T, 4))
        last = {}
        for t in range(T):
            c = last.get(int(P[t, 0]))
            if c is None:
                E[t] = rng.normal(size=4)
            else:
                n = turns[t] - turns[c]
                same = rng.random() < (1 - p_true) ** n      # no slip -> really the same place
                E[t] = E[c] if same else rng.normal(size=4)
            E[t] /= np.linalg.norm(E[t])
            last[int(P[t, 0])] = t
        p_hat, sd = est.estimate(P, turns, arrival, E)
        if p_true == 0:
            assert p_hat[-1] < 0.02
        else:
            assert 0.05 < p_hat[-1] < 0.2
        assert np.all(sd >= 0) and sd[0] > sd[-1]


def test_protected_splits_refuse_to_load(tmp_path):
    from labyrinth.datasets.place_pairs import guard_protected
    (tmp_path / "pt_x").mkdir()
    (tmp_path / "pt_x" / "PROTECTED").write_text("x")
    old = os.environ.pop("LABYRINTH_PROTECTED_EVAL", None)
    try:
        with pytest.raises(PermissionError):
            guard_protected(tmp_path, "pt_x")
        os.environ["LABYRINTH_PROTECTED_EVAL"] = "1"
        guard_protected(tmp_path, "pt_x")
    finally:
        os.environ.pop("LABYRINTH_PROTECTED_EVAL", None)
        if old is not None:
            os.environ["LABYRINTH_PROTECTED_EVAL"] = old
