"""Classical pose estimators and the benchmark audit of Phase V (NumPy only)."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from labyrinth import phase5 as P5
from labyrinth.environments.simulator import FORWARD, LEFT, RIGHT
from labyrinth.pomdp.env import PomdpEnv
from labyrinth.pomdp.estimators import BeamSlam, DeadReckoning, LegacyViewCheck, MapFilter, TwoFrame, to_world
from labyrinth.pomdp.generators import make_maze
from labyrinth.pomdp.model import (VIEW, MotionConfig, SensorConfig, clean_view, emission, frame_loglik, loglik_table)

CLEAN = SensorConfig(fov_deg=90, range=3, dropout=0.0, flip_near=0.0, flip_far=0.0, landmark_miss=0.0, blackout=0.0)
EXACT = MotionConfig(turn_under=0.0, turn_over=0.0, fwd_fail=0.0, fwd_over=0.0, report_flip=0.0)
NOISY_S = SensorConfig(fov_deg=90, range=3, dropout=0.10, flip_near=0.02, flip_far=0.06, landmark_miss=0.2, blackout=0.02)
NOISY_M = MotionConfig(turn_under=0.05, turn_over=0.03, fwd_fail=0.05, fwd_over=0.03, report_flip=0.05)


def spec(family="loopy", size=15, seed=3, density=0.05, env_seed=11):
    return {"family": family, "size": size, "seed": seed, "landmark_density": density, "env_seed": env_seed, "index": 0}


def rollout(sensor, motion, steps=150, **kw):
    """Run every estimator on one privileged exploration walk; returns per-step exactness and the filter's beliefs."""
    sp = spec(**kw)
    maze = make_maze(sp["family"], sp["size"], sp["seed"], sp["landmark_density"])
    env = PomdpEnv(maze, sensor, motion, seed=sp["env_seed"], terminate_on_exit=False, max_steps=steps + 1)
    obs = env.reset()
    pv = env.privileged()
    start, h0 = pv.start, pv.start_heading
    est = {"dead_reckoning": DeadReckoning(), "legacy_view_check": LegacyViewCheck(), "two_frame": TwoFrame(sensor, motion),
           "beam_slam": BeamSlam(sensor, motion, beam=24), "motion_filter": MapFilter(maze, start, h0, sensor, motion, use_views=False),
           "map_filter": MapFilter(maze, start, h0, sensor, motion)}
    for e in est.values():
        e.reset(obs)
    policy = P5.ExploreWalk(maze, sp["env_seed"], 0.08)
    exact = {k: [] for k in est}
    p_true, entropy, sums = [], {"map_filter": [], "motion_filter": []}, []
    for _ in range(steps):
        action = policy.act(pv.pos, pv.heading)
        obs = env.step(action)[0]
        pv = env.privileged()
        for k, e in est.items():
            e.step(action, obs)
            exact[k].append(e.world_pose(start, h0) == (*pv.pos, pv.heading))
        mf = est["map_filter"]
        assert np.isfinite(mf.b).all() and (mf.b >= 0).all()
        sums.append(mf.b.sum())
        p_true.append(mf.probability_of(pv.pos, pv.heading))
        for k in entropy:
            b = est[k].b[est[k].b > 0]
            entropy[k].append(float(-(b * np.log(b)).sum()))
        slam = est["beam_slam"]
        assert len(slam.poses) <= slam.K and len({tuple(p) for p in slam.poses.tolist()}) == len(slam.poses)
        assert np.isfinite(slam.logw).all() and slam.logw.max() == 0 and 0 < slam.pose_probability() <= 1
    return {k: np.array(v) for k, v in exact.items()}, np.array(p_true), entropy, np.array(sums)


def test_every_estimator_is_exact_without_noise():
    exact, p_true, entropy, sums = rollout(CLEAN, EXACT, steps=200)
    for k, v in exact.items():
        if k != "legacy_view_check":
            assert v.all(), k
    assert np.allclose(p_true, 1.0) and np.allclose(sums, 1.0)
    # Phase IV's count-based check assumes an omnidirectional view. With a forward cone two views of
    # different directions share their blind cells, so it mistakes real turns for slips.
    assert not exact["legacy_view_check"].all()
    exact360, *_ = rollout(replace(CLEAN, fov_deg=360), EXACT, steps=120)
    assert all(v.all() for v in exact360.values())


def test_belief_filter_stays_normalised_and_keeps_the_true_state_possible():
    exact, p_true, entropy, sums = rollout(NOISY_S, NOISY_M, steps=300)
    assert np.allclose(sums, 1.0, atol=1e-9)
    assert (p_true > 0).all()                      # an exact model never rules out what actually happened
    assert p_true.min() < 0.99 and p_true.max() > 0.99      # genuinely uncertain at times, certain at others
    assert np.mean(entropy["motion_filter"]) > np.mean(entropy["map_filter"])   # views carry information
    assert exact["map_filter"].mean() > exact["motion_filter"].mean()


def test_true_state_has_the_highest_expected_frame_likelihood():
    maze = make_maze("prim", 9, 2, 0.15)
    table = loglik_table(NOISY_S, 3)
    states = [(int(r), int(c), h) for r, c in np.argwhere(maze.grid == 0) for h in range(4)]
    stack = np.stack([clean_view(maze, *s, NOISY_S).reshape(-1) for s in states]).astype(np.int64)
    E = emission(NOISY_S, 3)
    assert np.allclose(E.sum(axis=2), 1.0)
    ll = np.stack([frame_loglik(stack[i].reshape(VIEW, VIEW).astype(np.uint8), stack, table) for i in range(len(states))])
    assert np.isfinite(ll).all()
    assert (ll.argmax(axis=1) == np.arange(len(states))).mean() > 0.1      # aliasing: many poses share a clean view
    assert (ll.max(axis=1) == ll[np.arange(len(states)), np.arange(len(states))]).all()   # but none beats the truth


def test_two_frame_check_reproduces_the_phase4_shortcut_under_the_legacy_sensor():
    legacy = SensorConfig(fov_deg=360, range=3, dropout=0.05, flip_near=0.0, flip_far=0.0, landmark_miss=0.0, blackout=0.0)
    slips = MotionConfig(turn_under=0.3, turn_over=0.0, fwd_fail=0.0, fwd_over=0.0, report_flip=0.0)
    exact, *_ = rollout(legacy, slips, steps=300)
    assert exact["two_frame"].mean() > 0.97 and exact["legacy_view_check"].mean() > 0.9
    assert exact["dead_reckoning"].mean() < 0.5


def test_two_frames_cannot_tell_a_quarter_turn_from_a_half_turn_with_a_forward_view():
    always_over = replace(EXACT, turn_over=0.5)
    maze = make_maze("dfs", 15, 4, 0.0)
    env = PomdpEnv(maze, CLEAN, always_over, seed=2, terminate_on_exit=False, max_steps=10**6)
    two = TwoFrame(CLEAN, always_over)
    obs = env.reset()
    two.reset(obs)
    rng = np.random.default_rng(0)
    got, truth = [], []
    for _ in range(300):
        a = LEFT if rng.random() < 0.5 else RIGHT
        obs = env.step(a)[0]
        two.step(a, obs)
        got.append(two.last_outcome)
        truth.append(env.privileged().outcome)
    got, truth = np.array(got), np.array(truth)
    assert (truth == 2).mean() > 0.3
    assert (got[truth == 2] == 2).mean() < 0.7     # half turns are mostly not identified from two frames ...
    exact, *_ = rollout(CLEAN, replace(EXACT, turn_over=0.15), steps=300, family="loopy")
    assert exact["beam_slam"].mean() > exact["two_frame"].mean() + 0.1    # ... but a map built from history resolves many


def test_relative_frame_conversion():
    assert to_world((0, 0, 0), (5, 5), 0) == (5, 5, 0)
    assert to_world((-2, 0, 0), (5, 5), 1) == (5, 7, 1)      # two cells "ahead" of a start facing east
    assert to_world((0, 3, 1), (5, 5), 2) == (5, 2, 3)
    dr = DeadReckoning()
    dr.reset({"view": None, "moved": False})
    dr.step(RIGHT, {"moved": False})
    dr.step(FORWARD, {"moved": True})
    assert dr.pose == (0, 1, 1) and dr.world_pose((3, 3), 3) == (2, 3, 0)


def test_audit_rows_events_and_gate_arithmetic():
    rows, events, info = P5.run_trajectory(spec(), CLEAN, EXACT, 60, 0.08)
    assert {r["estimator"] for r in rows} == set(P5.ESTIMATORS) and not events and info["n_error_events"] == 0
    assert all(r["exact_frac"] == 1.0 and not r["lost"] and r["final_exact"] for r in rows if r["estimator"] != "legacy_view_check")
    rows, events, info = P5.run_trajectory(spec(), NOISY_S, NOISY_M, 200, 0.08)
    assert len(events) == info["n_error_events"] > 0
    for ev in events:
        assert ev["true"] != ev["nominal"] and ev["kind"] in ("turn", "forward")
        assert {"est_two_frame", "exact_within_beam_slam", "exact_within_map_filter"} <= set(ev)
    df = pd.DataFrame([{"index": i, "estimator": e, "exact_frac": v} for i in range(6) for e, v in (("a", 0.9), ("b", 0.5 + 0.01 * i))])
    c = P5.paired(df, "a", "b")
    assert c["n_mazes"] == 6 and abs(c["diff"] - 0.375) < 1e-9 and c["ci_lo"] > 0.3 and c["ci_hi"] < 0.45


def test_development_mazes_are_deterministic_and_use_their_own_seed_stream():
    a, b = P5.dev_mazes(), P5.dev_mazes()
    assert a == b and len(a) == 5 * P5.CFG["dev"]["mazes_per_family"]
    assert len({(m["family"], m["seed"]) for m in a}) == len(a)
    assert min(m["seed"] for m in a) >= 500_000_000           # Phase I-IV seeds are all below 300,000,000
    assert {m["family"] for m in a} == {"dfs", "prim", "loopy", "rooms", "tiled"}


@pytest.mark.parametrize("cid", list(P5.CFG["candidates"]))
def test_candidate_configurations_are_valid_probability_models(cid):
    sensor, motion = P5.candidate(cid)
    assert 0 <= motion.turn_under + motion.turn_over < 1 and 0 <= motion.fwd_fail + motion.fwd_over < 1
    assert np.allclose(emission(sensor, 3).sum(axis=2), 1.0)
    assert sensor.range <= 3 and sensor.fov_deg in (60, 90, 120, 360)


def test_place_consistency_ignores_the_frame_and_charges_only_inconsistency():
    rng = np.random.default_rng(0)
    truth = np.cumsum(rng.integers(-1, 2, size=(200, 2)), axis=0) % 5        # many revisits
    assert P5.pair_consistency(truth, truth)["pair_f1"] == 1.0
    assert P5.pair_consistency(truth, truth + np.array([40, -7]))["pair_f1"] == 1.0          # shifted frame: still perfect
    assert P5.pair_consistency(truth, truth[:, ::-1] * np.array([1, -1]))["pair_f1"] == 1.0   # rotated frame: still perfect
    drift = truth + np.arange(200)[:, None] // 20                                             # a slowly sliding estimate
    worse = P5.pair_consistency(truth, drift)
    assert worse["pair_f1"] < 0.6 and worse["pair_positives"] > 0
    assert P5.pair_consistency(truth, np.zeros_like(truth))["pair_recall"] == 1.0             # "always the same place" ...
    assert P5.pair_consistency(truth, np.zeros_like(truth))["pair_precision"] < 0.2           # ... has no precision
