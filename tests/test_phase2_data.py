"""Phase II: motion-noise injection, dead reckoning, genuine-revisit labels, split isolation."""

import copy
import json

import numpy as np
import pandas as pd
import pytest

from labyrinth.datasets.noisy_trajectories import build_v2, dead_reckon, inject_motion_noise, true_pose_in_start_frame
from labyrinth.datasets.revisit_sampling import MIN_DEPARTURE, MIN_DT, FusionData
from labyrinth.datasets.trajectories import collect_trajectory
from labyrinth.environments.generator import generate_maze
from labyrinth.environments.simulator import FORWARD, LEFT, NO_ACTION, RIGHT, MazeSimulator


def _traj(seed=0, size=15, steps=400):
    m = generate_maze(size, "loopy", seed)
    tr = collect_trajectory(m, steps, np.random.default_rng(seed))
    T = len(tr.codes)
    return m, {"codes": tr.codes, "prev_action": tr.prev_action.astype(np.int64), "moved": tr.moved,
               "theme": np.zeros(T, np.int8), "pos": tr.pos.astype(np.int64), "heading": tr.heading.astype(np.int64),
               "true_effect": tr.true_effect.astype(np.int64)}


def test_zero_noise_is_identity():
    _, a = _traj()
    out = inject_motion_noise(a, 0.0, 0.0, np.random.default_rng(0))
    for k in ("codes", "prev_action", "moved", "pos", "heading"):
        assert np.array_equal(out[k], a[k])
    assert not out["phantom"].any() and np.array_equal(out["true_moved"], a["moved"])


def test_turn_slips_are_silent_and_removable():
    _, a = _traj(1)
    out = inject_motion_noise(a, 0.3, 0.0, np.random.default_rng(1))
    ph = out["phantom"]
    assert ph.any()
    idx = np.flatnonzero(ph)
    # a failed turn: reported as a turn, no translation, the view and the true state do not change
    assert np.isin(out["prev_action"][idx], (LEFT, RIGHT)).all()
    assert not out["moved"][idx].any() and (out["true_effect"][idx] == NO_ACTION).all()
    assert np.array_equal(out["codes"][idx], out["codes"][idx - 1])
    assert np.array_equal(out["pos"][idx], out["pos"][idx - 1]) and np.array_equal(out["heading"][idx], out["heading"][idx - 1])
    # removing the failed attempts recovers the exact base trajectory
    for k in ("codes", "prev_action", "pos", "heading"):
        assert np.array_equal(out[k][~ph], a[k])


def test_slip_frequency_matches_rate_and_is_deterministic():
    _, a = _traj(2, size=21, steps=1500)
    turns = int(np.isin(a["true_effect"][1:], (LEFT, RIGHT)).sum())
    n_fail = [inject_motion_noise(a, 0.2, 0.0, np.random.default_rng(s))["phantom"].sum() for s in range(20)]
    rate = np.sum(n_fail) / (np.sum(n_fail) + 20 * turns)  # failed attempts / all turn commands
    assert abs(rate - 0.2) < 0.02
    o1 = inject_motion_noise(a, 0.05, 0.05, np.random.default_rng(9))
    o2 = inject_motion_noise(a, 0.05, 0.05, np.random.default_rng(9))
    assert all(np.array_equal(o1[k], o2[k]) for k in o1)


def test_injection_matches_native_simulator_semantics():
    """A native slip leaves state unchanged and reports the commanded turn, exactly like a phantom."""
    m = generate_maze(9, "dfs", 3)
    sim = MazeSimulator(m, turn_slip_prob=1.0, start_heading=0)
    before = sim.observe()
    res = sim.step(LEFT)
    assert res.prev_action == LEFT and not res.moved and res.true_action_effect == NO_ACTION
    assert np.array_equal(res.codes, before) and sim.heading == 0


def test_moved_flip_only_on_forward_and_truth_kept():
    _, a = _traj(4)
    out = inject_motion_noise(a, 0.0, 0.5, np.random.default_rng(4))
    flipped = out["moved"] != out["true_moved"]
    assert flipped.any() and (out["prev_action"][flipped] == FORWARD).all()
    assert np.array_equal(out["true_moved"], a["moved"])


def test_dead_reckoning_exact_without_noise_and_drifts_with_slips():
    _, a = _traj(5, size=21, steps=1200)
    dr = dead_reckon(a["prev_action"], a["moved"])
    assert np.array_equal(dr, true_pose_in_start_frame(a["pos"], a["heading"]))
    out = inject_motion_noise(a, 0.2, 0.0, np.random.default_rng(5))
    dr = dead_reckon(out["prev_action"], out["moved"])
    assert not np.array_equal(dr, true_pose_in_start_frame(out["pos"], out["heading"]))


@pytest.fixture(scope="module")
def tiny_v2(tiny_dataset, tmp_path_factory):
    root = tiny_dataset.parent
    cfg = {"name": "tiny_v2", "base": tiny_dataset.name, "seed": 1, "derived": {
        "train_p05": {"base_split": "train", "turn_slip": 0.05},
        "val_p05": {"base_split": "val", "turn_slip": 0.05},
        "test_id_p00": {"base_split": "test_id", "turn_slip": 0.0},
        "test_id_p10": {"base_split": "test_id", "turn_slip": 0.10},
        "test_flip_q05": {"base_split": "test_id", "moved_flip": 0.05}}}
    return build_v2(cfg, root)


def test_v2_obs_files_hold_no_privileged_fields(tiny_v2):
    for split in ("train_p05", "test_flip_q05"):
        assert set(np.load(tiny_v2 / split / "obs.npz").files) == {"codes", "prev_action", "moved", "traj_id", "t", "theme"}
        assert {"true_moved", "phantom", "true_effect"} <= set(np.load(tiny_v2 / split / "labels.npz").files)
    meta = json.loads((tiny_v2 / "dataset.json").read_text())
    assert meta["summary"]["test_id_p00"]["mean_final_drift_l1"] == 0


def test_v2_split_isolation(tiny_v2):
    h = {s: set(pd.read_csv(tiny_v2 / s / "trajectories.csv")["maze_hash"]) for s in ("train_p05", "val_p05", "test_id_p10")}
    assert h["train_p05"].isdisjoint(h["val_p05"]) and h["train_p05"].isdisjoint(h["test_id_p10"])
    assert h["val_p05"].isdisjoint(h["test_id_p10"])


def test_genuine_revisit_labels(tiny_v2):
    fd = FusionData(tiny_v2, "test_id_p10")
    pos = fd.d.positions()
    n_checked = 0
    for q in np.flatnonzero(fd.arrival)[::3]:
        g, sh = fd.positives(int(q))
        for c in g:
            assert (pos[c] == pos[q]).all() and q - c >= MIN_DT and fd.departure(int(c), int(q)) >= MIN_DEPARTURE
            assert fd.d.visit[c] != fd.d.visit[q]
            n_checked += 1
        for c in sh:
            assert (pos[c] == pos[q]).all()
            assert q - c < MIN_DT or fd.departure(int(c), int(q)) < MIN_DEPARTURE
    assert n_checked > 0


def test_dt_matched_hard_negatives(tiny_v2):
    fd = FusionData(tiny_v2, "val_p05")
    p = fd.sample_pairs(np.random.default_rng(0), "genuine")
    pos = fd.d.positions()
    assert ((pos[p.c] == pos[p.q]).all(1) == (p.label == 1)).all()
    assert (p.c < p.q).all() and (fd.d.traj_id[p.c] == fd.d.traj_id[p.q]).all()
    anchor = {int(q): int(c) for c, q, lab in zip(p.c, p.q, p.label) if lab == 1}
    for c, q, k in zip(p.c, p.q, p.kind):
        if k in ("aliased", "near", "random"):
            cp = anchor[int(q)]
            assert abs(int(c) - cp) <= max(5, int(0.25 * (q - cp)))
            if k == "aliased":
                assert fd.d.sig[c] == fd.d.sig[q]
            if k == "near":
                assert 1 <= fd.geodesic(np.array([c]), np.array([q]))[0] <= 2


def test_motion_features_use_only_reported_stream(tiny_v2):
    fd = FusionData(tiny_v2, "test_id_p10")
    c = np.arange(0, 40)
    q = c + 30
    f1 = fd.motion_features(c, q)
    fd.d._pos = np.zeros_like(fd.d._pos)  # scramble the privileged labels
    assert np.array_equal(f1, fd.motion_features(c, q))


def test_exact_odometry_zero_displacement_iff_same_cell(tiny_v2):
    fd = FusionData(tiny_v2, "test_id_p00")
    rng = np.random.default_rng(0)
    pos = fd.d.positions()
    tr = fd.d.traj_id
    a = rng.integers(fd.d.n, size=3000)
    b = np.clip(a + rng.integers(1, 200, size=3000), 0, fd.d.n - 1)
    keep = tr[a] == tr[b]
    a, b = a[keep], b[keep]
    l1, _ = fd.odometry_terms(a, b)
    assert np.array_equal(l1 == 0, (pos[a] == pos[b]).all(1))
