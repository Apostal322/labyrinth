import json

import numpy as np
import pandas as pd

from labyrinth.datasets.generate import maze_hash
from labyrinth.datasets.place_pairs import NEG_TYPES, PairSampler, SplitData, fixed_eval_pairs
from labyrinth.datasets.trajectories import collect_trajectory
from labyrinth.environments.generator import generate_maze
from labyrinth.environments.observations import local_codes

SPLITS = ("train", "val", "test_id", "test_struct", "test_size", "test_appearance", "test_odom_noise")


def test_trajectory_consistency():
    m = generate_maze(15, "loopy", 4)
    tr = collect_trajectory(m, 300, np.random.default_rng(0))
    assert len(tr.codes) == 300 and tr.codes.shape[1:] == (7, 7)
    for t in range(300):  # recorded codes equal the view rendered from the privileged state
        assert np.array_equal(tr.codes[t], local_codes(m, *map(int, tr.pos[t]), int(tr.heading[t])))
    steps = np.abs(np.diff(tr.pos.astype(int), axis=0)).sum(1)
    assert set(np.unique(steps)) <= {0, 1}
    assert np.array_equal(steps == 1, tr.moved[1:])
    n_free = int((m.grid == 0).sum())
    full = collect_trajectory(m, 6 * n_free, np.random.default_rng(0))
    assert len({tuple(p) for p in full.pos.tolist()}) == n_free  # DFS exploration eventually covers the maze


def test_trajectory_reproducible():
    m = generate_maze(9, "dfs", 1)
    a = collect_trajectory(m, 100, np.random.default_rng(5))
    b = collect_trajectory(m, 100, np.random.default_rng(5))
    assert np.array_equal(a.codes, b.codes) and np.array_equal(a.pos, b.pos)


def test_no_maze_leakage_across_splits(tiny_dataset):
    seen = {}
    for s in SPLITS:
        df = pd.read_csv(tiny_dataset / s / "trajectories.csv")
        for h in df["maze_hash"]:
            assert h not in seen, f"maze in {s} duplicates one in {seen.get(h)}"
            seen[h] = s
        z = np.load(tiny_dataset / s / "mazes.npz")
        for k, size in enumerate(z["sizes"]):
            assert maze_hash(z["grids"][k, :size, :size]) in set(df["maze_hash"])


def test_split_specs_respected(tiny_dataset):
    meta = json.loads((tiny_dataset / "dataset.json").read_text())
    for s in SPLITS:
        df = pd.read_csv(tiny_dataset / s / "trajectories.csv")
        spec = meta["config"]["splits"][s]
        assert set(df["generator"]) <= set(spec["generators"])
        assert set(df["size"]) <= set(spec["sizes"])
        assert set(df["theme"]) <= set(spec["themes"])
    assert set(pd.read_csv(tiny_dataset / "test_appearance" / "trajectories.csv")["theme"]).isdisjoint(
        set(pd.read_csv(tiny_dataset / "train" / "trajectories.csv")["theme"]))


def test_obs_file_has_no_privileged_arrays(tiny_dataset):
    z = np.load(tiny_dataset / "train" / "obs.npz")
    assert set(z.files) == {"codes", "prev_action", "moved", "traj_id", "t", "theme"}


def test_pair_labels_correct(tiny_dataset):
    d = SplitData(tiny_dataset, "train")
    b = PairSampler(d).sample(400, np.random.default_rng(0))
    pos = d.positions()
    same_cell = (pos[b.i] == pos[b.j]).all(1) & (d.traj_id[b.i] == d.traj_id[b.j])
    assert np.array_equal(same_cell, b.label == 1)
    assert (d.traj_id[b.i] == d.traj_id[b.j]).all()  # pairs never cross mazes
    assert (b.i != b.j).all()
    for k in range(len(b.label)):
        i, j, kind = b.i[k], b.j[k], b.kind[k]
        if kind == "near":
            assert 1 <= np.abs(pos[i] - pos[j]).sum() <= 2
        elif kind == "aliased":
            assert d.sig[i] == d.sig[j] and not (pos[i] == pos[j]).all()
        elif kind == "revisit":
            assert d.visit[i] != d.visit[j]
        elif kind == "same_visit":
            assert d.visit[i] == d.visit[j]
    assert set(b.kind[b.label == 0]) <= set(NEG_TYPES)
    assert abs(b.label.mean() - 0.5) < 1e-9


def test_eval_pairs_and_render_deterministic(tiny_dataset):
    d = SplitData(tiny_dataset, "val")
    a, b = fixed_eval_pairs(d, 200, 1), fixed_eval_pairs(d, 200, 1)
    assert np.array_equal(a.i, b.i) and np.array_equal(a.j, b.j)
    x1 = d.render_eval(a.i[:16], seed=3)
    x2 = d.render_eval(a.i[:16], seed=3)
    assert x1.shape == (16, 3, 28, 28) and np.array_equal(x1, x2)


def test_windows_do_not_cross_trajectories(tiny_dataset):
    d = SplitData(tiny_dataset, "train")
    idx = d.traj_start[1:4]
    w = d.windows(idx, 8)
    assert (w[:, :-1] == -1).all() and (w[:, -1] == idx).all()
    w = d.windows(np.array([d.traj_start[2] + 3]), 8)
    assert (w[0, :4] == -1).all() and (d.traj_id[w[0, 4:]] == 2).all()
