"""LABYRINTH-Bench v2 manifests, datasets and the first neural model (Phase V, part 2)."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from labyrinth.pomdp import data as D
from labyrinth.pomdp.generators import make_maze
from labyrinth.pomdp.nbn import NBN, load_model, outcome_loss, save_model
from labyrinth.pomdp.train import outcome_metrics, predict, train_run

MAN = json.loads(D.MANIFEST.read_text(encoding="utf-8"))
CFG = D.bench()


# ----------------------------------------------------------------------------- manifest
def test_manifest_matches_the_registered_config_and_its_hash():
    assert MAN["benchmark_sha256"] == D.sha256(D.BENCH) and MAN["pomdp_config_sha256"] == D.sha256(D.POMDP)
    assert set(MAN["sets"]) == set(CFG["sets"]) and MAN["default_candidate"] == "C5"
    for name, spec in CFG["sets"].items():
        s = MAN["sets"][name]
        assert len(s["mazes"]) == spec["n_mazes"] and s["protected"] == spec["protected"] and s["steps"] == spec["steps"]
        assert all(len(m["trajectories"]) == spec["traj_per_maze"] for m in s["mazes"])
        assert {m["family"] for m in s["mazes"]} == set(spec["families"])
        assert all(m["size"] in spec["families"][m["family"]] for m in s["mazes"])
    assert len(MAN["sets"]["pt_id"]["mazes"]) == 600           # the frozen confirmation sample size


def test_no_maze_is_shared_between_sets_or_with_earlier_phases():
    owner = {}
    for name, s in MAN["sets"].items():
        for m in s["mazes"]:
            assert m["fingerprint"] not in owner, (name, owner.get(m["fingerprint"]))
            owner[m["fingerprint"]] = name
    p4 = json.loads(Path("docs/phase4_nav_manifest.json").read_text())
    earlier = {m["maze_hash"] for s in p4["sets"].values() for m in s["mazes"]}
    assert not earlier & set(owner)
    seeds = [(m["family"], m["size"], m["seed"]) for s in MAN["sets"].values() for m in s["mazes"]]
    env_seeds = [t["env_seed"] for s in MAN["sets"].values() for m in s["mazes"] for t in m["trajectories"]]
    assert len(set(seeds)) == len(seeds) and len(set(env_seeds)) == len(env_seeds)


def test_every_set_draws_from_its_own_seed_stream():
    for name, spec in CFG["sets"].items():
        lo = spec["offset"] * 10_000_000
        assert all(lo <= m["seed"] < lo + 10_000_000 for m in MAN["sets"][name]["mazes"]), name
    assert len({spec["offset"] for spec in CFG["sets"].values()} | {50}) == len(CFG["sets"]) + 1   # 50 = development audit


def test_fingerprints_are_reproducible_and_symmetry_invariant():
    for name in ("train", "val"):
        for m in MAN["sets"][name]["mazes"][:6]:
            grid = make_maze(m["family"], m["size"], m["seed"], m["landmark_density"]).grid
            assert D.fingerprint(grid) == m["fingerprint"]
            assert D.fingerprint(np.rot90(grid, 3)) == m["fingerprint"] == D.fingerprint(np.flipud(grid))
    a = make_maze("dfs", 15, 1).grid
    assert D.fingerprint(a) != D.fingerprint(make_maze("dfs", 15, 2).grid)


def test_protected_sets_need_the_guard_and_are_never_written(monkeypatch, tmp_path):
    monkeypatch.delenv(D.GUARD, raising=False)
    for name, spec in CFG["sets"].items():
        if spec["protected"]:
            with pytest.raises(PermissionError):
                D.maze_set(name)
            with pytest.raises(PermissionError):
                D.build_set(name, root=tmp_path)
        else:
            assert D.maze_set(name)["mazes"]
    monkeypatch.setenv(D.GUARD, "1")
    assert len(D.maze_set("pt_id")["mazes"]) == 600
    with pytest.raises(PermissionError):
        D.build_set("pt_id", root=tmp_path)                       # even with the guard: only the final evaluation generates them


def test_frozen_files_are_pinned_and_use_unix_line_endings():
    attrs = Path(".gitattributes").read_text(encoding="utf-8")
    for path in ("configs/phase5_benchmark.yaml", "docs/phase5_manifest.json", "configs/phase5_pomdp.yaml"):
        assert any(ln.split()[:2] == [path, "-text"] for ln in attrs.splitlines() if ln.strip()), path
        assert b"\r" not in Path(path).read_bytes(), path


def test_conditions_change_only_what_they_declare():
    s0, m0 = D.condition("nominal")
    s1, m1 = D.condition("motion_heavy")
    s2, m2 = D.condition("sense_heavy")
    assert s1 == s0 and m1 != m0 and m1.turn_over == 0.05
    assert m2 == m0 and s2.dropout == 0.20 and s2.fov_deg == s0.fov_deg == 90 and s2.flanks and s0.flanks


# ----------------------------------------------------------------------------- datasets
def test_dataset_is_deterministic_and_keeps_privileged_labels_apart(tmp_path):
    a = D.build_set("val", root=tmp_path / "a", limit=2, steps=40)
    D.build_set("val", root=tmp_path / "b", limit=2, steps=40)
    oa, ob = np.load(tmp_path / "a" / "val" / "obs.npz"), np.load(tmp_path / "b" / "val" / "obs.npz")
    la, lb = np.load(tmp_path / "a" / "val" / "labels.npz"), np.load(tmp_path / "b" / "val" / "labels.npz")
    assert set(oa.files) == {"view", "prev_action", "moved", "exit_seen", "traj", "t"}      # nothing privileged
    assert set(la.files) == {"outcome", "nominal", "pos", "heading"}
    assert all((oa[k] == ob[k]).all() for k in oa.files) and all((la[k] == lb[k]).all() for k in la.files)
    assert a["n_trajectories"] == 4 and a["frames"] == 4 * 41 and a["manifest_sha256"] == D.sha256(D.MANIFEST)
    d = D.load_set("val", root=tmp_path / "a")
    assert d["view"].shape == (4, 41, 7, 7) and d["outcome"].shape == (4, 41)
    assert (d["outcome"][:, 0] == -1).all() and (d["prev_action"][:, 0] == 3).all()         # reset frame carries no command
    assert set(np.unique(d["outcome"][:, 1:])) <= {0, 1, 2}
    assert set(D.load_set("val", root=tmp_path / "a", labels=False)) == {"view", "prev_action", "moved", "exit_seen"}
    # positions are consistent with the executed motion: a forward outcome k moves exactly k cells
    fwd = d["prev_action"][:, 1:] == 0
    step = np.abs(np.diff(d["pos"].astype(int), axis=1)).sum(axis=2)
    assert (step[fwd] == d["outcome"][:, 1:][fwd]).all() and (step[~fwd] == 0).all()


# ----------------------------------------------------------------------------- model
def batch(B=3, T=12, seed=0):
    g = torch.Generator().manual_seed(seed)
    view = torch.randint(0, 6, (B, T, 7, 7), generator=g)
    act = torch.randint(0, 3, (B, T), generator=g)
    rep = torch.randint(0, 2, (B, T), generator=g)
    y = torch.randint(0, 3, (B, T), generator=g)
    y[:, 0] = -1
    return view, act, rep, y


@pytest.mark.parametrize("mode", ["gru", "two_frame"])
def test_model_forward_backward_and_masked_loss(mode):
    torch.manual_seed(0)
    model = NBN(mode=mode)
    view, act, rep, y = batch()
    logits, _ = model(view, act, rep)
    assert logits.shape == (3, 12, 3) and torch.isfinite(logits).all()
    loss = outcome_loss(logits, y)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert torch.isfinite(loss) and grads and all(torch.isfinite(g).all() for g in grads) and any(g.abs().sum() > 0 for g in grads)
    y2 = y.clone()
    y2[:, 0] = 2                                              # the reset frame must not count
    full = torch.nn.functional.cross_entropy(logits[:, 1:].reshape(-1, 3), y[:, 1:].reshape(-1))
    assert torch.allclose(outcome_loss(logits, y), full) and not torch.allclose(outcome_loss(logits, y2), full)
    assert 50_000 < model.n_parameters() < 400_000


def test_models_see_exactly_the_history_they_are_supposed_to():
    torch.manual_seed(1)
    view, act, rep, _ = batch(B=2, T=20, seed=3)
    changed = view.clone()
    changed[:, 5] = (changed[:, 5] + 1) % 6                   # alter frame 5 only
    with torch.no_grad():
        gru, two = NBN(mode="gru").eval(), NBN(mode="two_frame").eval()
        a, b = gru(view, act, rep)[0], gru(changed, act, rep)[0]
        assert torch.equal(a[:, :5], b[:, :5]) and not torch.allclose(a[:, 5:], b[:, 5:])       # causal, and remembers
        assert not torch.allclose(a[:, 19], b[:, 19])
        a, b = two(view, act, rep)[0], two(changed, act, rep)[0]
        assert torch.equal(a[:, :5], b[:, :5]) and torch.equal(a[:, 7:], b[:, 7:])              # frames t-1 and t only
        assert not torch.allclose(a[:, 5:7], b[:, 5:7])
        a, b = gru.forward_window(view, act, rep, 4), gru.forward_window(changed, act, rep, 4)
        assert torch.allclose(a[:, :5], b[:, :5]) and torch.allclose(a[:, 9:], b[:, 9:], atol=1e-6)   # frames t-3 .. t
        assert not torch.allclose(a[:, 5:9], b[:, 5:9])
        full = gru.forward_window(view, act, rep, 20)
        assert torch.allclose(full, gru(view, act, rep)[0], atol=1e-5)                          # a long enough window = the GRU


def test_checkpoint_round_trip_reproduces_outputs(tmp_path):
    torch.manual_seed(2)
    model = NBN(mode="gru", hidden=64)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    view, act, rep, y = batch()
    outcome_loss(model(view, act, rep)[0], y).backward()
    opt.step()
    save_model(model, tmp_path / "m.pt", {"epoch": 3}, opt)
    again, ck = load_model(tmp_path / "m.pt")
    assert ck["meta"] == {"epoch": 3} and ck["cfg"]["hidden"] == 64 and ck["optimizer"] is not None
    with torch.no_grad():
        assert torch.equal(model.eval()(view, act, rep)[0], again(view, act, rep)[0])


def test_optimisation_reduces_the_loss_on_real_trajectories(tmp_path):
    """Optimisation sanity on a few real trajectories: the loss falls from its initial value to the level of
    the best constant predictor or below. Whether the model learns more than that is a question for
    held-out data (gate G), not for a unit test: motion errors are random and cannot be memorised quickly."""
    D.build_set("val", root=tmp_path, limit=4, steps=60)
    d = D.load_set("val", root=tmp_path)
    view, act = torch.from_numpy(d["view"]), torch.from_numpy(d["prev_action"])
    rep, y = torch.from_numpy(d["moved"].astype(np.int64)), torch.from_numpy(d["outcome"].astype(np.int64))
    torch.manual_seed(0)
    model = NBN(mode="gru", hidden=64)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    first = None
    for _ in range(60):
        loss = outcome_loss(model(view, act, rep)[0], y)
        first = first if first is not None else float(loss.detach())
        opt.zero_grad()
        loss.backward()
        opt.step()
    valid = y >= 0
    p = np.bincount(y[valid].numpy(), minlength=3) / int(valid.sum())
    constant = float(-(p[p > 0] * np.log(p[p > 0])).sum())
    assert float(loss.detach()) < 0.5 * first and float(loss.detach()) <= 1.05 * constant


# ----------------------------------------------------------------------------- training loop
TINY = {"model": {"channels": 8, "embed": 16, "hidden": 24},
        "optim": {"lr": 0.003, "weight_decay": 0.0, "batch": 4, "grad_clip": 1.0, "max_epochs": 3, "patience": 8,
                  "lr_patience": 3, "lr_factor": 0.5}}


@pytest.fixture(scope="module")
def tiny_data(tmp_path_factory):
    root = tmp_path_factory.mktemp("v5")
    D.build_set("val", root=root, limit=6, steps=40)
    return D.load_set("val", root=root)


@pytest.mark.parametrize("spec", [{"mode": "gru", "window": None}, {"mode": "gru", "window": 5}, {"mode": "two_frame", "window": None}])
def test_resumed_training_equals_uninterrupted_training(tiny_data, tmp_path, spec):
    a = train_run("m", 0, spec, TINY, tmp_path / "a", train=tiny_data, val=tiny_data)
    first = train_run("m", 0, spec, TINY, tmp_path / "b", train=tiny_data, val=tiny_data, stop_after=1)
    assert first["status"] == "budget" and first["epochs"] == 1
    b = train_run("m", 0, spec, TINY, tmp_path / "b", train=tiny_data, val=tiny_data)
    assert a["status"] == b["status"] == "done" and a["epochs"] == b["epochs"] == 3
    assert a["best_val_nll"] == b["best_val_nll"] and a["best_epoch"] == b["best_epoch"]
    wa = torch.load(tmp_path / "a" / "m_s0" / "last.pt", weights_only=False)
    wb = torch.load(tmp_path / "b" / "m_s0" / "last.pt", weights_only=False)
    assert all(torch.equal(wa["state"][k], wb["state"][k]) for k in wa["state"])
    assert [h["val_nll"] for h in wa["train_state"]["history"]] == [h["val_nll"] for h in wb["train_state"]["history"]]
    again = train_run("m", 0, spec, TINY, tmp_path / "b", train=tiny_data, val=tiny_data)      # a finished run is not retrained
    assert again["epochs"] == 3 and again["best_val_nll"] == b["best_val_nll"]
    model, ck = load_model(tmp_path / "a" / "m_s0" / "best.pt")
    assert ck["meta"]["manifest_sha256"] == D.sha256(D.MANIFEST) and ck["meta"]["seed"] == 0


def test_prediction_and_metrics_use_labels_only_for_scoring(tiny_data):
    torch.manual_seed(0)
    model = NBN(mode="gru", **TINY["model"])
    visible = {k: tiny_data[k] for k in ("view", "prev_action", "moved")}
    logp = predict(model, visible)                              # runs without any privileged field
    assert logp.shape == (*tiny_data["view"].shape[:2], 3) and np.allclose(np.exp(logp).sum(-1), 1.0, atol=1e-5)
    m = outcome_metrics(logp, tiny_data)
    assert 0 <= m["error_event_accuracy"] <= 1 and 0 <= m["false_alarm_rate"] <= 1 and m["n_error_events"] > 0
    perfect = np.full(logp.shape, -30.0)
    np.put_along_axis(perfect, np.maximum(tiny_data["outcome"], 0)[..., None].astype(np.int64), 0.0, axis=-1)
    mp = outcome_metrics(perfect, tiny_data)
    assert mp["accuracy"] == 1.0 and mp["error_event_accuracy"] == 1.0 and mp["false_alarm_rate"] == 0.0 and mp["nll"] < 1e-6
    nominal = np.full(logp.shape, -30.0)
    np.put_along_axis(nominal, np.maximum(tiny_data["nominal"], 0)[..., None].astype(np.int64), 0.0, axis=-1)
    assert outcome_metrics(nominal, tiny_data)["error_event_accuracy"] == 0.0     # "nothing ever goes wrong" misses every error
