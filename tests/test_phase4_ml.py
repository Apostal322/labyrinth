"""Phase IV learned components: frontier ranker, imitation data, online mapping, test-set isolation."""

import json
import os

import numpy as np
import pytest
import torch

from labyrinth import phase4
from labyrinth.environments.generator import generate_maze
from labyrinth.models.mapping import build_map
from labyrinth.navigation.agent import NavAgent
from labyrinth.navigation.env import NavEnv
from labyrinth.navigation.explore import MAX_CANDIDATES, N_FEATS, Nearest
from labyrinth.navigation.online_mapping import LoopClosureRelocalizer, OnlineTopoMapper, OraclePlaceScorer
from labyrinth.navigation.ranker import (ExitAwareTeacher, FrontierRanker, NeuralPolicy, pad_batch, ranking_loss,
                                         soft_target, teacher_costs)


# ------------------------------------------------------------------ ranker
def test_ranker_masks_invalid_candidates_and_handles_any_count():
    torch.manual_seed(0)
    m = FrontierRanker()
    for n in (1, 3, MAX_CANDIDATES):
        x = torch.zeros(2, MAX_CANDIDATES, N_FEATS)
        x[:, :n] = torch.rand(2, n, N_FEATS)
        mask = torch.zeros(2, MAX_CANDIDATES, dtype=torch.bool)
        mask[:, :n] = True
        s = m(x, mask)
        assert s.shape == (2, MAX_CANDIDATES)
        assert torch.isfinite(s[:, :n]).all() and torch.isinf(s[:, n:]).all()
        assert int(s.argmax(1).max()) < n                                 # an invalid slot is never selected
    # padding content must not influence the valid scores
    mask3 = torch.zeros_like(mask)
    mask3[:, :3] = True
    y = x.clone()
    y[:, 3:] = 123.0
    assert torch.allclose(m(x, mask3)[:, :3], m(y, mask3)[:, :3], atol=1e-5)


def test_ranker_gradients_checkpoint_and_eval_determinism(tmp_path):
    torch.manual_seed(0)
    m = FrontierRanker(feature_mask=[3, 4, 5])
    f = [np.random.default_rng(i).random((k, N_FEATS)).astype(np.float32) for i, k in enumerate((2, 5, 9))]
    t = [soft_target(np.arange(len(x), dtype=float)) for x in f]
    x, y, mask = pad_batch(f, t)
    assert np.allclose(y.sum(1).numpy(), 1.0) and mask.sum(1).tolist() == [2, 5, 9]
    loss = ranking_loss(m(x, mask), y, mask)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    assert m.phi[0].weight.grad[:, [3, 4, 5]].abs().sum() == 0             # masked features get no gradient
    phase4.save_ranker(m, tmp_path / "r.pt", {"note": "x"})
    m2, meta = phase4.load_ranker(tmp_path / "r.pt")
    assert meta["note"] == "x" and not m2.training
    with torch.no_grad():
        assert torch.equal(m2(x, mask), m2(x, mask))
        assert torch.allclose(m.eval()(x, mask), m2(x, mask))


def test_packed_batches_equal_padded_batches():
    rng = np.random.default_rng(3)
    recs = []
    for k in (1, 4, MAX_CANDIDATES, 2, 7):
        f = rng.random((k, N_FEATS)).astype(np.float32)
        recs.append({"feats": f, "cells": [(0, i) for i in range(k)], "target": soft_target(rng.random(k) * 9),
                     "teacher": int(rng.integers(k))})
    flat, tflat, idx, mask, teacher = phase4.pack(recs)
    for rows in ([0, 1, 2, 3, 4], [3, 1], [2]):
        x, y, m = pad_batch([recs[i]["feats"] for i in rows], [recs[i]["target"] for i in rows])
        assert np.array_equal(flat[idx[rows]], x.numpy()) and np.array_equal(tflat[idx[rows]], y.numpy())
        assert np.array_equal(mask[rows], m.numpy()) and teacher[rows].tolist() == [recs[i]["teacher"] for i in rows]


def test_soft_target_and_teacher_costs():
    p = soft_target(np.array([10.0, 12.0, 30.0]))
    assert np.isclose(p.sum(), 1.0) and p[0] > p[1] > p[2]
    env = NavEnv(generate_maze(15, "dfs", 7), seed=0)
    rec = []
    ref = [env]
    r = NavAgent(ExitAwareTeacher(ref), pose="oracle", recorder=rec).run(
        env, on_decision=lambda d, e: d.update(costs=teacher_costs(d["cells"], e)))
    assert r["success"] and all(np.isfinite(d["costs"]).all() and d["costs"].min() < 1e6 for d in rec)
    assert all(d["choice"] == int(np.argmin(d["costs"])) for d in rec)
    near = NavAgent(Nearest(), pose="oracle").run(NavEnv(generate_maze(15, "dfs", 7), seed=0))
    assert r["steps"] <= near["steps"]                                     # the exit-aware teacher is at least as fast


# ------------------------------------------------------------------ imitation pipeline (tiny, real)
@pytest.fixture()
def tiny_manifest(monkeypatch, tmp_path):
    def specs(off, n, test=False):
        return {"test": test, "mazes": [{"index": i, "generator": ["dfs", "prim", "loopy"][i % 3], "size": 9 if i % 2 else 15,
                                          "seed": off * 1000 + i, "landmark_density": 0.05, "theme": 0, "env_seed": off * 10 + i,
                                          "maze_hash": f"{off}-{i}"} for i in range(n)]}
    man = {"sets": {"train": specs(1, 10), "val": specs(2, 6), "test_id": specs(3, 4, True), "test_struct": specs(4, 3, True),
                    "test_large": specs(5, 3, True), "test_xl": specs(6, 2, True)}}
    monkeypatch.setattr(phase4, "_MAN", man)
    monkeypatch.setattr(phase4, "OUT", tmp_path / "phase4")
    return man


def test_collect_fit_and_closed_loop_rollout(tiny_manifest):
    ref = [None]
    D, rows = phase4.collect("train", ExitAwareTeacher(ref), ref, None)
    V, _ = phase4.collect("val", ExitAwareTeacher(ref), ref, None)
    assert len(rows) == 10 and all(r["success"] for r in rows)
    for d in D:                                                           # dataset integrity
        n = len(d["cells"])
        assert d["feats"].shape == (n, N_FEATS) and np.isclose(d["target"].sum(), 1.0) and 0 <= d["teacher"] < n
        assert set(d) >= {"feats", "cells", "choice", "target", "teacher", "maze", "t"}
    assert {d["maze"] for d in D} <= set(range(10))
    model, m = phase4.fit_ranker(D, V, seed=0, epochs=8)
    assert 0 <= m["val_top1"] <= 1 and np.isfinite(m["val_loss"]) and m["history"][-1]["train_loss"] < m["history"][0]["train_loss"]
    before = {k: v.clone() for k, v in model.state_dict().items()}
    out = phase4.rollout("val", "nse", NavAgent(NeuralPolicy(model), pose="vo"))
    assert len(out) == 6 and all(set(("success", "steps_norm", "path_eff")) <= set(r) for r in out)
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())   # rollouts never train
    # DAgger step: the student drives, the teacher labels the states it reaches
    D2, _ = phase4.collect("train", NeuralPolicy(model), ref, None)
    assert D2 and all(np.isclose(d["target"].sum(), 1.0) for d in D2)
    s = phase4.summarize(__import__("pandas").DataFrame(out))
    assert {"steps_norm", "succ@1", "succ@8"} <= set(s.columns)


def test_matched_expert_labels_need_no_privileged_information(tiny_manifest):
    ref = [None]
    D, _ = phase4.collect("train", Nearest(), ref, None, limit=4, expert=Nearest())
    assert D and all(d["teacher"] == d["choice"] == 0 and d["target"][0] == 1.0 for d in D)
    torch.manual_seed(0)
    student = NeuralPolicy(FrontierRanker())                              # untrained: it will deviate from the expert
    D2, _ = phase4.collect("train", student, ref, None, limit=4, expert=Nearest())
    assert D2 and all(d["teacher"] == 0 and np.isclose(d["target"].sum(), 1.0) for d in D2)
    assert any(d["choice"] != 0 for d in D2)                              # student-driven states, expert labels


def test_registered_config_is_consistent():
    assert set(phase4.TAGS) == {"nse", "nse_im", "nse_m30", "nse_m0", "nse_nostart"}
    assert all(t["teacher"] in ("privileged", "matched") for t in phase4.TAGS.values())
    assert phase4.TAGS["nse_im"]["teacher"] == "matched" and phase4.TAGS["nse"]["memory"] is None
    assert [s for s, v in phase4.SETS.items() if v.get("test")] == ["test_id", "test_struct", "test_large", "test_xl"]
    offsets = [v["offset"] for v in phase4.SETS.values()]
    assert len(set(offsets)) == len(offsets)                              # separate seed ranges per set


def test_test_sets_are_guarded(tiny_manifest):
    old = os.environ.pop("LABYRINTH_NAV_TEST", None)
    try:
        with pytest.raises(PermissionError):
            phase4.maze_set("test_id")
        os.environ["LABYRINTH_NAV_TEST"] = "1"
        assert len(phase4.maze_set("test_id")) == 4
    finally:
        os.environ.pop("LABYRINTH_NAV_TEST", None)
        if old is not None:
            os.environ["LABYRINTH_NAV_TEST"] = old


def test_full_pipeline_on_a_tiny_manifest(tiny_manifest, monkeypatch, tmp_path):
    """Gate A -> baselines -> BC + DAgger for every model -> freeze -> frozen test (once, resumable) -> report."""
    from argparse import Namespace

    monkeypatch.setattr(phase4, "MAPPINGS", ("dr", "vo", "true_pose(priv)"))       # no Phase III artifacts needed
    monkeypatch.setattr(phase4, "FULL_SYSTEM_MAPPINGS", ())
    monkeypatch.setattr(phase4, "UTILITY_GRID", [(0.0, 0.0, 0.0), (0.5, 0.5, 0.0)])
    monkeypatch.setattr(phase4, "TRAIN", {**phase4.TRAIN, "seeds": [0], "epochs": 3})
    monkeypatch.setattr(phase4, "TEST_SLIPS", (phase4.SLIP,))
    monkeypatch.setattr(phase4, "FIG", tmp_path / "fig.png")
    monkeypatch.delenv("LABYRINTH_NAV_TEST", raising=False)
    out = phase4.OUT

    phase4.cmd_mapping(Namespace(set="val", seeds=[0], slips=[phase4.SLIP]))
    gate = json.loads((out / "mapping" / "gate_a.json").read_text())
    assert gate["selected_pose"] in ("dr", "vo") and "true_pose(priv)" not in gate["val_steps_norm"]   # never privileged
    phase4.cmd_baselines(None)
    sel = json.loads((out / "baselines" / "selection.json").read_text())
    assert sel["strongest_handcrafted"] in ("nearest", "dfs", "utility_tuned") and sel["primary_budget"] in phase4.BETAS
    phase4.cmd_train(Namespace(tags=list(phase4.TAGS), seeds=[0], rounds=1, limit=None))
    log = phase4.train_log()
    assert set(log.tag) == set(phase4.TAGS) and set(log["round"]) == {0, 1}
    assert (log[log["round"] == 1].n_labels.to_numpy() > log[log["round"] == 0].n_labels.to_numpy()).all()   # aggregation
    phase4.cmd_freeze(None)
    fr = json.loads((out / "frozen.json").read_text())
    assert fr["final_nse"] in ("nse", "nse_im") and all(v == {"0": 1} for v in fr["nse"].values())    # DAgger round >= 1

    with pytest.raises(SystemExit):                                               # test sets stay closed without the flag
        phase4.cmd_test(Namespace(resume=False))
    monkeypatch.setenv("LABYRINTH_NAV_TEST", "1")
    phase4.cmd_test(Namespace(resume=False))
    pol = __import__("pandas").read_csv(out / "test" / "policy.csv")
    assert set(pol.set) == set(phase4.TEST_SETS) and {"nse", "nse_bc", "nse_im", "teacher(priv)", "random_walk"} <= set(pol.method)
    assert not pol.duplicated(["set", "slip", "method", "seed", "index"]).any()
    with pytest.raises(SystemExit):                                               # the frozen evaluation runs once
        phase4.cmd_test(Namespace(resume=False))
    (out / "test" / "done.json").unlink()                                         # simulate an interruption
    with pytest.raises(SystemExit):
        phase4.cmd_test(Namespace(resume=False))
    phase4.cmd_test(Namespace(resume=True))                                       # resume keeps finished groups
    pol2 = __import__("pandas").read_csv(out / "test" / "policy.csv")
    assert len(pol2) == len(pol) and np.allclose(pol2.steps, pol.steps)

    phase4.cmd_report(None)
    res = json.loads((out / "test" / "analysis.json").read_text())
    assert res["H2"]["verdict"] in ("supported", "inconclusive", "negative", "trade-off")
    assert set(res["H4"]["by_set"]) == set(phase4.TEST_SETS[1:]) and "supported" in res["H3"]
    assert res["H2"]["n_mazes"] == 4 and (tmp_path / "fig.png").exists()


def test_manifest_sets_are_disjoint():
    if not phase4.MANIFEST.exists():
        pytest.skip("manifest not built")
    man = json.loads(phase4.MANIFEST.read_text())
    seen: dict[str, str] = {}
    for name, s in man["sets"].items():
        for mz in s["mazes"]:
            assert mz["maze_hash"] not in seen, f"{name} shares a maze with {seen.get(mz['maze_hash'])}"
            seen[mz["maze_hash"]] = name
    assert all(s["test"] == name.startswith("test") for name, s in man["sets"].items())


# ------------------------------------------------------------------ online mapping
def test_online_mapper_equals_offline_mapper():
    rng = np.random.default_rng(0)
    for trial in range(5):
        T = 80
        sim = rng.random((T, T))
        moved = rng.random(T) < 0.6
        moved[0] = False
        ref = build_map(sim, moved, 0.85, margin=0.03, max_degree=4)
        om = OnlineTopoMapper(0.85, 0.03, 4)
        for t in range(1, T):
            if not moved[t]:
                om.stay(t)
            else:
                accept, node, _ = om.propose(sim[t, :t])
                om.commit(t, accept, node)
        assert om.frame_node == ref.frame_node.tolist() and om.conflicts == ref.n_conflicts


def test_incremental_reliability_matches_batch():
    from labyrinth.models.motion_prior import ReliabilityEstimator
    from labyrinth.navigation.online_mapping import FusionScorer, _Track

    rng = np.random.default_rng(1)
    est = ReliabilityEstimator(8.0, -4.0, 0.25, prior_scale=0.03)
    fs = object.__new__(FusionScorer)
    fs.ctx = type("C", (), {"est": est})()
    T = 300
    fs.track, fs.E, fs.p_hat = _Track(T + 1), [], [0.0]
    fs._logpost, fs._last_at = np.zeros(len(est.grid)), {int((1 << 14) * (1 << 15) + (1 << 14)): 0}
    with np.errstate(divide="ignore"):
        fs._log1mp = np.log1p(-est.grid)
    e = rng.normal(size=(T + 1, 6))
    e /= np.linalg.norm(e, axis=1, keepdims=True)
    fs.E.append(e[0])
    moved = [False]
    for t in range(1, T + 1):
        a = int(rng.integers(0, 3))
        mv = a == 0 and rng.random() < 0.8
        fs.track.push(a, mv)
        moved.append(mv)
        fs.E.append(e[t])
        fs._update_reliability(t, mv)
    tr = fs.track
    batch, _ = est.estimate(tr.dr[:T + 1, :2], tr.turns_cum[:T + 1], np.array(moved), e)
    assert np.allclose(batch[1:], fs.p_hat[1:], atol=1e-9)


def test_closure_relocalization_repairs_dead_reckoning():
    """With (privileged) perfect place recognition, loop closures correct the pose after silent slips."""
    plain, fixed = [], []
    for s in range(6):
        m = generate_maze(15, ["loopy", "prim"][s % 2], 300 + s)
        plain.append(NavAgent(Nearest(), pose="dr").run(NavEnv(m, turn_slip=0.1, seed=s)))
        ref = [NavEnv(m, turn_slip=0.1, seed=s)]
        rl = LoopClosureRelocalizer(OraclePlaceScorer(ref), threshold=0.0)
        fixed.append(NavAgent(Nearest(), pose="dr", relocalizer=rl).run(ref[0]))
        assert rl.closures > 0
    assert np.mean([r["heading_err_frac"] for r in fixed]) < np.mean([r["heading_err_frac"] for r in plain])
    assert np.mean([r["map_acc"] for r in fixed]) > np.mean([r["map_acc"] for r in plain])


def test_verification_rejects_inconsistent_closures():
    class WrongPlace(OraclePlaceScorer):
        """Claims every earlier frame is the current place (always-wrong loop closures)."""
        def score_row(self):
            return np.full(len(self.cells) - 1, 10.0)

    m = generate_maze(15, "dfs", 400)
    res = {}
    for verify in (None, 0.9):
        ref = [NavEnv(m, seed=0)]
        rl = LoopClosureRelocalizer(WrongPlace(ref), threshold=0.0, verify=verify)
        res[verify] = (NavAgent(Nearest(), pose="dr", relocalizer=rl).run(ref[0]), rl)
    plain, checked = res[None], res[0.9]
    assert checked[1].rejected > 0 and checked[1].pose_changes < plain[1].pose_changes
    # Unverified wrong closures collapse the map: the agent never leaves the start area and times out.
    # (Its map accuracy is computed over a handful of cells, so coverage and success are the meaningful outcomes.)
    assert not plain[0]["success"] and plain[0]["coverage"] < 0.2
    assert checked[0]["success"] and checked[0]["coverage"] > plain[0]["coverage"]
    assert checked[0]["steps"] < plain[0]["steps"]
