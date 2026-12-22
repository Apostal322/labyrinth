"""Phase II: fusion scorers, NSFN training/resume, mapper safeguards, calibration, end to end."""

import numpy as np
import pytest
import torch

from labyrinth.evaluation import calibration as cal
from labyrinth.models.mapping import build_map, evaluate_map
from labyrinth.models.neural_fusion import NSFN
from labyrinth.training.train_fusion import PairTensors, load_nsfn, train_nsfn


# ------------------------------------------------------------------ NSFN
@pytest.mark.parametrize("vis,mot", [(True, True), (True, False), (False, True)])
def test_nsfn_forward_and_gradients(vis, mot):
    torch.manual_seed(0)
    m = NSFN(emb_dim=8, use_visual=vis, use_motion=mot)
    out = m(torch.rand(5, 16), torch.rand(5, 11))
    assert out.shape == (5,)
    out.sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    with pytest.raises(ValueError):
        NSFN(use_visual=False, use_motion=False)


def _synthetic(n=600, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.3).astype(np.float32)
    vis = rng.normal(size=(n, 16)).astype(np.float32)
    vis[:, 0] += 2 * y
    mot = rng.normal(size=(n, 11)).astype(np.float32)
    mot[:, 3] = (y * (rng.random(n) < 0.5)).astype(np.float32)
    return PairTensors(vis, mot, y)


def test_nsfn_learns_and_resume_is_exact(tmp_path):
    tr, va = _synthetic(800, 0), _synthetic(300, 1)
    cfg = {"emb_dim": 8}
    full, s_full = train_nsfn(tr, va, tmp_path / "full", seed=3, model_cfg=cfg, max_epochs=4, patience=99, batch=64)
    assert s_full["best_val_ap"] > 0.6
    # interrupted after 2 epochs, then resumed to 4: identical weights and step count
    train_nsfn(tr, va, tmp_path / "part", seed=3, model_cfg=cfg, max_epochs=2, patience=99, batch=64)
    part, s_part = train_nsfn(tr, va, tmp_path / "part", seed=3, model_cfg=cfg, max_epochs=4, patience=99, batch=64,
                              resume=True)
    ck_full = torch.load(tmp_path / "full" / "last.pt", weights_only=False)
    ck_part = torch.load(tmp_path / "part" / "last.pt", weights_only=False)
    assert ck_full["step"] == ck_part["step"] == 4 * int(np.ceil(800 / 64))
    for k in ck_full["model_state"]:
        assert torch.allclose(ck_full["model_state"][k], ck_part["model_state"][k])
    assert ck_part["seed"] == 3
    with pytest.raises(ValueError):
        train_nsfn(tr, va, tmp_path / "part", seed=4, model_cfg=cfg, max_epochs=5, resume=True)
    m = load_nsfn(tmp_path / "full" / "best.pt")
    assert not m.training


@pytest.mark.gpu
def test_phase1_trainer_resume_on_cuda(tiny_dataset, tmp_path):
    """Regression for the Phase I CUDA resume bugs (RNG state device, run identity)."""
    import yaml

    from labyrinth.training.trainer import train
    cfg = {"name": "g", "seed": 5, "data": {"root": str(tiny_dataset.parent), "name": tiny_dataset.name},
           "model": {"kind": "gru", "window": 4, "encoder": {"width": 8, "feat_dim": 32, "emb_dim": 16, "hidden": 16}},
           "training": {"device": "cuda", "batch_pairs": 8, "steps_per_epoch": 3, "max_epochs": 1, "max_minutes": 2,
                        "patience": 5, "lr": 1e-3, "grad_clip": 1.0, "val_pairs": 100}}
    run = train(cfg, experiments_dir=tmp_path)
    c2 = dict(cfg, seed=0, training=dict(cfg["training"], max_epochs=2))
    train(c2, resume=str(run / "last.pt"), experiments_dir=tmp_path)
    assert yaml.safe_load((run / "config.yaml").read_text())["seed"] == 5
    assert torch.load(run / "last.pt", weights_only=False)["step"] == 6


# ------------------------------------------------------------------ scorers
class _FD:
    """Minimal stand-in exposing what the odometry scorers use."""
    def __init__(self, l1, n):
        self._l1, self._n = np.asarray(l1), np.asarray(n)

    def odometry_terms(self, c, q):
        return self._l1, self._n


class _Emb:
    def __init__(self, E):
        self.E, self.name = E, "x"

    def get(self, fd):
        return self.E


def test_gated_and_probabilistic_respect_exact_odometry():
    from labyrinth.evaluation.fusion_scorers import Gated, Probabilistic

    E = np.eye(4, dtype=np.float32)
    c, q = np.array([0, 0, 0, 0]), np.array([0, 1, 0, 1])   # cos = 1, 0, 1, 0
    fd = _FD(l1=[0, 0, 3, 3], n=[0, 0, 0, 2])
    g = Gated(_Emb(E), r=2.0).pair_scores(fd, c, q)
    assert g[0] == g[1] == 10.0                     # no turns + zero displacement -> certain match
    assert g[2] == -np.inf                          # no turns + displacement -> impossible
    assert g[3] == -np.inf                          # turns, outside the gate
    p = Probabilistic(_Emb(E), a=1.0, b=0.0, p_hat=0.1, eps=0.01).pair_scores(fd, c, q)
    assert p[2] == -np.inf and np.isfinite(p[3])
    assert p[0] > 1.0 + np.log(1 / 0.01) - 1e-3       # strong evidence when odometry is exact and agrees


# ------------------------------------------------------------------ mapper safeguards
def test_degree_constraint_rejects_impossible_merges():
    # a hub cell (5,5) with all 4 neighbours visited, then the agent walks east to (5,8), which
    # looks exactly like the hub: merging would give the hub a 5th neighbour -> impossible on a grid
    cells = np.array([(5, 5), (4, 5), (5, 5), (6, 5), (5, 5), (5, 4), (5, 5), (5, 6), (5, 5),
                      (5, 6), (5, 7), (5, 8)])
    T = len(cells)
    moved = np.ones(T, dtype=bool); moved[0] = False
    keys = cells[:, 0] * 1000 + cells[:, 1]
    sim = (keys[:, None] == keys[None, :]).astype(float)
    sim[11, [0, 2, 4, 6, 8]] = 0.99
    res = build_map(sim, moved, threshold=0.5, max_degree=4)
    assert res.n_conflicts == 1 and res.event_decision[-1] == 0
    m = evaluate_map(res, cells)
    assert m["incorrect_merges"] == 0 and m["n_conflicts"] == 1
    res2 = build_map(sim, moved, threshold=0.5)  # Phase I behaviour: no degree check -> wrong merge
    assert evaluate_map(res2, cells)["incorrect_merges"] == 1


def test_collapse_flag_and_fragmentation():
    cells = np.array([(1, c) for c in range(1, 9)] + [(1, c) for c in range(8, 0, -1)])
    moved = np.r_[False, np.ones(15, dtype=bool)]
    moved[8] = False
    m = evaluate_map(build_map(np.ones((16, 16)), moved, threshold=0.5), cells)
    assert m["collapsed"]
    m = evaluate_map(build_map(np.zeros((16, 16)), moved, threshold=0.5), cells)
    assert not m["collapsed"] and m["fragmentation"] > 0.8


# ------------------------------------------------------------------ calibration metrics
def test_calibration_metrics():
    rng = np.random.default_rng(0)
    p = rng.random(20000)
    y = (rng.random(20000) < p).astype(float)
    assert cal.ece(p, y) < 0.02
    assert cal.ece(np.clip(p * 0.3, 0, 1), y) > 0.2
    assert cal.brier(y, y) == 0.0
    r = cal.reliability(p, y, 10)
    assert len(r["confidence"]) == 10 and r["count"].sum() == 20000


# ------------------------------------------------------------------ end to end
def test_fusion_end_to_end(tiny_dataset, tmp_path):
    """tiny v2 -> baselines + NSFN -> val-calibrated mapper -> test metrics."""
    from labyrinth.datasets.noisy_trajectories import build_v2
    from labyrinth.datasets.revisit_sampling import FusionData
    from labyrinth.evaluation import fusion_scorers as fs
    from labyrinth.evaluation.fusion_benchmark import (aggregate, bench_pairs, calibrate_mapper, matrices, pair_eval,
                                                        recall_at_k, reference_maps, run_maps, threshold_from_val)
    from labyrinth.training.train_fusion import pair_tensors

    root = build_v2({"name": "e2e_v2", "base": tiny_dataset.name, "seed": 2, "derived": {
        "train_p05": {"base_split": "train", "turn_slip": 0.05}, "val_p05": {"base_split": "val", "turn_slip": 0.05},
        "test_id_p05": {"base_split": "test_id", "turn_slip": 0.05}}}, tiny_dataset.parent)
    fs.CACHE = tmp_path / "cache"
    tr, va, te = (FusionData(root, s) for s in ("train_p05", "val_p05", "test_id_p05"))
    emb = fs.Embeddings("ring_dft", None, ring_train_root=str(tiny_dataset))
    tp = [tr.sample_pairs(np.random.default_rng(k), "mixed") for k in range(2)]
    vp = bench_pairs(va)
    model, summ = train_nsfn(pair_tensors(emb, [tr, tr], tp), pair_tensors(emb, [va], [vp]), tmp_path / "nsfn",
                             seed=0, model_cfg={"emb_dim": emb.get(tr).shape[1]}, max_epochs=3)
    scorers = [fs.VisualCos(emb), fs.Gated(emb, r=2), fs.Probabilistic(emb), fs.LinearFusion(emb).fit([tr, tr], tp),
               fs.NSFNScorer(emb, model)]
    testp = bench_pairs(te)
    for sc in scorers:
        thr = threshold_from_val(sc.pair_scores(va, vp.c, vp.q), vp.label)
        pm = pair_eval(sc.pair_scores(te, testp.c, testp.q), testp, thr, sc.probabilistic)
        assert 0 <= pm["auroc"] <= 1
        calib = calibrate_mapper(matrices(sc, va), va)
        assert calib["rule"] in ("precision>=0.9", "max_pair_f1")
        mats = matrices(sc, te)
        agg = aggregate(run_maps(mats, te, calib["tau"], calib["margin"], calib["delta"]))
        assert 0 <= agg["collapse_freq"] <= 1 and agg["n_mazes"] == te.d.n_traj
        assert np.isfinite(recall_at_k(mats, te)["n_queries"])
    b0 = aggregate(reference_maps(te, "B0"))
    assert b0["pair_f1"] == 1.0 and b0["incorrect_merges"] == 0
