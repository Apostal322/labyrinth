"""Phase III end to end on a tiny dataset: noise splits -> reliability tracks -> B6 / RANF scorers
-> dev calibration -> plain and risk-aware mapping -> metrics; protected guard; CPU inference."""

import os

import numpy as np
import pytest


class _StubEmb:
    """Deterministic, place-aware stand-in for a frozen encoder (keeps the test fast and self-contained)."""

    name = "stub"

    def __init__(self, dim=16):
        self.dim = dim

    def get(self, fd):
        rng = np.random.default_rng(0)
        pos = fd.d.positions()
        key = fd.d.traj_id * 10_000 + pos[:, 0] * 100 + pos[:, 1]
        _, inv = np.unique(key, return_inverse=True)
        base = rng.normal(size=(inv.max() + 1, self.dim))
        E = base[inv] + 0.8 * rng.normal(size=(len(inv), self.dim))  # noisy, not an oracle
        return (E / np.linalg.norm(E, axis=1, keepdims=True)).astype(np.float32)


@pytest.fixture(scope="module")
def tiny_v3(tiny_dataset):
    from labyrinth.datasets.noisy_trajectories import build_v2

    root = build_v2({"name": "tiny_v3", "base": tiny_dataset.name, "seed": 5, "derived": {
        "train_p05": {"base_split": "train", "turn_slip": 0.05},
        "dev_p05": {"base_split": "val", "turn_slip": 0.05},
        "pt_x": {"base_split": "test_id", "turn_slip": 0.05}}}, tiny_dataset.parent)
    (root / "pt_x" / "PROTECTED").write_text("x")
    return root


def _ctx(monkeypatch, tmp_path):
    from labyrinth import phase3
    from labyrinth.models.motion_prior import ReliabilityEstimator

    monkeypatch.setattr(phase3, "OUT", tmp_path / "phase3")
    ctx = object.__new__(phase3.Ctx)
    ctx.seed, ctx.kind, ctx.tag = 0, "stub", "stub_s0"
    ctx.emb = _StubEmb()
    ctx.a, ctx.b, ctx.pos_frac = 8.0, -4.0, 0.25
    ctx.est = ReliabilityEstimator(ctx.a, ctx.b, ctx.pos_frac, prior_scale=0.03)
    return ctx


def test_phase3_pipeline_end_to_end(tiny_v3, monkeypatch, tmp_path):
    import torch

    from labyrinth import phase3
    from labyrinth.datasets.revisit_sampling import FusionData
    from labyrinth.evaluation.fusion_benchmark import aggregate, bench_pairs, calibrate_mapper, run_maps
    from labyrinth.training.train_ranf import RanfTensors, train_ranf

    ctx = _ctx(monkeypatch, tmp_path)
    tr, dev = FusionData(tiny_v3, "train_p05"), FusionData(tiny_v3, "dev_p05")
    # reliability tracks: causal, finite, in [0, 0.3]; K and F settings behave as declared
    pe = ctx.ptrack(dev, "E")
    assert pe.shape == (dev.d.n,) and np.all((pe >= 0) & (pe <= 0.3))
    assert np.allclose(ctx.ptrack(dev, "F"), 0.05)
    # training tensors from agent-visible inputs only
    p = tr.sample_pairs(np.random.default_rng(0), "mixed")
    x = ctx.inputs(tr, p.c, p.q, ctx.ptrack(tr, "E"))
    assert x["vis"].shape[1] == 32 and x["mot"].shape[1] == 12 and x["ana"].shape[1] == 4
    assert np.all(np.isfinite(x["base"]))
    data = RanfTensors(x["vis"], x["mot"], x["ana"], x["base"], p.label.astype(np.float32), x["dt"])
    vp = bench_pairs(dev)
    xv = ctx.inputs(dev, vp.c, vp.q, pe)
    val = RanfTensors(xv["vis"], xv["mot"], xv["ana"], xv["base"], vp.label.astype(np.float32), xv["dt"])
    model, s = train_ranf(data, val, tmp_path / "a3", variant="A3", seed=0, max_epochs=3)
    assert s["n_params"] > 0
    for sc in (phase3.P3Scorer("B6", ctx), phase3.P3Scorer("B5", ctx), phase3.P3Scorer("A3", ctx, model)):
        mats = [sc.matrix(dev, t, pe) for t in range(dev.d.n_traj)]
        # matrices are causal: only arrival rows, only earlier columns
        for M in mats:
            assert np.all(np.isneginf(np.triu(M)[np.triu_indices(len(M))]))
        cal = calibrate_mapper(mats, dev)
        for confirm in (False, True):
            agg = aggregate(run_maps(mats, dev, cal["tau"], cal["margin"], cal["delta"], confirm=confirm))
            assert 0 <= agg["collapse_freq"] <= 1 and agg["n_mazes"] == dev.d.n_traj
    # CPU inference only (model on CPU, no CUDA needed)
    assert next(model.parameters()).device == torch.device("cpu")


def test_protected_split_blocked_in_pipeline(tiny_v3):
    from labyrinth.datasets.revisit_sampling import FusionData

    old = os.environ.pop("LABYRINTH_PROTECTED_EVAL", None)
    try:
        with pytest.raises(PermissionError):
            FusionData(tiny_v3, "pt_x")
    finally:
        if old is not None:
            os.environ["LABYRINTH_PROTECTED_EVAL"] = old


@pytest.mark.gpu
def test_ranf_cuda_forward_matches_cpu():
    import torch

    from labyrinth.models.ranf import N_ANA, N_MOT, RANF
    torch.manual_seed(0)
    m = RANF("A4", emb_dim=8)
    x = (torch.rand(5, 16), torch.rand(5, N_MOT), torch.rand(5, N_ANA), torch.randn(5))
    cpu = m(*x)
    gpu = m.cuda()(*(t.cuda() for t in x)).cpu()
    assert torch.allclose(cpu, gpu, atol=1e-5)
