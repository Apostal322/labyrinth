"""Phase III: RANF heads, length-aware training + resume, risk-aware (confirm) loop closure."""

import numpy as np
import pytest
import torch

from labyrinth.models.mapping import build_map, evaluate_map
from labyrinth.models.ranf import N_ANA, N_MOT, RANF
from labyrinth.training.train_ranf import RanfTensors, length_aware_weights, load_ranf, train_ranf


def _x(n=6, emb=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    return (torch.rand(n, 2 * emb, generator=g), torch.rand(n, N_MOT, generator=g), torch.rand(n, N_ANA, generator=g),
            torch.randn(n, generator=g) * 3)


@pytest.mark.parametrize("variant", ["A1", "A2", "A3", "A4"])
def test_ranf_forward_and_gradients(variant):
    torch.manual_seed(0)
    m = RANF(variant, emb_dim=8)
    vis, mot, ana, base = _x()
    out = m(vis, mot, ana, base)
    assert out.shape == (6,) and torch.isfinite(out).all()
    if variant in ("A3", "A4"):  # residual models start exactly at the analytic model
        assert torch.allclose(out, base)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(out, torch.tensor([1., 0.] * 3))
    loss.backward()
    grads = [p.grad for p in m.parameters() if p.requires_grad]
    assert any(g is not None and g.abs().sum() > 0 for g in grads)


def test_gated_residual_is_bounded():
    torch.manual_seed(1)
    m = RANF("A4", emb_dim=8, bound=2.0)
    with torch.no_grad():
        for p in m.parameters():
            p.add_(torch.randn_like(p) * 5)
    vis, mot, ana, base = _x(200, seed=3)
    out = m(vis, mot, ana, base)
    assert (out - base).abs().max() <= 2.0 + 1e-5


def test_length_aware_weights_balance_gap_bins():
    dt = np.r_[np.full(900, 30), np.full(100, 800)].astype(float)
    y = np.r_[np.ones(450), np.zeros(450), np.ones(50), np.zeros(50)].astype(np.float32)
    w = length_aware_weights(dt, y)
    assert np.isclose(w.mean(), 1.0)
    assert np.isclose(w[(dt == 30) & (y == 1)].sum(), w[(dt == 800) & (y == 1)].sum())


def _tensors(n=800, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.3).astype(np.float32)
    vis = rng.normal(size=(n, 16)).astype(np.float32)
    vis[:, 0] += 2 * y
    return RanfTensors(vis, rng.normal(size=(n, N_MOT)).astype(np.float32), rng.normal(size=(n, N_ANA)).astype(np.float32),
                       (2 * y - 1 + rng.normal(size=n)).astype(np.float32), y, rng.integers(1, 900, n).astype(np.float32))


def test_train_ranf_resume_is_exact(tmp_path):
    tr, va = _tensors(800, 0), _tensors(300, 1)
    train_ranf(tr, va, tmp_path / "full", variant="A4", seed=2, max_epochs=4, patience=99, batch=64)
    train_ranf(tr, va, tmp_path / "part", variant="A4", seed=2, max_epochs=2, patience=99, batch=64)
    _, s = train_ranf(tr, va, tmp_path / "part", variant="A4", seed=2, max_epochs=4, patience=99, batch=64, resume=True)
    a = torch.load(tmp_path / "full" / "last.pt", weights_only=False)
    b = torch.load(tmp_path / "part" / "last.pt", weights_only=False)
    assert a["step"] == b["step"] == 4 * int(np.ceil(800 / 64))
    assert all(torch.allclose(a["model_state"][k], b["model_state"][k]) for k in a["model_state"])
    with pytest.raises(ValueError):
        train_ranf(tr, va, tmp_path / "part", variant="A3", seed=2, max_epochs=5, resume=True)
    m = load_ranf(tmp_path / "full" / "best.pt")
    assert not m.training and m.variant == "A4"


def _corridor_revisit():
    # walk A B C D, back C B, then a frame E that looks like B but is a different, far cell
    cells = np.array([(1, 1), (1, 2), (1, 3), (1, 4), (1, 3), (1, 2), (5, 5), (5, 6)])
    keys = cells[:, 0] * 1000 + cells[:, 1]
    sim = (keys[:, None] == keys[None, :]).astype(float)
    moved = np.ones(len(cells), bool)
    moved[0] = False
    return cells, sim, moved


def test_confirm_commits_consistent_closures():
    cells, sim, moved = _corridor_revisit()
    a = evaluate_map(build_map(sim, moved, 0.5, confirm=True), cells)
    b = evaluate_map(build_map(sim, moved, 0.5, confirm=False), cells)
    assert a["correct_closures"] == b["correct_closures"] == 2 and a["incorrect_merges"] == 0
    assert a["pair_f1"] == b["pair_f1"] == 1.0


def test_confirm_rejects_contradicted_closure():
    cells, sim, moved = _corridor_revisit()
    sim[6, 3] = 0.95                   # far cell (5,5) looks like D (1,4): a false closure (agent is at B)
    sim[7, 0] = 0.95                   # next step (5,6) confidently matches A, which is not adjacent to D
    plain = evaluate_map(build_map(sim, moved, 0.5, margin=0.0), cells)
    risk = build_map(sim, moved, 0.5, margin=0.0, confirm=True)
    m = evaluate_map(risk, cells)
    assert plain["incorrect_merges"] >= 1
    assert risk.n_conflicts >= 1 and m["incorrect_merges"] < plain["incorrect_merges"]


def test_confirm_off_is_phase2_behaviour():
    rng = np.random.default_rng(0)
    T = 60
    sim = rng.random((T, T))
    moved = rng.random(T) < 0.6
    moved[0] = False
    a = build_map(sim, moved, 0.8, margin=0.05, max_degree=4)
    b = build_map(sim, moved, 0.8, margin=0.05, max_degree=4, confirm=False)
    assert np.array_equal(a.frame_node, b.frame_node) and a.edges == b.edges
