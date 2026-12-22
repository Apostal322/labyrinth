import numpy as np
import pytest
import torch

from labyrinth.models.place_recognition import PlaceModel, count_parameters
from labyrinth.training.checkpoints import build_model, load_checkpoint, save_checkpoint

ARCH = {"width": 8, "feat_dim": 32, "emb_dim": 16}


@pytest.mark.parametrize("kind", ["cnn", "gru"])
def test_forward_shapes_and_normalised(kind):
    torch.manual_seed(0)
    m = PlaceModel(kind, window=4, **ARCH)
    if kind == "cnn":
        e = m.embed(torch.rand(5, 3, 28, 28))
    else:
        e = m.embed(torch.rand(5, 4, 3, 28, 28), torch.randint(0, 4, (5, 4)), torch.randint(0, 2, (5, 4)).float())
    assert e.shape == (5, 16)
    assert torch.allclose(e.norm(dim=1), torch.ones(5), atol=1e-5)
    p = torch.sigmoid(m.pair_logits(e, e.flip(0)))
    assert ((p >= 0) & (p <= 1)).all()


@pytest.mark.parametrize("kind", ["cnn", "gru"])
def test_backprop_updates_all_parameters(kind):
    torch.manual_seed(0)
    m = PlaceModel(kind, window=3, **ARCH)
    opt = torch.optim.SGD(m.parameters(), lr=0.1)
    before = [p.detach().clone() for p in m.parameters()]
    if kind == "cnn":
        ea, eb = m.embed(torch.rand(6, 3, 28, 28)), m.embed(torch.rand(6, 3, 28, 28))
    else:
        args = lambda: (torch.rand(6, 3, 3, 28, 28), torch.randint(0, 4, (6, 3)), torch.ones(6, 3))
        ea, eb = m.embed(*args()), m.embed(*args())
    loss = torch.nn.functional.binary_cross_entropy_with_logits(m.pair_logits(ea, eb), torch.tensor([1., 0.] * 3))
    assert torch.isfinite(loss)
    loss.backward()
    # The temporal model reuses the CNN's conv/FC features but not the CNN's own embedding head,
    # so exactly those parameters are unused (documented in docs/RESULTS.md).
    unused = {"encoder.visual.head.weight", "encoder.visual.head.bias"} if kind == "gru" else set()
    no_grad = {n for n, p in m.named_parameters() if p.grad is None}
    assert no_grad == unused
    for n, p in m.named_parameters():
        if n not in unused:
            assert torch.isfinite(p.grad).all()
    opt.step()
    changed = {n for (n, p), b in zip(m.named_parameters(), before) if not torch.equal(p, b)}
    assert changed == {n for n, _ in m.named_parameters()} - unused


def test_gru_uses_history():
    torch.manual_seed(0)
    m = PlaceModel("gru", window=4, **ARCH).eval()
    x = torch.rand(1, 4, 3, 28, 28)
    a, mv = torch.zeros(1, 4, dtype=torch.long), torch.ones(1, 4)
    x2 = x.clone()
    x2[:, 0] = torch.rand(3, 28, 28)  # change only the oldest frame
    assert not torch.allclose(m.embed(x, a, mv), m.embed(x2, a, mv))


def test_checkpoint_roundtrip_and_eval_determinism(tmp_path):
    torch.manual_seed(0)
    arch = {"kind": "gru", "window": 4, **ARCH}
    m = build_model(arch)
    cfg = {"model": {"kind": "gru", "window": 4, "encoder": ARCH}}
    save_checkpoint(tmp_path / "x.pt", m, None, config=cfg, epoch=1, step=10, val_metrics={"ap": 0.5},
                    dataset_version="v", seed=0, git_sha="abc", best_score=0.5)
    m2, meta = load_checkpoint(tmp_path / "x.pt")
    assert meta["epoch"] == 1 and meta["dataset_version"] == "v" and meta["model_arch"]["kind"] == "gru"
    x = torch.rand(2, 4, 3, 28, 28)
    a, mv = torch.zeros(2, 4, dtype=torch.long), torch.ones(2, 4)
    m.eval()
    with torch.no_grad():
        assert torch.allclose(m.embed(x, a, mv), m2.embed(x, a, mv))
        assert torch.equal(m2.embed(x, a, mv), m2.embed(x, a, mv))
    assert count_parameters(m2) == count_parameters(m)


def test_inference_does_not_change_parameters(tiny_dataset):
    from labyrinth.datasets.place_pairs import SplitData
    from labyrinth.models.inference import embed_split

    d = SplitData(tiny_dataset, "val")
    for kind in ("cnn", "gru"):
        m = PlaceModel(kind, window=4, **ARCH)
        before = {k: v.clone() for k, v in m.state_dict().items()}
        e1 = embed_split(m, d, traj_ids=np.array([0, 1]))
        e2 = embed_split(m, d, traj_ids=np.array([0, 1]))
        after = m.state_dict()
        assert all(torch.equal(before[k], after[k]) for k in before)
        ok = ~np.isnan(e1[:, 0])
        assert ok.sum() == d.traj_end[1] - d.traj_start[0]
        assert np.array_equal(e1[ok], e2[ok])


def test_gru_feature_path_matches_image_path(tiny_dataset):
    """embed_split's cached-feature path must equal the image path used in training."""
    from labyrinth.datasets.place_pairs import SplitData
    from labyrinth.models.inference import embed_split

    d = SplitData(tiny_dataset, "val")
    torch.manual_seed(1)
    m = PlaceModel("gru", window=4, **ARCH).eval()
    emb = embed_split(m, d, seed=5, traj_ids=np.array([0]))
    idx = np.arange(d.traj_start[0], d.traj_start[0] + 10)
    w = d.windows(idx, 4)
    x = torch.from_numpy(d.render_eval(w.reshape(-1), seed=5).reshape(*w.shape, 3, 28, 28))
    a, mv = d.window_proprio(w)
    with torch.no_grad():
        direct = m.embed(x, torch.from_numpy(a), torch.from_numpy(mv.astype(np.float32))).numpy()
    assert np.allclose(direct, emb[idx], atol=1e-5)
