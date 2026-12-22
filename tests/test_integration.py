"""End-to-end: dataset -> train (real optimizer steps) -> checkpoint -> resume -> benchmark -> map -> replay."""

import json

import numpy as np
import pandas as pd


def test_end_to_end(tiny_dataset, tmp_path):
    from labyrinth.evaluation.benchmark import run_benchmark
    from labyrinth.evaluation.mapping_benchmark import run_mapping_benchmark
    from labyrinth.training.trainer import train

    cfg = {
        "name": "it", "seed": 0,
        "data": {"root": str(tiny_dataset.parent), "name": tiny_dataset.name},
        "model": {"kind": "cnn", "window": 1, "encoder": {"width": 8, "feat_dim": 32, "emb_dim": 16}},
        "training": {"device": "cpu", "batch_pairs": 32, "steps_per_epoch": 15, "max_epochs": 2, "max_minutes": 2,
                     "patience": 5, "lr": 1e-3, "grad_clip": 1.0, "val_pairs": 300},
    }
    exp = tmp_path / "experiments"
    run = train(cfg, experiments_dir=exp)
    assert (run / "best.pt").exists() and (run / "last.pt").exists() and (run / "config.yaml").exists()
    lines = [json.loads(x) for x in (run / "metrics.jsonl").read_text().splitlines()]
    assert len(lines) == 2 and all(np.isfinite(r["train_loss"]) for r in lines)
    assert pd.read_csv(exp / "ledger.csv").shape[0] == 1

    # resume continues from the saved epoch/step
    import yaml
    c2 = yaml.safe_load((run / "config.yaml").read_text())
    c2["training"]["max_epochs"] = 3
    c2["seed"] = 99  # a resumed run must keep its own identity, only the budget may change
    train(c2, resume=str(run / "last.pt"), experiments_dir=exp)
    lines = [json.loads(x) for x in (run / "metrics.jsonl").read_text().splitlines()]
    assert [r["epoch"] for r in lines] == [0, 1, 2] and lines[-1]["step"] == 45
    assert yaml.safe_load((run / "config.yaml").read_text())["seed"] == 0
    assert pd.read_csv(exp / "ledger.csv")["seed"].tolist() == [0, 0]

    out = run_benchmark(tiny_dataset, [str(run / "best.pt")], out_root=exp, splits=("test_id", "test_appearance"),
                        n_pairs=300, n_boot=20)
    pm = pd.read_csv(out / "pair_metrics.csv")
    assert {"cnn_s0", "raw_pixel", "ring_dft", "raw_pixel_rot", "random_cnn", "clean_signature"} <= set(pm["method"])
    assert pm["auroc"].between(0, 1).all()

    from labyrinth.models.inference import embed_split
    from labyrinth.training.checkpoints import load_checkpoint
    model, _ = load_checkpoint(run / "best.pt")
    cache = {}
    mo = run_mapping_benchmark(tiny_dataset, {"cnn": lambda d: cache.setdefault(d.split, embed_split(model, d))},
                               splits=("test_id",), out_root=exp)
    mm = pd.read_csv(mo / "mapping_metrics.csv")
    assert set(mm["method"]) == {"cnn", "no_closure", "dead_reckoning", "oracle"}
    orc = mm[mm.method == "oracle"].iloc[0]
    assert orc["pair_f1"] == 1.0 and orc["incorrect_merges"] == 0

    # replay renders without touching the model or dataset
    import matplotlib
    matplotlib.use("Agg")
    from labyrinth.datasets.place_pairs import SplitData
    from labyrinth.models.mapping import build_map
    from labyrinth.visualization.replay import ReplayFigure, export_replay, load_maze
    d = SplitData(tiny_dataset, "test_id")
    E = cache["test_id"][d.traj_start[0]:d.traj_end[0]]
    res = build_map(E @ E.T, d.moved[d.traj_start[0]:d.traj_end[0]], 0.9)
    fig = ReplayFigure(d, 0, load_maze(tiny_dataset, "test_id", 0), res, 0.9)
    png = export_replay(fig, tmp_path / "replay.png", every=10, max_frames=5)
    assert png.exists() and png.stat().st_size > 1000
