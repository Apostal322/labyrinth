"""LABYRINTH command-line interface.

    python -m labyrinth.cli generate --size 21 --seed 42 --generator loopy
    python -m labyrinth.cli build-dataset --config configs/dataset.yaml
    python -m labyrinth.cli train --config configs/training_cnn.yaml --seed 0
    python -m labyrinth.cli benchmark --checkpoints experiments/<run>/best.pt
    python -m labyrinth.cli map --checkpoints experiments/<run>/best.pt
    python -m labyrinth.cli visualize --checkpoint experiments/<run>/best.pt --split test_id --traj 3 --out artifacts/replay.gif
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml


def _load_yaml(p: str) -> dict:
    return yaml.safe_load(Path(p).read_text())


def cmd_generate(a: argparse.Namespace) -> None:
    from labyrinth.environments.difficulty import analyze_maze
    from labyrinth.environments.generator import generate_maze, maze_to_ascii

    m = generate_maze(a.size, a.generator, a.seed, landmark_density=a.landmarks)
    print(maze_to_ascii(m))
    print(json.dumps(analyze_maze(m), indent=2))
    if a.out:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        from labyrinth.visualization.renderer import maze_rgb

        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        plt.imsave(a.out, maze_rgb(m))
        print(f"saved {a.out}")


def cmd_build_dataset(a: argparse.Namespace) -> None:
    from labyrinth.datasets.generate import build_dataset

    out = build_dataset(_load_yaml(a.config), Path(a.root))
    print(f"dataset written to {out}")


def cmd_train(a: argparse.Namespace) -> None:
    from labyrinth.training.trainer import train

    cfg = _load_yaml(a.config)
    if a.seed is not None:
        cfg["seed"] = a.seed
    if a.device:
        cfg["training"]["device"] = a.device
    if a.max_minutes is not None:
        cfg["training"]["max_minutes"] = a.max_minutes
    train(cfg, resume=a.resume)


def _data_root(a) -> Path:
    return Path(a.root) / a.dataset


def cmd_benchmark(a: argparse.Namespace) -> None:
    from labyrinth.evaluation.benchmark import EVAL_SPLITS, run_benchmark

    run_benchmark(_data_root(a), a.checkpoints or [], splits=a.splits or EVAL_SPLITS, n_pairs=a.n_pairs,
                  tag=a.tag, include_baselines=not a.no_baselines, device=a.device)


def _embedders(checkpoints: list[str], device: str, with_baselines: bool):
    from labyrinth.datasets.place_pairs import SplitData
    from labyrinth.evaluation import baselines as B
    from labyrinth.evaluation.benchmark import RENDER_SEED

    emb = {}
    cache: dict = {}
    for ck in checkpoints:
        from labyrinth.models.inference import embed_split
        from labyrinth.training.checkpoints import load_checkpoint

        model, meta = load_checkpoint(ck, device)
        name = f"{model.kind}_s{meta['seed']}"
        emb[name] = (lambda d, m=model, n=name: cache.setdefault((n, d.split), embed_split(m, d, device=device, seed=RENDER_SEED)))
    if with_baselines:
        train = None
        for bname in ("ring_dft",):  # raw_pixel is at chance level (benchmark), omitted from mapping
            def fn(d, bname=bname):
                nonlocal train
                key = (bname, d.split)
                if key not in cache:
                    if train is None:
                        train = SplitData(d.root, "train")
                    base = cache.setdefault((bname, "fit"), B.FeatureBaseline.fit(bname, train))
                    cache[key] = B.embed_split_baseline(base, d, seed=RENDER_SEED)
                return cache[key]
            emb[bname] = fn
    return emb


def cmd_map(a: argparse.Namespace) -> None:
    from labyrinth.evaluation.mapping_benchmark import run_mapping_benchmark

    kw = {"splits": a.splits} if a.splits else {}
    run_mapping_benchmark(_data_root(a), _embedders(a.checkpoints or [], a.device, not a.no_baselines), tag=a.tag, **kw)


def cmd_visualize(a: argparse.Namespace) -> None:
    import matplotlib

    if not a.interactive:
        matplotlib.use("Agg")
    from labyrinth.datasets.place_pairs import SplitData
    from labyrinth.evaluation.mapping_benchmark import calibrate, map_split
    from labyrinth.visualization.replay import ReplayFigure, export_replay, interactive_replay, load_maze

    root = _data_root(a)
    emb_fn = next(iter(_embedders([a.checkpoint] if a.checkpoint else [], a.device, a.checkpoint is None).values()))
    val = SplitData(root, "val")
    calib = calibrate(val, emb_fn(val))
    d = SplitData(root, a.split)
    emb = emb_fn(d)
    from labyrinth.models.mapping import build_map

    s, e = int(d.traj_start[a.traj]), int(d.traj_end[a.traj])
    E = emb[s:e]
    res = build_map(E @ E.T, d.moved[s:e], calib["threshold"], calib["margin"], defer_threshold=calib["threshold"] - 0.05)
    fig = ReplayFigure(d, a.traj, load_maze(root, a.split, a.traj), res, calib["threshold"],
                       title=f"{a.split} traj {a.traj} | {'checkpoint ' + Path(a.checkpoint).parent.name if a.checkpoint else 'ring_dft baseline'}")
    if a.interactive:
        interactive_replay(fig)
    else:
        out = export_replay(fig, Path(a.out), every=a.every, max_frames=a.max_frames)
        print(f"saved {out}")
    del map_split


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="labyrinth")
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="generate one maze and print structural metrics")
    g.add_argument("--size", type=int, default=21)
    g.add_argument("--seed", type=int, default=42)
    g.add_argument("--generator", default="dfs", choices=["dfs", "prim", "loopy", "rooms"])
    g.add_argument("--landmarks", type=float, default=0.0, help="landmark density on walls")
    g.add_argument("--out", default=None, help="optional PNG path")
    g.set_defaults(fn=cmd_generate)

    b = sub.add_parser("build-dataset")
    b.add_argument("--config", default="configs/dataset.yaml")
    b.add_argument("--root", default="data")
    b.set_defaults(fn=cmd_build_dataset)

    t = sub.add_parser("train")
    t.add_argument("--config", required=True)
    t.add_argument("--seed", type=int, default=None)
    t.add_argument("--device", default=None)
    t.add_argument("--max-minutes", type=float, default=None)
    t.add_argument("--resume", default=None, help="path to a last.pt to resume")
    t.set_defaults(fn=cmd_train)

    for name, fn, help_ in (("benchmark", cmd_benchmark, "E1-E4 held-out place recognition"),
                            ("map", cmd_map, "E5 topological mapping")):
        q = sub.add_parser(name, help=help_)
        q.add_argument("--checkpoints", nargs="*", default=[])
        q.add_argument("--root", default="data")
        q.add_argument("--dataset", default="labyrinth_v1")
        q.add_argument("--splits", nargs="*", default=None)
        q.add_argument("--n-pairs", type=int, default=6000)
        q.add_argument("--tag", default=name)
        q.add_argument("--device", default="cpu")
        q.add_argument("--no-baselines", action="store_true")
        q.set_defaults(fn=fn)

    v = sub.add_parser("visualize", help="replay a held-out trajectory with the learned map")
    v.add_argument("--checkpoint", default=None, help="omit to use the ring_dft baseline embedder")
    v.add_argument("--root", default="data")
    v.add_argument("--dataset", default="labyrinth_v1")
    v.add_argument("--split", default="test_id")
    v.add_argument("--traj", type=int, default=0)
    v.add_argument("--out", default="artifacts/replay.gif")
    v.add_argument("--every", type=int, default=2)
    v.add_argument("--max-frames", type=int, default=150)
    v.add_argument("--interactive", action="store_true")
    v.add_argument("--device", default="cpu")
    v.set_defaults(fn=cmd_visualize)

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
