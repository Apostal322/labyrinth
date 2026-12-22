"""Build a versioned, maze-level-split trajectory dataset from a YAML config.

Layout::

    data/<name>/
        dataset.json            config, version hash, label version, package info
        <split>/obs.npz         agent-visible arrays (codes, prev_action, moved, traj_id, t, theme)
        <split>/labels.npz      PRIVILEGED labels (pos, heading, true_effect)
        <split>/mazes.npz       PRIVILEGED maze grids/decor/start/goal (evaluation + replay only)
        <split>/trajectories.csv per-trajectory provenance + structural difficulty metrics

Leakage control: splits use disjoint seed ranges *and* every non-train maze is
checked against all previously generated mazes up to the 8 grid symmetries
(rotations/reflections); duplicates are rejected and regenerated.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from labyrinth.datasets.trajectories import COLLECTION_POLICY, collect_trajectory
from labyrinth.environments.difficulty import analyze_maze
from labyrinth.environments.generator import generate_maze

LABEL_VERSION = "place_labels_v1"
SPLIT_SEED_OFFSETS = {"train": 1, "val": 2, "test_id": 3, "test_struct": 4, "test_size": 5, "test_appearance": 6, "test_odom_noise": 7, "test_long": 8, "train_long": 10, "dev_long": 11, "pt_id": 12, "pt_long": 13, "pt_struct": 14, "pt_app": 15}


def maze_hash(grid: np.ndarray) -> str:
    """Symmetry-invariant hash of a maze layout (8 dihedral transforms)."""
    variants = []
    for k in range(4):
        r = np.rot90(grid, k)
        variants.append(r.tobytes())
        variants.append(np.fliplr(r).tobytes())
    return hashlib.sha1(min(variants)).hexdigest()


def _split_seed(split: str, idx: int, attempt: int) -> int:
    base = SPLIT_SEED_OFFSETS.get(split, 9) * 10_000_000
    return base + idx * 100 + attempt


def build_split(split: str, spec: dict[str, Any], global_cfg: dict[str, Any], out_dir: Path,
                seen_hashes: dict[str, str]) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    view = int(global_cfg.get("view", 7))
    steps_per_free = float(global_cfg.get("steps_per_free_cell", 3.0))
    max_steps = int(global_cfg.get("max_steps_per_traj", 1500))
    look_prob = float(global_cfg.get("look_prob", 0.2))
    slip = float(spec.get("turn_slip_prob", global_cfg.get("turn_slip_prob", 0.0)))
    gens = list(spec["generators"])
    sizes = [int(s) for s in spec["sizes"]]
    themes = [int(t) for t in spec["themes"]]
    densities = [float(d) for d in spec.get("landmark_densities", [0.0])]
    n = int(spec["n_mazes"])

    arrays: dict[str, list[np.ndarray]] = {k: [] for k in
                                           ("codes", "prev_action", "moved", "traj_id", "t", "theme", "pos", "heading", "true_effect")}
    grids, decors, starts, goals, msizes = [], [], [], [], []
    rows = []
    # generator x size are balanced cyclically; theme and landmark density are drawn from a
    # split-level RNG so they are not confounded with generator/size.
    assign_rng = np.random.default_rng(np.random.SeedSequence([SPLIT_SEED_OFFSETS.get(split, 9), 12345]))
    for i in range(n):
        gen = gens[i % len(gens)]
        size = sizes[(i // len(gens)) % len(sizes)]
        theme = themes[int(assign_rng.integers(len(themes)))]
        density = densities[int(assign_rng.integers(len(densities)))]
        for attempt in range(100):
            seed = _split_seed(split, i, attempt)
            maze = generate_maze(size, gen, seed, landmark_density=density)
            h = maze_hash(maze.grid)
            if h not in seen_hashes:
                break
        else:
            raise RuntimeError(f"could not generate a unique maze for {split}[{i}]")
        seen_hashes[h] = split
        n_free = int((maze.grid == 0).sum())
        n_steps = min(max_steps, int(math.ceil(steps_per_free * n_free)))
        rng = np.random.default_rng(np.random.SeedSequence([seed, 7]))
        tr = collect_trajectory(maze, n_steps, rng, view=view, look_prob=look_prob, turn_slip_prob=slip)
        T = len(tr.codes)
        arrays["codes"].append(tr.codes)
        arrays["prev_action"].append(tr.prev_action)
        arrays["moved"].append(tr.moved)
        arrays["traj_id"].append(np.full(T, i, dtype=np.int32))
        arrays["t"].append(np.arange(T, dtype=np.int32))
        arrays["theme"].append(np.full(T, theme, dtype=np.int8))
        arrays["pos"].append(tr.pos)
        arrays["heading"].append(tr.heading)
        arrays["true_effect"].append(tr.true_effect)
        grids.append(maze.grid)
        decors.append(maze.decor)
        starts.append(maze.start)
        goals.append(maze.goal)
        msizes.append(maze.size)
        metrics = analyze_maze(maze, view=view)
        n_places = len({tuple(p) for p in tr.pos.tolist()})
        rows.append({"traj_id": i, "split": split, "maze_seed": seed, "generator": gen, "size": size,
                     "theme": theme, "landmark_density": density, "turn_slip_prob": slip,
                     "n_steps": T, "n_places_visited": n_places, "coverage": n_places / n_free,
                     "maze_hash": h, "collection_policy": COLLECTION_POLICY, **metrics})

    cat = {k: np.concatenate(v) for k, v in arrays.items()}
    np.savez_compressed(out_dir / "obs.npz", codes=cat["codes"], prev_action=cat["prev_action"],
                        moved=cat["moved"], traj_id=cat["traj_id"], t=cat["t"], theme=cat["theme"])
    np.savez_compressed(out_dir / "labels.npz", pos=cat["pos"], heading=cat["heading"], true_effect=cat["true_effect"])
    smax = max(msizes)
    G = np.ones((n, smax, smax), dtype=np.uint8)
    D = np.zeros((n, smax, smax), dtype=np.uint8)
    for k, (g, d) in enumerate(zip(grids, decors)):
        G[k, :g.shape[0], :g.shape[1]] = g
        D[k, :d.shape[0], :d.shape[1]] = d
    np.savez_compressed(out_dir / "mazes.npz", grids=G, decor=D, sizes=np.array(msizes), start=np.array(starts),
                        goal=np.array(goals))
    import pandas as pd

    pd.DataFrame(rows).to_csv(out_dir / "trajectories.csv", index=False)
    return {"split": split, "n_mazes": n, "n_frames": int(len(cat["codes"])),
            "n_places": int(sum(r["n_places_visited"] for r in rows))}


def build_dataset(cfg: dict[str, Any], root: Path = Path("data")) -> Path:
    name = cfg["name"]
    out = root / name
    out.mkdir(parents=True, exist_ok=True)
    seen: dict[str, str] = {}
    t0 = time.time()
    summary = {}
    # train first so every held-out maze is checked against all training mazes
    order = ["train"] + [s for s in cfg["splits"] if s != "train"]
    for split in order:
        summary[split] = build_split(split, cfg["splits"][split], cfg, out / split, seen)
        print(f"[dataset] {split}: {summary[split]}", flush=True)
    version = hashlib.sha1(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12]
    meta = {"name": name, "version": version, "label_version": LABEL_VERSION,
            "collection_policy": COLLECTION_POLICY, "config": cfg, "summary": summary,
            "build_seconds": round(time.time() - t0, 1)}
    (out / "dataset.json").write_text(json.dumps(meta, indent=2))
    return out
