"""LABYRINTH-Bench v2 (Phase V): maze manifests, protected-set guard and trajectory datasets.

Layout of a generated set (``data/labyrinth_v5/<set>/``):
  obs.npz           agent-visible fields only: view, prev_action, moved, exit_seen, traj, t
  labels.npz        PRIVILEGED: outcome, nominal, pos, heading (training targets and scoring)
  trajectories.csv  one row per trajectory (maze specification, seeds, fingerprint)
  dataset.json      provenance: config and manifest hashes, git revision, versions

The manifest (``docs/phase5_manifest.json``) lists every maze and trajectory seed of every set.
Protected sets can be read from it only with LABYRINTH_V5_PROTECTED=1; their trajectories are
never written by ``build_set``.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from labyrinth.pomdp.env import PomdpEnv
from labyrinth.pomdp.generators import make_maze, place_exit
from labyrinth.pomdp.model import MotionConfig, SensorConfig

BENCH = Path("configs/phase5_benchmark.yaml")
POMDP = Path("configs/phase5_pomdp.yaml")
MANIFEST = Path("docs/phase5_manifest.json")
GUARD = "LABYRINTH_V5_PROTECTED"


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path: Path, obj: Any) -> None:
    """JSON with LF line endings on every platform (hashes of committed files must not depend on the OS)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    path.write_text(text + "\n", encoding="utf-8", newline="\n")


@lru_cache(maxsize=1)
def bench() -> dict:
    return yaml.safe_load(BENCH.read_text(encoding="utf-8"))


def condition(name: str = "nominal") -> tuple[SensorConfig, MotionConfig]:
    """Sensor and motion parameters of a registered condition (C5 plus the condition's overrides)."""
    b = bench()
    c = yaml.safe_load(POMDP.read_text(encoding="utf-8"))["candidates"][b["default_candidate"]]
    over = b["conditions"][name]
    return (replace(SensorConfig(**c["sensor"]), **over.get("sensor", {})),
            replace(MotionConfig(**c["motion"]), **over.get("motion", {})))


def fingerprint(grid: np.ndarray) -> str:
    """Hash of a maze layout that is identical for its eight rotations and reflections."""
    variants = []
    for k in range(4):
        r = np.rot90(grid, k)
        variants += [r.tobytes(), np.fliplr(r).tobytes()]
    return hashlib.sha1(min(variants)).hexdigest()


def prior_fingerprints() -> dict[str, str]:
    """Fingerprints of every maze used before Phase V's sets: Phases I-IV and the Phase V development audit."""
    seen: dict[str, str] = {}
    for csv in Path("data").glob("labyrinth_v[1-3]*/**/trajectories.csv"):
        for h in pd.read_csv(csv, usecols=["maze_hash"])["maze_hash"]:
            seen.setdefault(str(h), f"phase1-3:{csv.parent.name}")
    p4 = Path("docs/phase4_nav_manifest.json")
    if p4.exists():
        for name, s in json.loads(p4.read_text())["sets"].items():
            for m in s["mazes"]:
                seen.setdefault(m["maze_hash"], f"phase4:{name}")

    def walk(node, tag):
        if isinstance(node, dict):
            for k, v in node.items():
                if k == "maze_hashes":
                    for h in v:
                        seen.setdefault(str(h), tag)
                else:
                    walk(v, tag)
        elif isinstance(node, list):
            for v in node:
                walk(v, tag)

    p3 = Path("docs/phase3_protected_manifest.json")
    if p3.exists():
        walk(json.loads(p3.read_text()), "phase3:protected")
    from labyrinth.phase5 import dev_mazes

    for m in dev_mazes():
        seen.setdefault(fingerprint(make_maze(m["family"], m["size"], m["seed"], m["landmark_density"]).grid), "phase5:dev_audit")
    return seen


def build_manifest() -> dict:
    b = bench()
    seen = prior_fingerprints()
    n_prior = len(seen)
    man: dict[str, Any] = {"dataset_version": b["dataset_version"], "benchmark_sha256": sha256(BENCH),
                           "pomdp_config_sha256": sha256(POMDP), "default_candidate": b["default_candidate"],
                           "n_prior_fingerprints": n_prior, "sets": {}}
    for name, spec in b["sets"].items():
        off = int(spec["offset"])
        rng = np.random.default_rng([off, 2024])
        fams = list(spec["families"])
        rows = []
        for i in range(int(spec["n_mazes"])):
            family = fams[i % len(fams)]
            sizes = spec["families"][family]
            size = int(sizes[(i // len(fams)) % len(sizes)])
            dens = float(rng.choice(b["landmark_densities"]))
            looks = [float(x) for x in rng.choice(b["look_around"], size=int(spec["traj_per_maze"]))]
            for attempt in range(100):
                seed = off * 10_000_000 + i * 100 + attempt
                h = fingerprint(make_maze(family, size, seed, dens, int(b["landmark_types"])).grid)
                if h not in seen:
                    break
            else:
                raise RuntimeError(f"no unused maze found for {name}[{i}]")
            seen[h] = f"phase5:{name}"
            rows.append({"index": i, "family": family, "size": size, "seed": seed, "landmark_density": dens,
                         "fingerprint": h, "exit_seed": seed,
                         "trajectories": [{"env_seed": off * 1_000_000 + i * 10 + j, "look_around": looks[j]}
                                          for j in range(int(spec["traj_per_maze"]))]})
        man["sets"][name] = {"protected": bool(spec["protected"]), "steps": int(spec["steps"]),
                             "condition": spec["condition"], "mazes": rows}
    write_json(MANIFEST, man)
    return man


@lru_cache(maxsize=1)
def manifest() -> dict:
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def maze_set(name: str) -> dict:
    s = manifest()["sets"][name]
    if s["protected"] and os.environ.get(GUARD) != "1":
        raise PermissionError(f"{name} is a protected Phase V set; {GUARD}=1 is set only by the final evaluation")
    return s


def build_maze(row: dict):
    b = bench()
    maze = make_maze(row["family"], row["size"], row["seed"], row["landmark_density"], int(b["landmark_types"]))
    return place_exit(maze, row["exit_seed"], b["exit_mode"])


def rollout(row: dict, traj: dict, steps: int, sensor: SensorConfig, motion: MotionConfig) -> dict[str, np.ndarray]:
    """One behaviour-policy trajectory: ``steps`` + 1 frames (the first is the reset frame)."""
    from labyrinth.phase5 import ExploreWalk

    maze = build_maze(row)
    env = PomdpEnv(maze, sensor, motion, seed=traj["env_seed"], terminate_on_exit=False, max_steps=steps + 1)
    obs = env.reset()
    pv = env.privileged()
    policy = ExploreWalk(maze, traj["env_seed"], traj["look_around"])
    n = steps + 1
    out = {"view": np.zeros((n, 7, 7), np.uint8), "prev_action": np.full(n, 3, np.int8), "moved": np.zeros(n, bool),
           "exit_seen": np.zeros(n, bool), "outcome": np.full(n, -1, np.int8), "nominal": np.full(n, -1, np.int8),
           "pos": np.zeros((n, 2), np.int16), "heading": np.zeros(n, np.int8)}
    for t in range(n):
        if t:
            action = policy.act(pv.pos, pv.heading)
            obs = env.step(action)[0]
            pv = env.privileged()
            out["prev_action"][t], out["moved"][t] = action, obs["moved"]
            out["outcome"][t], out["nominal"][t] = pv.outcome, pv.nominal
        out["view"][t], out["exit_seen"][t] = obs["view"], obs["exit_mask"].any()
        out["pos"][t], out["heading"][t] = pv.pos, pv.heading
    return out


OBS_FIELDS = ("view", "prev_action", "moved", "exit_seen")
LABEL_FIELDS = ("outcome", "nominal", "pos", "heading")


def build_set(name: str, root: Path | None = None, limit: int | None = None, steps: int | None = None) -> dict:
    """Generate and store one NON-protected set. Deterministic: same manifest -> identical arrays."""
    from labyrinth.utils.seeds import git_sha

    if manifest()["sets"][name]["protected"]:
        raise PermissionError(f"{name} is protected: its trajectories are generated only by the final evaluation")
    s = maze_set(name)
    steps = int(steps or s["steps"])
    sensor, motion = condition(s["condition"])
    t0 = time.time()
    parts, meta = [], []
    for row in s["mazes"][:limit]:
        for j, traj in enumerate(row["trajectories"]):
            parts.append(rollout(row, traj, steps, sensor, motion))
            meta.append({"traj": len(meta), "set": name, "maze_index": row["index"], "family": row["family"], "size": row["size"],
                         "seed": row["seed"], "landmark_density": row["landmark_density"], "fingerprint": row["fingerprint"],
                         "env_seed": traj["env_seed"], "look_around": traj["look_around"], "steps": steps,
                         "condition": s["condition"]})
    n = steps + 1
    arr = {k: np.concatenate([p[k] for p in parts]) for k in OBS_FIELDS + LABEL_FIELDS}
    arr["traj"] = np.repeat(np.arange(len(parts), dtype=np.int32), n)
    arr["t"] = np.tile(np.arange(n, dtype=np.int32), len(parts))
    out = Path(root or bench()["data_root"]) / name
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "obs.npz", **{k: arr[k] for k in OBS_FIELDS + ("traj", "t")})
    np.savez_compressed(out / "labels.npz", **{k: arr[k] for k in LABEL_FIELDS})
    pd.DataFrame(meta).to_csv(out / "trajectories.csv", index=False)
    valid = arr["outcome"] >= 0
    info = {"set": name, "dataset_version": bench()["dataset_version"], "n_trajectories": len(parts), "frames": int(len(arr["t"])),
            "steps_per_trajectory": steps, "condition": s["condition"], "sensor": vars(sensor), "motion": vars(motion),
            "motion_error_rate": float((arr["outcome"][valid] != arr["nominal"][valid]).mean()),
            "benchmark_sha256": sha256(BENCH), "pomdp_config_sha256": sha256(POMDP), "manifest_sha256": sha256(MANIFEST),
            "git_sha": git_sha(), "seconds": round(time.time() - t0, 1), "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    write_json(out / "dataset.json", info)
    return info


def load_set(name: str, root: Path | None = None, labels: bool = True) -> dict[str, np.ndarray]:
    """Arrays shaped (trajectories, frames, ...). ``labels=False`` returns only what a deployed model may see."""
    d = Path(root or bench()["data_root"]) / name
    obs = np.load(d / "obs.npz")
    n_traj = int(obs["traj"].max()) + 1
    out = {k: obs[k].reshape(n_traj, -1, *obs[k].shape[1:]) for k in OBS_FIELDS}
    if labels:
        lab = np.load(d / "labels.npz")
        out.update({k: lab[k].reshape(n_traj, -1, *lab[k].shape[1:]) for k in LABEL_FIELDS})
    return out


def subset_indices(name: str, root: Path | None = None) -> np.ndarray:
    """Trajectory indices of a registered equal-size training subset (H5)."""
    meta = pd.read_csv(Path(root or bench()["data_root"]) / "train" / "trajectories.csv")
    idx = []
    for family, k in bench()["subsets"][name].items():
        idx += meta[meta.family == family].traj.tolist()[:int(k)]
    return np.array(sorted(idx))
