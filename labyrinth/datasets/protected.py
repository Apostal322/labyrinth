"""Phase III dataset ``labyrinth_v3`` with frozen, hashed PROTECTED test splits.

* New base mazes (fresh seed ranges) are deduplicated, up to symmetry, against every maze in
  ``labyrinth_v1`` and ``labyrinth_v2``.
* Noisy splits are derived exactly as in Phase II (paired design), plus piecewise-constant
  slip schedules and per-split render-noise overrides.
* Protected splits get a ``PROTECTED`` marker. ``SplitData`` refuses to open them unless
  LABYRINTH_PROTECTED_EVAL=1. Their manifest (configuration, maze seeds, maze hashes,
  SHA-256 of every array file) is written before any Phase III model is developed.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd

from labyrinth.datasets.generate import build_split
from labyrinth.datasets.noisy_trajectories import NOISE_VERSION, build_noisy_split


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _seen_hashes(data_root: Path) -> dict[str, str]:
    seen: dict[str, str] = {}
    for csv in data_root.glob("labyrinth_v*/**/trajectories.csv"):
        for h in pd.read_csv(csv, usecols=["maze_hash"])["maze_hash"]:
            seen.setdefault(h, f"{csv.parent.parent.name}/{csv.parent.name}")
    return seen


def build_v3(cfg: dict[str, Any], data_root: Path = Path("data"), manifest_path: Path | None = None) -> Path:
    out = data_root / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)
    v1_meta = json.loads((data_root / cfg["base"] / "dataset.json").read_text())
    seen = _seen_hashes(data_root)
    n_before = len(seen)
    base_dir = out / "_base"
    for split, spec in cfg["new_base"].items():
        gcfg = {**v1_meta["config"], **{k: v for k, v in spec.items() if k in ("steps_per_free_cell", "max_steps_per_traj")}}
        print(f"[v3] base {split}: {build_split(split, spec, gcfg, base_dir / split, seen)}", flush=True)
    summary = {}
    for name, spec in cfg["derived"].items():
        b = spec["base_split"]
        src = base_dir if (base_dir / b).exists() else data_root / cfg["base"]
        summary[name] = build_noisy_split(src, b, out, name, turn_slip=float(spec.get("turn_slip", 0.0)),
                                          moved_flip=float(spec.get("moved_flip", 0.0)), seed=int(cfg["seed"]),
                                          slip_schedule=spec.get("slip_schedule"))
        if spec.get("render_noise"):
            (out / name / "render_noise.json").write_text(json.dumps(spec["render_noise"]))
        if spec.get("protected"):
            (out / name / "PROTECTED").write_text("Phase III protected test split. See docs/phase3_protected_manifest.json\n")
        print(f"[v3] {name}: {summary[name]}", flush=True)
    version = hashlib.sha1(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12]
    meta = {"name": cfg["name"], "version": version, "base_dataset": cfg["base"], "noise_version": NOISE_VERSION,
            "label_version": v1_meta["label_version"], "config": {**cfg, "noise": v1_meta["config"]["noise"]},
            "summary": summary, "n_prior_mazes_deduplicated_against": n_before}
    (out / "dataset.json").write_text(json.dumps(meta, indent=2))
    manifest = {"dataset": cfg["name"], "dataset_version": version, "config_sha256": hashlib.sha256(
        json.dumps(cfg, sort_keys=True).encode()).hexdigest(), "splits": {}}
    for name, spec in cfg["derived"].items():
        d = out / name
        df = pd.read_csv(d / "trajectories.csv")
        manifest["splits"][name] = {
            "protected": bool(spec.get("protected")), "spec": spec,
            "n_mazes": int(len(df)), "n_frames": int(df.n_steps.sum()),
            "maze_seeds": df.maze_seed.astype(int).tolist(), "maze_hashes": df.maze_hash.tolist(),
            "files_sha256": {f.name: _sha256(f) for f in sorted(d.glob("*")) if f.suffix in (".npz", ".csv", ".json")},
        }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    if manifest_path is not None:
        manifest_path.write_text(json.dumps(manifest, indent=2))
    return out


def verify_manifest(data_root: Path, manifest: dict[str, Any]) -> list[str]:
    """Return the list of files whose hash no longer matches the frozen manifest (empty = intact)."""
    bad = []
    for name, m in manifest["splits"].items():
        for fname, digest in m["files_sha256"].items():
            p = data_root / manifest["dataset"] / name / fname
            if not p.exists() or _sha256(p) != digest:
                bad.append(f"{name}/{fname}")
    return bad
