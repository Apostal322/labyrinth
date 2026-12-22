"""Controlled motion noise and the derived ``labyrinth_v2`` dataset.

Mechanism A, silent turn slips (rate p)
    Before every executed turn, insert Geometric(p) failed attempts of the same command:
    the view and the true state are unchanged, the turn is *reported* as executed and
    ``moved`` is False. Because the Phase I collector re-plans from the true heading and
    re-issues a turn after a slip, this is distributionally identical to simulating with
    ``turn_slip_prob = p``. It also lets every noise level share the same base trajectory
    (a paired design).

Mechanism B, moved-flag misreports (rate q)
    Each forward command's reported ``moved`` flag is flipped with probability q.

Only agent-visible fields go to ``obs.npz``; the true transition is in ``labels.npz``.
"""

from __future__ import annotations

import json
import shutil
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from labyrinth.environments.maze import HEADING_DELTAS
from labyrinth.environments.simulator import FORWARD, LEFT, NO_ACTION, RIGHT

NOISE_VERSION = "motion_noise_v1"


def inject_motion_noise(arr: dict[str, np.ndarray], turn_slip: float | np.ndarray, moved_flip: float,
                        rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Apply mechanisms A and/or B to ONE exact-odometry trajectory.

    ``arr`` holds per-frame arrays: codes, prev_action, moved, theme, pos, heading, true_effect.
    Returns the same keys plus ``true_moved`` and ``phantom``; ``moved`` becomes the
    *reported* flag.
    """
    T = len(arr["prev_action"])
    executed_turn = (np.arange(T) > 0) & np.isin(arr["true_effect"], (LEFT, RIGHT))
    n_fail = np.zeros(T, dtype=np.int64)
    slip = np.broadcast_to(np.asarray(turn_slip, dtype=np.float64), (T,))  # scalar or per-frame schedule
    k = np.flatnonzero(executed_turn & (slip > 0))
    if len(k):
        n_fail[k] = rng.geometric(1.0 - slip[k]) - 1
    src = np.repeat(np.arange(T), 1 + n_fail)          # base frame index of every output frame
    # within each group, the first n_fail copies are phantoms showing the PREVIOUS frame
    first = np.r_[0, np.cumsum(1 + n_fail)[:-1]]
    pos_in_group = np.arange(len(src)) - np.repeat(first, 1 + n_fail)
    phantom = pos_in_group < n_fail[src]
    view_src = np.where(phantom, src - 1, src)          # phantoms show the pre-turn state
    out = {
        "codes": arr["codes"][view_src],
        "theme": arr["theme"][src],
        "prev_action": arr["prev_action"][src].copy(),  # the commanded (and reported) action
        "pos": arr["pos"][view_src],
        "heading": arr["heading"][view_src],
        "true_effect": np.where(phantom, NO_ACTION, arr["true_effect"][src]).astype(np.int8),
        "true_moved": np.where(phantom, False, arr["moved"][src]).astype(bool),
        "phantom": phantom,
    }
    reported = out["true_moved"].copy()
    if moved_flip > 0:
        fwd = out["prev_action"] == FORWARD
        flip = fwd & (rng.random(len(reported)) < moved_flip)
        reported ^= flip
    out["moved"] = reported
    return out


def dead_reckon(prev_action: np.ndarray, moved: np.ndarray) -> np.ndarray:
    """Integrate the reported stream of ONE trajectory: (T, 3) = (row, col, heading) in the
    frame of the initial heading (initial heading := 0)."""
    T = len(prev_action)
    out = np.zeros((T, 3), dtype=np.int64)
    r = c = h = 0
    for t in range(1, T):
        a = int(prev_action[t])
        if a == LEFT:
            h = (h - 1) % 4
        elif a == RIGHT:
            h = (h + 1) % 4
        if moved[t]:
            r += int(HEADING_DELTAS[h][0])
            c += int(HEADING_DELTAS[h][1])
        out[t] = (r, c, h)
    return out


def true_pose_in_start_frame(pos: np.ndarray, heading: np.ndarray) -> np.ndarray:
    """PRIVILEGED: true displacement from the start, rotated into the initial-heading frame."""
    d = (pos - pos[0]).astype(np.int64)
    for _ in range(int(heading[0])):            # world -> agent-initial frame: (dr, dc) -> (-dc, dr)
        d = np.stack([-d[:, 1], d[:, 0]], axis=1)
    h = (heading.astype(np.int64) - int(heading[0])) % 4
    return np.column_stack([d, h])


def _load_split(root: Path, split: str) -> tuple[dict[str, np.ndarray], np.ndarray]:
    obs = np.load(root / split / "obs.npz")
    lab = np.load(root / split / "labels.npz")
    arr = {k: obs[k] for k in ("codes", "prev_action", "moved", "traj_id", "theme")}
    arr.update({k: lab[k] for k in ("pos", "heading", "true_effect")})
    return arr, obs["traj_id"]


def build_noisy_split(base_root: Path, base_split: str, out_root: Path, name: str, *, turn_slip: float = 0.0,
                      moved_flip: float = 0.0, native: bool = False, seed: int = 2026,
                      slip_schedule: list[list[float]] | None = None) -> dict[str, Any]:
    """``slip_schedule``: optional [[fraction_of_trajectory, p], ...] piecewise-constant slip rate
    (Phase III changing-reliability splits); overrides ``turn_slip``."""
    arr, tid = _load_split(base_root, base_split)
    starts = np.r_[0, np.flatnonzero(np.diff(tid)) + 1]
    ends = np.r_[starts[1:], len(tid)]
    parts: dict[str, list[np.ndarray]] = {}
    rows = []
    split_key = zlib.crc32(name.encode())
    for k, (s, e) in enumerate(zip(starts, ends)):
        one = {key: v[s:e] for key, v in arr.items()}
        if native:  # already simulated with slips: just expose the truth fields
            pa, te = one["prev_action"], one["true_effect"]
            one = {**one, "true_moved": one["moved"].astype(bool),
                   "phantom": (np.arange(e - s) > 0) & np.isin(pa, (LEFT, RIGHT)) & (te == NO_ACTION)}
        else:
            rng = np.random.default_rng([seed, split_key, k])
            ts: float | np.ndarray = turn_slip
            if slip_schedule:
                frac = np.arange(e - s) / max(e - s, 1)
                ts = np.zeros(e - s)
                for f0, pv in slip_schedule:
                    ts[frac >= f0] = pv
            one = inject_motion_noise(one, ts, moved_flip, rng)
        T = len(one["prev_action"])
        one["traj_id"] = np.full(T, k, dtype=np.int32)
        one["t"] = np.arange(T, dtype=np.int32)
        dr = dead_reckon(one["prev_action"], one["moved"])
        tp = true_pose_in_start_frame(one["pos"], one["heading"])
        turns = int(np.isin(one["prev_action"][1:], (LEFT, RIGHT)).sum())
        rows.append({"traj_id": k, "n_steps": T, "n_turn_commands": turns, "n_phantom": int(one["phantom"].sum()),
                     "slip_rate_observed": float(one["phantom"].sum() / max(turns, 1)),
                     "n_moved_misreports": int((one["moved"] != one["true_moved"]).sum()),
                     "final_drift_l1": int(np.abs(dr[-1, :2] - tp[-1, :2]).sum()),
                     "max_drift_l1": int(np.abs(dr[:, :2] - tp[:, :2]).sum(1).max()),
                     "heading_wrong_frac": float((dr[:, 2] != tp[:, 2]).mean())})
        for key, v in one.items():
            parts.setdefault(key, []).append(v)
    cat = {k: np.concatenate(v) for k, v in parts.items()}
    d = out_root / name
    d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / "obs.npz", codes=cat["codes"], prev_action=cat["prev_action"].astype(np.int8),
                        moved=cat["moved"].astype(bool), traj_id=cat["traj_id"], t=cat["t"],
                        theme=cat["theme"].astype(np.int8))
    np.savez_compressed(d / "labels.npz", pos=cat["pos"].astype(np.int16), heading=cat["heading"].astype(np.int8),
                        true_effect=cat["true_effect"].astype(np.int8), true_moved=cat["true_moved"],
                        phantom=cat["phantom"])
    shutil.copy(base_root / base_split / "mazes.npz", d / "mazes.npz")
    base_csv = pd.read_csv(base_root / base_split / "trajectories.csv")
    noise_df = pd.DataFrame(rows)
    merged = base_csv.drop(columns=["n_steps"]).merge(noise_df, on="traj_id")
    merged["base_split"] = base_split
    merged["turn_slip"] = turn_slip
    merged["moved_flip"] = moved_flip
    merged["native_sim"] = native
    merged.to_csv(d / "trajectories.csv", index=False)
    return {"split": name, "base_split": base_split, "turn_slip": turn_slip, "moved_flip": moved_flip,
            "native": native, "n_traj": len(starts), "n_frames": int(len(cat["t"])),
            "slip_rate_observed": float(noise_df.n_phantom.sum() / max(noise_df.n_turn_commands.sum(), 1)),
            "mean_final_drift_l1": float(noise_df.final_drift_l1.mean())}


def build_v2(cfg: dict[str, Any], root: Path = Path("data")) -> Path:
    import hashlib

    from labyrinth.datasets.generate import build_split

    base_root = root / cfg["base"]
    out = root / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)
    base_meta = json.loads((base_root / "dataset.json").read_text())
    # new base splits (e.g. long trajectories): dedup against every v1 maze
    seen: dict[str, str] = {}
    for csv in base_root.glob("*/trajectories.csv"):
        for h in pd.read_csv(csv)["maze_hash"]:
            seen[h] = csv.parent.name
    new_base = out / "_base"
    for split, spec in (cfg.get("new_base") or {}).items():
        gcfg = {**base_meta["config"], **{k: v for k, v in spec.items() if k in ("steps_per_free_cell", "max_steps_per_traj")}}
        print(f"[v2] base {split}: {build_split(split, spec, gcfg, new_base / split, seen)}", flush=True)
    summary = {}
    for name, spec in cfg["derived"].items():
        src_root = new_base if (new_base / spec["base_split"]).exists() and spec["base_split"] in (cfg.get("new_base") or {}) else base_root
        summary[name] = build_noisy_split(src_root, spec["base_split"], out, name,
                                          turn_slip=float(spec.get("turn_slip", 0.0)),
                                          moved_flip=float(spec.get("moved_flip", 0.0)),
                                          native=bool(spec.get("native", False)), seed=int(cfg.get("seed", 2026)))
        print(f"[v2] {name}: {summary[name]}", flush=True)
    version = hashlib.sha1(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12]
    meta = {"name": cfg["name"], "version": version, "base_dataset": base_meta["name"], "base_version": base_meta["version"],
            "noise_version": NOISE_VERSION, "label_version": base_meta["label_version"],
            "config": {**cfg, "noise": base_meta["config"]["noise"]}, "summary": summary}
    (out / "dataset.json").write_text(json.dumps(meta, indent=2))
    return out
