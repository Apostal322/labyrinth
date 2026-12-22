"""Phase V orchestration, part 1: validation of the Labyrinth-POMDP benchmark (docs/PHASE_V_PROTOCOL.md).

    python -m labyrinth.phase5 audit --config C2      # one candidate configuration on the development mazes
    python -m labyrinth.phase5 gates                  # apply the registered gates to all audited candidates
    python -m labyrinth.phase5 throughput             # simulator speed

Part 2 (protocol section 7): confirmation plan, data and first model.

    python -m labyrinth.phase5 pilot                  # variance and sample size from the development audit
    python -m labyrinth.phase5 manifest               # maze sets incl. protected ones; hashed
    python -m labyrinth.phase5 build-data --sets train val val_long
    python -m labyrinth.phase5 profile                # training speed of the first model (no training run)
    python -m labyrinth.phase5 train                  # registered runs, in priority order, within the wall-clock limit
    python -m labyrinth.phase5 evaluate --set val     # every system on a non-protected set (validation data)
    python -m labyrinth.phase5 select                 # alpha and the final neural system, from validation results

The audit commands involve no neural model and use development mazes only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from labyrinth.environments.maze import HEADING_DELTAS, bfs_distances
from labyrinth.environments.simulator import FORWARD, LEFT, RIGHT
from labyrinth.pomdp.env import PomdpEnv
from labyrinth.pomdp.estimators import BeamSlam, DeadReckoning, LegacyViewCheck, MapFilter, TwoFrame
from labyrinth.pomdp.generators import make_maze
from labyrinth.pomdp.model import MotionConfig, SensorConfig

OUT = Path("experiments/phase5")
CONFIG = Path("configs/phase5_pomdp.yaml")
CFG = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
N_TYPES = int(CFG["environment"]["landmark_types"])
GATES = CFG["gates"]
ESTIMATORS = ("dead_reckoning", "legacy_view_check", "two_frame", "beam_slam", "motion_filter", "map_filter")


def write_json(path: Path, obj: Any) -> None:
    """LF line endings on every platform, so hashes of committed result files are stable."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    path.write_text(text + "\n", encoding="utf-8", newline="\n")


def candidate(cid: str) -> tuple[SensorConfig, MotionConfig]:
    c = CFG["candidates"][cid]
    return SensorConfig(**c["sensor"]), MotionConfig(**c["motion"])


def dev_mazes() -> list[dict]:
    d = CFG["dev"]
    rows = []
    for fi, (family, spec) in enumerate(d["families"].items()):
        rng = np.random.default_rng([int(d["seed_offset"]), fi, 4242])
        for i in range(int(d["mazes_per_family"])):
            rows.append({"family": family, "size": int(spec["sizes"][i % len(spec["sizes"])]), "index": len(rows),
                         "seed": int(d["seed_offset"]) * 10_000_000 + fi * 100_000 + i,
                         "landmark_density": float(rng.choice(d["landmark_densities"])),
                         "env_seed": 1000 * int(d["seed_offset"]) + len(rows)})
    return rows


class ExploreWalk:
    """PRIVILEGED behaviour policy for audits and data collection: shortest-path walks between random
    free cells, with occasional look-around turns. It reads the true pose, so trajectories do not
    depend on any estimator."""

    def __init__(self, maze, seed: int, look_around: float):
        self.grid = maze.grid
        self.cells = [(int(r), int(c)) for r, c in np.argwhere(maze.grid == 0) if r % 2 == 1 and c % 2 == 1]
        self.rng = np.random.default_rng([int(seed), 606])
        self.look, self.target, self.dist = float(look_around), None, None

    def act(self, pos: tuple[int, int], heading: int) -> int:
        if self.rng.random() < self.look:
            return LEFT if self.rng.random() < 0.5 else RIGHT
        while self.target is None or pos == self.target:
            self.target = self.cells[int(self.rng.integers(len(self.cells)))]
            self.dist = bfs_distances(self.grid, self.target)
        best, bd = 0, 10**9
        for d in range(4):
            r, c = pos[0] + int(HEADING_DELTAS[d][0]), pos[1] + int(HEADING_DELTAS[d][1])
            if self.grid[r, c] == 0 and 0 <= self.dist[r, c] < bd:
                best, bd = d, int(self.dist[r, c])
        diff = (best - heading) % 4
        if diff == 0:
            return FORWARD
        if diff == 2:
            return LEFT if self.rng.random() < 0.5 else RIGHT
        return RIGHT if diff == 1 else LEFT


def build_estimators(maze, start, h0, sensor: SensorConfig, motion: MotionConfig) -> dict:
    e = CFG["estimators"]
    return {"dead_reckoning": DeadReckoning(), "legacy_view_check": LegacyViewCheck(),
            "two_frame": TwoFrame(sensor, motion, N_TYPES, **e["two_frame"]),
            "beam_slam": BeamSlam(sensor, motion, N_TYPES, **e["beam_slam"]),
            "motion_filter": MapFilter(maze, start, h0, sensor, motion, N_TYPES, use_views=False),
            "map_filter": MapFilter(maze, start, h0, sensor, motion, N_TYPES, use_views=True)}


def run_trajectory(spec: dict, sensor: SensorConfig, motion: MotionConfig, steps: int, look_around: float,
                   names=ESTIMATORS) -> tuple[list[dict], list[dict], dict]:
    """One trajectory, every estimator online. Returns (per-estimator rows, error-event rows, timings)."""
    maze = make_maze(spec["family"], spec["size"], spec["seed"], spec["landmark_density"], N_TYPES)
    env = PomdpEnv(maze, sensor, motion, seed=spec["env_seed"], terminate_on_exit=False, max_steps=steps + 1)
    obs = env.reset()
    pv = env.privileged()
    start, h0 = pv.start, pv.start_heading
    est = {k: v for k, v in build_estimators(maze, start, h0, sensor, motion).items() if k in names}
    for e in est.values():
        e.reset(obs)
    policy = ExploreWalk(maze, spec["env_seed"], look_around)
    exact = {k: np.zeros(steps, dtype=bool) for k in est}
    err = {k: np.zeros(steps, dtype=np.int64) for k in est}
    cell = {k: np.zeros((steps, 2), dtype=np.int64) for k in est}
    true_cell = np.zeros((steps, 2), dtype=np.int64)
    secs = {k: 0.0 for k in est}
    events, t_env = [], 0.0
    for t in range(steps):
        action = policy.act(pv.pos, pv.heading)
        t0 = time.perf_counter()
        obs, *_ = env.step(action)
        t_env += time.perf_counter() - t0
        pv = env.privileged()
        true_cell[t] = pv.pos
        outcomes = {}
        for k, e in est.items():
            t0 = time.perf_counter()
            e.step(action, obs)
            secs[k] += time.perf_counter() - t0
            r, c, h = e.world_pose(start, h0)
            cell[k][t] = (r, c)
            err[k][t] = abs(r - pv.pos[0]) + abs(c - pv.pos[1])
            exact[k][t] = err[k][t] == 0 and h == pv.heading
            outcomes[k] = e.last_outcome
        if pv.slipped:
            events.append({"t": t, "kind": "forward" if action == FORWARD else "turn", "true": pv.outcome,
                           "nominal": pv.nominal, **{f"est_{k}": outcomes[k] for k in ("two_frame", "legacy_view_check") if k in outcomes}})
    lost_at = int(GATES["lost_error_cells"])
    rows = [{"family": spec["family"], "size": spec["size"], "index": spec["index"], "estimator": k,
             "exact_frac": float(exact[k].mean()), "final_exact": bool(exact[k][-1]), "lost": bool((err[k] >= lost_at).any()),
             "mean_pos_err": float(err[k].mean()), "steps_per_s": steps / max(secs[k], 1e-9),
             **pair_consistency(true_cell, cell[k], int(GATES.get("pair_min_gap", 10)))} for k in est]
    w = int(GATES["recovery_window"])
    for ev in events:
        t = ev["t"]
        ev.update({"family": spec["family"], "index": spec["index"]})
        for k in ("beam_slam", "map_filter"):
            if k in exact:
                ev[f"exact_within_{k}"] = bool(exact[k][t:t + w + 1].any())
    n_err = len(events)
    return rows, events, {"env_steps_per_s": steps / max(t_env, 1e-9), "n_error_events": n_err, "steps": steps}


def pair_consistency(true_cell: np.ndarray, est_cell: np.ndarray, min_gap: int = 10) -> dict:
    """Place consistency over all pairs of steps at least ``min_gap`` apart (protocol amendment A1).

    Truth: same true cell at both steps. Prediction: same estimated cell at both steps. The estimate may
    live in any frame; only its internal consistency is scored."""
    n = len(true_cell)
    i, j = np.triu_indices(n, k=min_gap)
    same_true = (true_cell[i] == true_cell[j]).all(axis=1)
    same_est = (est_cell[i] == est_cell[j]).all(axis=1)
    tp = int((same_true & same_est).sum())
    fp, fn = int((~same_true & same_est).sum()), int((same_true & ~same_est).sum())
    prec, rec = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {"pair_f1": 2 * prec * rec / max(prec + rec, 1e-12), "pair_precision": prec, "pair_recall": rec,
            "pair_positives": int(same_true.sum())}


def _boot(d: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    b = np.array([d[rng.integers(len(d), size=len(d))].mean() for _ in range(n_boot)])
    lo, hi = np.percentile(b, [2.5, 97.5])
    return float(lo), float(hi)


def paired(df: pd.DataFrame, a: str, b: str, metric: str = "exact_frac") -> dict:
    A, B = df[df.estimator == a].set_index("index")[metric], df[df.estimator == b].set_index("index")[metric]
    d = (A - B.loc[A.index]).to_numpy(dtype=float)
    lo, hi = _boot(d)
    return {"a": a, "b": b, "metric": metric, "a_mean": float(A.mean()), "b_mean": float(B.mean()),
            "diff": float(d.mean()), "ci_lo": lo, "ci_hi": hi, "n_mazes": int(len(d))}


def _peak_rss_gb() -> float:
    try:
        import ctypes
        from ctypes import wintypes

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t),
                        ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
                        ("PeakPagefileUsage", ctypes.c_size_t)]

        pmc = PMC()
        pmc.cb = ctypes.sizeof(PMC)
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
        psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
        return pmc.PeakWorkingSetSize / 2**30
    except Exception:  # not Windows
        import resource

        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20


# ----------------------------------------------------------------------------- stages
def cmd_audit(a) -> None:
    t0 = time.time()
    sensor, motion = candidate(a.config)
    d = CFG["dev"]
    rows, events, env_sps = [], [], []
    for spec in dev_mazes()[:a.limit]:
        r, e, info = run_trajectory(spec, sensor, motion, int(d["steps"]), float(d["look_around"]))
        rows += r
        events += e
        env_sps.append(info["env_steps_per_s"])
    out = OUT / "audit"
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows).assign(config=a.config)
    ev = pd.DataFrame(events).assign(config=a.config)
    df.to_csv(out / f"{a.config}_trajectories.csv", index=False)
    ev.to_csv(out / f"{a.config}_events.csv", index=False)
    meta = {"config": a.config, "sensor": vars(sensor), "motion": vars(motion), "n_mazes": int(df["index"].nunique()),
            "steps": int(d["steps"]), "seconds": round(time.time() - t0, 1), "peak_rss_gb": round(_peak_rss_gb(), 3),
            "env_steps_per_s": float(np.median(env_sps)),
            "estimator_steps_per_s": df.groupby("estimator").steps_per_s.median().round(1).to_dict(),
            "config_sha256": hashlib.sha256(CONFIG.read_bytes()).hexdigest()}
    write_json(out / f"{a.config}_meta.json", meta)
    s = df.groupby("estimator")[["exact_frac", "lost", "final_exact", "mean_pos_err", "pair_f1", "pair_precision", "pair_recall"]].mean().round(3)
    print(f"[audit] {a.config}: {meta['n_mazes']} mazes, {len(ev)} motion-error events, {meta['seconds']}s, "
          f"peak {meta['peak_rss_gb']} GB, env {meta['env_steps_per_s']:.0f} steps/s")
    print(s.loc[[e for e in ESTIMATORS if e in s.index]].to_string())


def evaluate(cid: str) -> dict:
    """Apply the registered gate criteria to one audited configuration."""
    out = OUT / "audit"
    df, ev = pd.read_csv(out / f"{cid}_trajectories.csv"), pd.read_csv(out / f"{cid}_events.csv")
    meta = json.loads((out / f"{cid}_meta.json").read_text())
    g = GATES
    det = ev["est_two_frame"] == ev["true"]
    rec_slam = ~det & ev["exact_within_beam_slam"]
    rec_map = ~det & ev["exact_within_map_filter"]
    unresolved = ~det & ~ev["exact_within_map_filter"]
    fam = ev.assign(det=det).groupby("family").det.mean()
    mean = df.groupby("estimator")[["exact_frac", "lost", "final_exact", "mean_pos_err", "pair_f1", "pair_precision", "pair_recall"]].mean()
    lost = mean["lost"]
    res: dict[str, Any] = {
        "config": cid, "n_mazes": meta["n_mazes"], "n_error_events": int(len(ev)),
        "estimators": mean.round(4).to_dict("index"),
        "by_family_exact_frac": df.pivot_table(index="family", columns="estimator", values="exact_frac").round(3).to_dict("index"),
        "by_family_pair_f1": df.pivot_table(index="family", columns="estimator", values="pair_f1").round(3).to_dict("index"),
        "events": {"detected_by_two_frames": float(det.mean()), "detected_by_legacy_check_turns_only":
                   float((ev[ev.kind == "turn"]["est_legacy_view_check"] == ev[ev.kind == "turn"]["true"]).mean()),
                   "recovered_with_history_beam_slam": float(rec_slam.mean()),
                   "recoverable_in_principle_map_filter": float(rec_map.mean()), "unresolved": float(unresolved.mean()),
                   "detected_by_kind": ev.assign(det=det).groupby("kind").det.mean().round(4).to_dict(),
                   "detected_by_family": fam.round(4).to_dict(), "share_by_kind": ev.kind.value_counts(normalize=True).round(3).to_dict()},
        "comparisons": {k: paired(df, *k.split(" - ")) for k in (
            "map_filter - motion_filter", "beam_slam - two_frame", "map_filter - two_frame", "beam_slam - dead_reckoning",
            "two_frame - dead_reckoning", "map_filter - beam_slam", "legacy_view_check - dead_reckoning")},
        "comparisons_pair_f1": {k: paired(df, *k.split(" - "), metric="pair_f1") for k in (
            "beam_slam - dead_reckoning", "beam_slam - two_frame", "two_frame - dead_reckoning", "map_filter - beam_slam",
            "map_filter - two_frame")},
        "cost": {k: meta[k] for k in ("seconds", "peak_rss_gb", "env_steps_per_s", "estimator_steps_per_s")}}
    c = res["comparisons"]
    hist = max((c["beam_slam - two_frame"], c["map_filter - two_frame"]), key=lambda x: x["diff"])
    lo, hi = g["E"]["map_filter_exact_range"]
    mf = float(mean.loc["map_filter", "exact_frac"])
    gates = {
        "B": {"event_recall": float(det.mean()), "max_family_recall": float(fam.max()), "two_frame_lost": float(lost["two_frame"]),
              "pass": bool(det.mean() <= g["B"]["max_event_recall"] and fam.max() <= g["B"]["max_event_recall_family"]
                           and lost["two_frame"] >= g["B"]["min_lost"])},
        "C": {"map_minus_motion": c["map_filter - motion_filter"]["diff"], "history_minus_two_frame": hist["diff"],
              "pass": bool(c["map_filter - motion_filter"]["diff"] >= g["C"]["min_map_minus_motion"]
                           and c["map_filter - motion_filter"]["ci_lo"] > 0
                           and hist["diff"] >= g["C"]["min_history_minus_two_frame"] and hist["ci_lo"] > 0)},
        "D": {"slam_minus_dr": c["beam_slam - dead_reckoning"]["diff"], "slam_minus_two_frame": c["beam_slam - two_frame"]["diff"],
              "slam_lost": float(lost["beam_slam"]), "two_frame_lost": float(lost["two_frame"]),
              "pass": bool(c["beam_slam - dead_reckoning"]["ci_lo"] > 0 and c["beam_slam - two_frame"]["ci_lo"] > 0
                           and lost["beam_slam"] < lost["two_frame"])},
        "Dprime": {"gap_to_map_filter": c["map_filter - beam_slam"]["diff"], "slam_lost": float(lost["beam_slam"]),
                   "pass": bool(c["map_filter - beam_slam"]["diff"] >= g["Dprime"]["min_gap_to_map_filter"]
                                or lost["beam_slam"] >= g["Dprime"]["min_lost"])},
        "E": {"map_filter_exact": mf, "detected_or_recoverable": float((det | rec_map).mean()),
              "class_shares": {"detected": float(det.mean()), "recoverable_not_detected": float(rec_map.mean()),
                               "unresolved": float(unresolved.mean())},
              "pass": bool(lo <= mf <= hi and (det | rec_map).mean() >= g["E"]["min_recoverable"]
                           and min(det.mean(), rec_map.mean(), unresolved.mean()) >= g["E"]["min_class_share"])},
        "F": {"env_steps_per_s": meta["env_steps_per_s"], "slam_steps_per_s": meta["estimator_steps_per_s"]["beam_slam"],
              "seconds": meta["seconds"], "peak_rss_gb": meta["peak_rss_gb"],
              "pass": bool(meta["env_steps_per_s"] >= g["F"]["min_env_steps_per_s"]
                           and meta["estimator_steps_per_s"]["beam_slam"] >= g["F"]["min_slam_steps_per_s"]
                           and meta["seconds"] <= g["F"]["max_seconds"] and meta["peak_rss_gb"] <= g["F"]["max_rss_gb"])},
    }
    res["gates_as_registered"] = gates
    # ---- amendment A1: frame-free measure for map-less estimators; corrected clause of gate E
    a1, cp = g["A1"], res["comparisons_pair_f1"]
    slam_f1 = float(mean.loc["beam_slam", "pair_f1"])
    amended = dict(gates)
    amended["D"] = {"slam_pair_f1": slam_f1, "slam_minus_dr": cp["beam_slam - dead_reckoning"]["diff"],
                    "slam_minus_two_frame": cp["beam_slam - two_frame"]["diff"],
                    "pass": bool(cp["beam_slam - dead_reckoning"]["ci_lo"] > 0 and cp["beam_slam - two_frame"]["ci_lo"] > 0
                                 and slam_f1 >= a1["D"]["min_slam_pair_f1"])}
    amended["Dprime"] = {"pair_gap_to_map_filter": cp["map_filter - beam_slam"]["diff"],
                         "pass": bool(cp["map_filter - beam_slam"]["diff"] >= a1["Dprime"]["min_pair_gap_to_map_filter"])}
    amended["E"] = {"map_filter_exact": mf, "detected_or_recoverable": float((det | rec_map).mean()),
                    "missed_but_recoverable": float(rec_map.mean()),
                    "pass": bool(lo <= mf <= hi and (det | rec_map).mean() >= g["E"]["min_recoverable"]
                                 and rec_map.mean() >= a1["E"]["min_missed_but_recoverable"])}
    res["gates"] = amended
    res["passes_B_C_D_E"] = bool(all(amended[k]["pass"] for k in "BCDE"))
    return res


def cmd_gates(a) -> None:
    done = [c for c in CFG["candidates"] if (OUT / "audit" / f"{c}_meta.json").exists()]
    res = {c: evaluate(c) for c in done}
    default = next((c for c in done if c != "C0" and res[c]["passes_B_C_D_E"]), None)
    summary = {"registered": "docs/PHASE_V_PROTOCOL.md part 1", "config_sha256": hashlib.sha256(CONFIG.read_bytes()).hexdigest(),
               "amendment": "A1 (pair F1 for map-less estimators, flank rule, candidates C5-C7); the result as first "
                            "registered is in docs/phase5_benchmark_gates_registered.json",
               "audited": done, "control_C0_fails_gate_B": (not res["C0"]["gates"]["B"]["pass"]) if "C0" in res else None,
               "default": default, "results": res}
    write_json(OUT / "audit" / "gates.json", summary)
    write_json(Path("docs/phase5_benchmark_gates.json"), summary)
    for c, r in res.items():
        g = r["gates"]
        e = r["events"]
        est = r["estimators"]
        print(f"{c}: " + " ".join(f"{k}={'pass' if v['pass'] else 'FAIL'}" for k, v in g.items()))
        print(f"    pair F1: " + ", ".join(f"{k} {est[k]['pair_f1']:.3f}" for k in ESTIMATORS)
              + f"\n    exact-pose steps: " + ", ".join(f"{k} {est[k]['exact_frac']:.3f}" for k in ESTIMATORS)
              + f"\n    lost: " + ", ".join(f"{k} {est[k]['lost']:.2f}" for k in ESTIMATORS)
              + f"\n    error events {r['n_error_events']}: two-frame detects {e['detected_by_two_frames']:.3f} "
                f"(by kind {e['detected_by_kind']}), +history {e['recovered_with_history_beam_slam']:.3f}, "
                f"recoverable in principle {e['recoverable_in_principle_map_filter']:.3f}, unresolved {e['unresolved']:.3f}")
    print("default configuration:", default)


def cmd_throughput(a) -> None:
    sensor, motion = candidate(a.config)
    spec = dev_mazes()[0]
    maze = make_maze(spec["family"], spec["size"], spec["seed"], spec["landmark_density"], N_TYPES)
    env = PomdpEnv(maze, sensor, motion, seed=1, terminate_on_exit=False, max_steps=10**9)
    rng = np.random.default_rng(0)
    acts = rng.choice(3, size=a.steps, p=[0.6, 0.2, 0.2])
    t0 = time.perf_counter()
    for act in acts:
        env.step(int(act))
    dt = time.perf_counter() - t0
    print(f"{a.steps / dt:.0f} env steps/s ({a.config}, size {spec['size']})")


# ----------------------------------------------------------------------------- part 2: plan, data, profiling
def cmd_pilot(a) -> None:
    """Sample-size planning from the development audit of the default configuration (no protected data)."""
    from labyrinth.pomdp import data as D

    cid = D.bench()["default_candidate"]
    df = pd.read_csv(OUT / "audit" / f"{cid}_trajectories.csv")
    piv = df.pivot(index="index", columns="estimator", values="pair_f1")
    pairs = (("beam_slam", "two_frame"), ("map_filter", "beam_slam"), ("beam_slam", "dead_reckoning"))
    sds = {f"{x} - {y}": float((piv[x] - piv[y]).std(ddof=1)) for x, y in pairs}
    plan_sd = float(a.planning_sd)
    sizes = {int(n): {"ci_half_width": float(1.96 * plan_sd / np.sqrt(n)), "detectable_80pct_power": float(2.8 * plan_sd / np.sqrt(n)),
                      "navigation_success_half_width_sd0.39": float(1.96 * 0.39 / np.sqrt(n))} for n in (200, 600)}
    res = {"source": f"development audit, configuration {cid}, {len(piv)} mazes, one trajectory each",
           "measure": "place-consistency F1 (pair F1)", "sd_of_paired_differences": sds,
           "per_maze_sd": piv.std(ddof=1).round(4).to_dict(), "planning_sd": plan_sd, "sizes": sizes,
           "beam_slam_catastrophic_share_f1_below_0.30": float((piv["beam_slam"] < 0.30).mean())}
    D.write_json(Path("docs/phase5_pilot.json"), res)
    print(json.dumps(res, indent=1))


def cmd_manifest(a) -> None:
    from labyrinth.pomdp import data as D

    if D.MANIFEST.exists() and not a.force:
        raise SystemExit(f"{D.MANIFEST} exists; it is frozen (use --force only before any dataset or model exists)")
    man = D.build_manifest()
    for name, st in man["sets"].items():
        fams = pd.Series([m["family"] for m in st["mazes"]]).value_counts().to_dict()
        print(f"[manifest] {name}: {len(st['mazes'])} mazes {fams} steps={st['steps']} protected={st['protected']} "
              f"condition={st['condition']}")
    n = sum(len(st["mazes"]) for st in man["sets"].values())
    print(f"{n} mazes, none shared with {man['n_prior_fingerprints']} earlier fingerprints; sha256 {D.sha256(D.MANIFEST)}")


def cmd_build_data(a) -> None:
    from labyrinth.pomdp import data as D

    for name in a.sets:
        info = D.build_set(name)
        print(f"[data] {name}: {info['n_trajectories']} trajectories, {info['frames']} frames, "
              f"motion-error rate {info['motion_error_rate']:.4f}, {info['seconds']}s", flush=True)


def cmd_profile(a) -> None:
    """Time forward + backward passes of the first model on real batches. Trains nothing that is kept."""
    import torch

    from labyrinth.pomdp import data as D
    from labyrinth.pomdp.nbn import NBN, outcome_loss

    t_all = time.time()
    d = D.load_set("train")
    n_traj, frames = d["view"].shape[:2]
    res: dict[str, Any] = {"train_trajectories": int(n_traj), "frames_per_trajectory": int(frames), "batch": a.batch,
                           "torch": torch.__version__, "cuda": torch.cuda.is_available()}
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    torch.set_num_threads(2)
    rng = np.random.default_rng(0)
    for mode, k in (("gru", None), ("two_frame", None), ("gru", 30), ("gru", 8)):
        for dev in devices:
            torch.manual_seed(0)
            model = NBN(mode=mode).to(dev)
            opt = torch.optim.Adam(model.parameters(), lr=1e-3)
            times, losses = [], []
            for it in range(a.iters + 1):
                idx = rng.choice(n_traj, size=a.batch, replace=False)
                t0 = time.perf_counter()
                view = torch.from_numpy(d["view"][idx]).to(dev)
                act = torch.from_numpy(d["prev_action"][idx]).to(dev)
                rep_ = torch.from_numpy(d["moved"][idx].astype(np.int64)).to(dev)
                y = torch.from_numpy(d["outcome"][idx].astype(np.int64)).to(dev)
                logits = model(view, act, rep_)[0] if k is None else model.forward_window(view, act, rep_, k)
                loss = outcome_loss(logits, y)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                if dev == "cuda":
                    torch.cuda.synchronize()
                if it:                      # the first iteration includes start-up costs
                    times.append(time.perf_counter() - t0)
                losses.append(float(loss))
            name = mode if k is None else f"gru_k{k}"
            sec = float(np.median(times))
            res[f"{name}|{dev}"] = {"parameters": model.n_parameters(), "seconds_per_batch": round(sec, 4),
                                    "seconds_per_epoch": round(sec * n_traj / a.batch, 1), "first_loss": round(losses[0], 4),
                                    "last_loss": round(losses[-1], 4),
                                    "cuda_peak_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1) if dev == "cuda" else 0.0}
            print(f"[profile] {name} on {dev}: {model.n_parameters()} parameters, {sec * 1000:.0f} ms/batch, "
                  f"{sec * n_traj / a.batch:.0f} s/epoch, loss {losses[0]:.3f} -> {losses[-1]:.3f}", flush=True)
            del model, opt
            if time.time() - t_all > a.max_seconds:
                break
    res["peak_rss_gb"] = round(_peak_rss_gb(), 3)
    res["seconds"] = round(time.time() - t_all, 1)
    write_json(OUT / "profile.json", res)
    print(f"peak RSS {res['peak_rss_gb']} GB, total {res['seconds']}s")


TRAINING = Path("configs/phase5_training.yaml")


def cmd_train(a) -> None:
    """Registered training runs in priority order (protocol 7.8). Resumable; stops at the wall-clock limit."""
    import torch

    from labyrinth.pomdp import data as D
    from labyrinth.pomdp.train import train_run

    cfg = yaml.safe_load(TRAINING.read_text(encoding="utf-8"))
    device = cfg["budget"]["device"] if torch.cuda.is_available() else "cpu"
    minutes = float(a.budget_minutes if a.budget_minutes is not None else cfg["budget"]["wall_clock_minutes"])
    deadline = time.time() + 60 * minutes
    train, val = D.load_set("train"), D.load_set("val")
    rows, t0 = [], time.time()
    print(f"[train] device {device}, limit {minutes:.0f} min, training config {D.sha256(TRAINING)[:12]}", flush=True)
    for tag in (a.runs or list(cfg["runs"])):
        spec = cfg["runs"][tag]
        for seed in spec["seeds"]:
            if time.time() > deadline:
                rows.append({"tag": tag, "seed": seed, "status": "not started"})
                continue
            rows.append(train_run(tag, int(seed), spec, cfg, OUT / "runs", device=device, deadline=deadline, train=train, val=val))
            pd.DataFrame(rows).drop(columns=["best_metrics"], errors="ignore").to_csv(OUT / "runs" / "summary.csv", index=False)
    df = pd.DataFrame(rows)
    df.drop(columns=["best_metrics"], errors="ignore").to_csv(OUT / "runs" / "summary.csv", index=False)
    write_json(OUT / "runs" / "summary.json", {"training_sha256": D.sha256(TRAINING), "device": device, "limit_minutes": minutes,
                                                 "wall_clock_minutes": round((time.time() - t0) / 60, 1),
                                                 "peak_rss_gb": round(_peak_rss_gb(), 3), "runs": rows})
    print(df[[c for c in ("tag", "seed", "status", "epochs", "best_epoch", "best_val_nll", "seconds") if c in df]].to_string(index=False))
    print(f"wall-clock {(time.time() - t0) / 60:.1f} min, peak RSS {_peak_rss_gb():.2f} GB")


def trained_runs() -> dict[str, list[int]]:
    """Runs that finished inside the training limit (status 'done'), by tag."""
    out: dict[str, list[int]] = {}
    for f in sorted((OUT / "runs").glob("*/summary.json")):
        sm = json.loads(f.read_text())
        if sm["status"] == "done":
            out.setdefault(sm["tag"], []).append(int(sm["seed"]))
    return out


def model_logps(d: dict, tags: list[str] | None = None, device: str | None = None) -> tuple[dict[str, np.ndarray], dict]:
    """Motion log-posteriors of every finished run on the agent-visible arrays of ``d``."""
    import torch

    from labyrinth.pomdp.nbn import load_model
    from labyrinth.pomdp.train import predict

    cfg = yaml.safe_load(TRAINING.read_text(encoding="utf-8"))
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    visible = {k: d[k] for k in ("view", "prev_action", "moved")}
    logps, models = {}, {}
    for tag, seeds in trained_runs().items():
        if tags is not None and tag not in tags:
            continue
        for seed in seeds:
            model, _ = load_model(OUT / "runs" / f"{tag}_s{seed}" / "best.pt", device)
            logps[f"{tag}_s{seed}"] = predict(model, visible, cfg["runs"][tag].get("window"), device)
            models[f"{tag}_s{seed}"] = model
    return logps, models


def cmd_evaluate(a) -> None:
    """Every system on a stored, non-protected set. Writes per-trajectory rows; prints means."""
    from labyrinth.pomdp import data as D
    from labyrinth.pomdp import evaluate as E
    from labyrinth.pomdp.train import outcome_metrics

    t0 = time.time()
    if D.manifest()["sets"][a.set]["protected"]:
        raise SystemExit("protected sets are evaluated only by the final evaluation, after the freeze")
    d = D.load_set(a.set)
    if a.limit:
        d = {k: v[:a.limit] for k, v in d.items()}
    sensor, motion = D.condition(D.manifest()["sets"][a.set]["condition"])
    logps, models = model_logps(d)
    est = CFG["estimators"]
    beam_models = [k for k in logps if k.startswith("nbn_s")] if a.beam_seeds is None else [f"nbn_s{s}" for s in a.beam_seeds]
    mazes = None
    if a.map_filter:
        man = D.maze_set(a.set)
        metas = pd.read_csv(Path(D.bench()["data_root"]) / a.set / "trajectories.csv")
        rows_by_index = {m["index"]: m for m in man["mazes"]}
        mazes = [(D.build_maze(rows_by_index[int(mi)]), tuple(int(v) for v in d["pos"][i, 0]), int(d["heading"][i, 0]))
                 for i, mi in enumerate(metas.maze_index[:len(d["view"])])]

    def progress(i, n):
        if i % 25 == 0 or i == n:
            print(f"[evaluate] {a.set}: {i}/{n} trajectories ({time.time() - t0:.0f}s)", flush=True)

    rows = E.evaluate_arrays(d, sensor, motion, logps, alphas=tuple(a.alphas), beam_models=beam_models, mazes=mazes,
                             min_gap=int(GATES.get("pair_min_gap", 10)), beam=est["beam_slam"], two_frame=est["two_frame"],
                             n_types=N_TYPES, progress=progress)
    out = OUT / "eval"
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows).assign(set=a.set)
    df.to_csv(out / f"{a.set}.csv", index=False)
    extra = {"set": a.set, "n_trajectories": int(len(d["view"])), "seconds": round(time.time() - t0, 1),
             "classifier": {k: outcome_metrics(v, d) for k, v in logps.items()},
             "calibration": {k: {kk: vv for kk, vv in E.ece(v, d["outcome"]).items() if kk != "bins"} for k, v in logps.items()}}
    if a.history_controls:
        extra["history_controls"] = {k: E.history_controls(m, d) for k, m in models.items() if k.startswith("nbn_s")}
    write_json(out / f"{a.set}_models.json", extra)
    print(E.summarize(rows).round(4).to_string())
    print(f"saved {out / (a.set + '.csv')} ({extra['seconds']}s)")


def cmd_select(a) -> None:
    """Protocol 7.7: alpha for `nbn_beam` (model seed 0) and the final neural system, both on `val`."""
    df = pd.read_csv(OUT / "eval" / "val.csv")
    mean = df.groupby("system").pair_f1.mean()
    alphas = {s: v for s, v in mean.items() if s.startswith("nbn_beam:nbn_s0:")}
    if not alphas:
        raise SystemExit("no nbn_beam results for model seed 0 in the validation evaluation")
    best = max(alphas, key=alphas.get)
    alpha = float(best.rsplit(":a", 1)[1])
    seeds = trained_runs().get("nbn", [])
    track = float(np.mean([mean[f"nbn_track:nbn_s{s}"] for s in seeds]))
    have = [s for s in seeds if f"nbn_beam:nbn_s{s}:a{alpha:g}" in mean]
    beam = float(np.mean([mean[f"nbn_beam:nbn_s{s}:a{alpha:g}"] for s in have])) if len(have) == len(seeds) else None
    sel = {"alpha": alpha, "alpha_candidates_val_pair_f1_seed0": {k: float(v) for k, v in alphas.items()},
           "nbn_seeds": seeds, "val_pair_f1": {"nbn_track": track, "nbn_beam": beam, "beam_slam": float(mean["beam_slam"]),
                                               "two_frame": float(mean["two_frame"]), "dead_reckoning": float(mean["dead_reckoning"])},
           "final_system": None if beam is None else ("nbn_beam" if beam > track else "nbn_track"),
           "rule": "alpha: higher mean val pair F1 with model seed 0; final: higher mean val pair F1 over seeds"}
    write_json(OUT / "selection.json", sel)
    print(json.dumps(sel, indent=1))
    if beam is None:
        print("nbn_beam at the selected alpha is missing for some seeds: run `evaluate --set val --alphas", alpha, "`")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="labyrinth.phase5")
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("audit"); q.add_argument("--config", required=True, choices=list(CFG["candidates"]))
    q.add_argument("--limit", type=int, default=None); q.set_defaults(fn=cmd_audit)
    sub.add_parser("gates").set_defaults(fn=cmd_gates)
    q = sub.add_parser("throughput"); q.add_argument("--config", default="C2"); q.add_argument("--steps", type=int, default=5000)
    q.set_defaults(fn=cmd_throughput)
    q = sub.add_parser("pilot"); q.add_argument("--planning-sd", type=float, default=0.30); q.set_defaults(fn=cmd_pilot)
    q = sub.add_parser("manifest"); q.add_argument("--force", action="store_true"); q.set_defaults(fn=cmd_manifest)
    q = sub.add_parser("build-data"); q.add_argument("--sets", nargs="+", default=["train", "val", "val_long"])
    q.set_defaults(fn=cmd_build_data)
    q = sub.add_parser("profile"); q.add_argument("--batch", type=int, default=16); q.add_argument("--iters", type=int, default=6)
    q.add_argument("--max-seconds", type=float, default=90.0); q.set_defaults(fn=cmd_profile)
    q = sub.add_parser("train"); q.add_argument("--runs", nargs="+", default=None)
    q.add_argument("--budget-minutes", type=float, default=None); q.set_defaults(fn=cmd_train)
    q = sub.add_parser("evaluate"); q.add_argument("--set", default="val"); q.add_argument("--limit", type=int, default=None)
    q.add_argument("--alphas", type=float, nargs="*", default=[0.5, 1.0]); q.add_argument("--beam-seeds", type=int, nargs="*", default=None)
    q.add_argument("--map-filter", action="store_true"); q.add_argument("--history-controls", action="store_true")
    q.set_defaults(fn=cmd_evaluate)
    sub.add_parser("select").set_defaults(fn=cmd_select)
    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
