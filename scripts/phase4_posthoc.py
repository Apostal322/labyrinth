"""POST-HOC diagnostics for Phase IV. Nothing here is pre-registered.

Every command that runs episodes uses training, validation or Phase III development data only. The
script refuses to run with LABYRINTH_NAV_TEST=1, so it cannot load a Phase IV test set. `paired` only
reads the stored result files of the frozen test. All output goes below experiments/phase4/posthoc/;
frozen.json, the registered runs and the test results are never modified.

    python scripts/phase4_posthoc.py nostart --budget 1200   # train nse_nostart (hard cap: wrap in `timeout 1200`)
    python scripts/phase4_posthoc.py val-policies            # per-episode validation results of the registered models
    python scripts/phase4_posthoc.py exit-shift              # same policies, exit moved (uniform / near half)
    python scripts/phase4_posthoc.py shortcut                # what the exit-aware teacher's labels encode
    python scripts/phase4_posthoc.py view-check              # why the consecutive-view turn check works
    python scripts/phase4_posthoc.py phase3-retro            # the same check on Phase III development trajectories
    python scripts/phase4_posthoc.py paired                  # paired episode-level statistics on the stored test results
    python scripts/phase4_posthoc.py summary                 # paired statistics of the post-hoc runs -> docs/phase4_posthoc_analysis.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from labyrinth import phase4 as P  # noqa: E402
from labyrinth.environments.generator import generate_maze  # noqa: E402
from labyrinth.environments.maze import bfs_distances  # noqa: E402
from labyrinth.environments.simulator import FORWARD, LEFT, RIGHT  # noqa: E402
from labyrinth.navigation.agent import NavAgent, turn_slipped  # noqa: E402
from labyrinth.navigation.env import NavEnv  # noqa: E402
from labyrinth.navigation.explore import Nearest, Utility  # noqa: E402

POST = P.OUT / "posthoc"
SEEDS = [int(s) for s in P.TRAIN["seeds"]]
START_FEATS = [3, 4, 5]   # candidate-from-start, agent-from-start, their difference
EXIT_CONDITIONS = ("registered", "uniform", "near")


def _frozen() -> dict:
    return json.loads((P.OUT / "frozen.json").read_text())


def _nofar() -> Utility:
    """The tuned utility rule with its start-distance term switched off (w_far = 0)."""
    w = _frozen()["utility_weights"]
    return Utility(w["w_gain"], 0.0, w["w_turn"])


# ----------------------------------------------------------------------------- exit relocation
def exit_pool(maze, cond: str) -> list[tuple[int, int]]:
    cells = [tuple(int(v) for v in p) for p in np.argwhere(maze.grid == 0) if p[0] % 2 == 1 and p[1] % 2 == 1]
    cells = [p for p in cells if p != tuple(maze.start)]
    if cond == "uniform":
        return cells
    dist = bfs_distances(maze.grid, tuple(maze.start))
    thr = max(1, int(0.5 * int(dist.max())))            # the generator's far-half threshold
    near = [p for p in cells if dist[p] < thr]
    return near or cells


def make_env_cond(spec: dict, cond: str, slip: float = P.SLIP, dropout: float | None = None, cls=NavEnv) -> NavEnv:
    maze = generate_maze(spec["size"], spec["generator"], spec["seed"], landmark_density=spec["landmark_density"])
    if cond != "registered":
        pool = exit_pool(maze, cond)
        rng = np.random.default_rng([int(spec["env_seed"]), 31337, EXIT_CONDITIONS.index(cond)])
        maze.goal = pool[int(rng.integers(len(pool)))]
    d = float(P.CFG["environment"]["dropout"]) if dropout is None else float(dropout)
    return cls(maze, turn_slip=slip, budget_factor=P.BUDGET, seed=spec["env_seed"], theme=spec["theme"], dropout=d)


def exit_fraction(spec: dict, cond: str) -> float:
    env = make_env_cond(spec, cond)
    dist = bfs_distances(env.maze.grid, tuple(env.maze.start))
    return float(dist[tuple(env.maze.goal)] / max(int(dist.max()), 1))


class patched_env:
    """Temporarily replace phase4.make_env (rollout looks it up at call time)."""

    def __init__(self, fn):
        self.fn = fn

    def __enter__(self):
        self.old, P.make_env = P.make_env, self.fn

    def __exit__(self, *exc):
        P.make_env = self.old


# ----------------------------------------------------------------------------- nostart (post-hoc training)
def cmd_nostart(a) -> None:
    """Train nse_nostart exactly as registered (teacher, rounds, hyper-parameters, seeds), validation only.

    Seeds advance round by round (round 0 for every seed, then round 1, ...), so a cut-off leaves the
    seeds balanced. A step is started only if the remaining budget covers it."""
    from labyrinth.navigation.ranker import ExitAwareTeacher, NeuralPolicy

    t_start = time.time()
    out = POST / "nostart"
    out.mkdir(parents=True, exist_ok=True)
    spec = P.TAGS["nse_nostart"]
    fmask, rounds = spec["feature_mask"], int(spec["rounds"])
    pose, env_ref = P.policy_pose(), [None]
    D0, _ = P.collect("train", ExitAwareTeacher(env_ref), env_ref, None)
    V0, _ = P.collect("val", ExitAwareTeacher(env_ref), env_ref, None)
    state = {s: {"D": list(D0), "V": list(V0), "pol": None, "alive": True} for s in a.seeds}
    log, episodes, skipped, last_step = [], [], [], 60.0
    for rnd in range(rounds + 1):
        for seed in a.seeds:
            st = state[seed]
            left = a.budget - (time.time() - t_start)
            need = max(1.35 * last_step + 20, 110.0 if rnd else 60.0)
            if not st["alive"] or left < need:
                st["alive"] = False
                skipped.append({"seed": seed, "round": rnd, "seconds_left": round(left, 1), "seconds_needed": round(need, 1)})
                continue
            t0 = time.time()
            if rnd > 0:   # DAgger: the previous student drives, the teacher labels
                Dn, _ = P.collect("train", st["pol"], env_ref, None)
                Vn, _ = P.collect("val", st["pol"], env_ref, None)
                st["D"] += Dn
                st["V"] += Vn
            model, m = P.fit_ranker(st["D"], st["V"], seed, fmask)
            st["pol"] = NeuralPolicy(model, f"nse_nostart_r{rnd}")
            agent, images = P.build_agent(st["pol"], pose, seed, None, env_ref)
            rows = P.rollout("val", "nse_nostart", agent, env_ref=env_ref, images=images, extra={"seed": seed, "round": rnd})
            ev = pd.DataFrame(rows)
            last_step = time.time() - t0
            rec = {"tag": "nse_nostart", "seed": seed, "round": rnd, "n_labels": len(st["D"]), "val_top1": m["val_top1"],
                   "val_top1_of_nearest": m["val_top1_of_nearest"], "val_loss": m["val_loss"], "epochs": m["epochs"],
                   "val_steps_norm": float(ev.steps_norm.mean()), "val_success": float(ev.success.mean()),
                   "step_s": round(last_step, 1), "elapsed_total_s": round(time.time() - t_start, 1)}
            log.append(rec)
            episodes += rows
            P.save_ranker(model, out / f"s{seed}_round{rnd}.pt", {**rec, "feature_mask": fmask, "posthoc": True})
            pd.DataFrame(log).to_csv(out / "train_log.csv", index=False)
            P.save(episodes, out / "val_episodes.csv")
            print(f"[posthoc nostart] s{seed} round {rnd}: labels={rec['n_labels']} val_top1={rec['val_top1']:.3f} "
                  f"(nearest {rec['val_top1_of_nearest']:.3f}) val steps/n={rec['val_steps_norm']:.3f} "
                  f"succ={rec['val_success']:.2f} step={rec['step_s']}s total={rec['elapsed_total_s']}s", flush=True)
            P._json(out / "run.json", {"budget_s": a.budget, "elapsed_s": round(time.time() - t_start, 1), "skipped": skipped,
                                       "registered_rounds": rounds, "seeds": a.seeds, "pose": pose, "feature_mask": fmask})
    P._json(out / "run.json", {"budget_s": a.budget, "elapsed_s": round(time.time() - t_start, 1), "skipped": skipped,
                               "registered_rounds": rounds, "seeds": a.seeds, "pose": pose, "feature_mask": fmask,
                               "finished": True})
    print(f"[posthoc nostart] done in {time.time() - t_start:.0f}s; skipped steps: {len(skipped)}", flush=True)


# ----------------------------------------------------------------------------- per-episode validation results
def cmd_val_policies(a) -> None:
    """Re-run the registered models on the validation mazes and keep every episode (the training log kept only means)."""
    env_ref, pose = [None], P.policy_pose()
    log = P.train_log()
    rows, check = [], []
    for tag in ("nse", "nse_im"):
        for seed in SEEDS:
            for rnd in sorted(log[(log.tag == tag) & (log.seed == seed)]["round"].unique()):
                agent, images = P.build_agent(P.nse_policy(tag, seed, int(rnd)), pose, seed, None, env_ref)
                r = P.rollout("val", tag, agent, env_ref=env_ref, images=images, extra={"seed": seed, "round": int(rnd)})
                rows += r
                logged = float(log[(log.tag == tag) & (log.seed == seed) & (log["round"] == rnd)].val_steps_norm.iloc[0])
                now = float(pd.DataFrame(r).steps_norm.mean())
                check.append({"tag": tag, "seed": seed, "round": int(rnd), "logged": logged, "rerun": now, "abs_diff": abs(now - logged)})
                print(f"[val] {tag}_s{seed} round {rnd}: steps/n={now:.4f} (training log {logged:.4f})", flush=True)
                P.save(rows, POST / "val_policies.csv")
    agent, images = P.build_agent(_nofar(), pose, 0, None, env_ref)
    rows += P.rollout("val", "utility_nofar", agent, env_ref=env_ref, images=images, extra={"seed": -1, "round": -1})
    base = pd.read_csv(P.OUT / "baselines" / "val.csv")
    base = base[base.method.isin(["nearest", "dfs", "utility_tuned"])].assign(seed=-1, round=-1)
    df = pd.concat([pd.DataFrame(rows), base], ignore_index=True)
    df.to_csv(POST / "val_policies.csv", index=False)
    P._json(POST / "val_policies_reproduction.json", {"max_abs_diff_steps_norm": max(c["abs_diff"] for c in check), "runs": check})
    print("max |rerun - training log| in steps/n:", max(c["abs_diff"] for c in check))


# ----------------------------------------------------------------------------- exit placement shift
def cmd_exit_shift(a) -> None:
    """Same validation mazes, same policies, exit moved: uniform over cells, or restricted to the near half."""
    env_ref, pose, fr = [None], P.policy_pose(), _frozen()
    rows, meta = [], []
    for cond in a.conditions:
        for spec in P.maze_set("val"):
            meta.append({"cond": cond, "index": spec["index"], "exit_frac": exit_fraction(spec, cond)})
        with patched_env(lambda spec, slip=P.SLIP, images=False, c=cond: make_env_cond(spec, c, slip)):
            jobs = [("nearest", Nearest(), -1), ("utility_tuned", P.handcrafted("utility_tuned"), -1), ("utility_nofar", _nofar(), -1)]
            jobs += [("nse", P.nse_policy("nse", s), s) for s in SEEDS] + [("nse_bc", P.nse_policy("nse", s, 0), s) for s in SEEDS]
            for name, pol, seed in jobs:
                t0 = time.time()
                agent, images = P.build_agent(pol, pose, max(seed, 0), None, env_ref)
                r = P.rollout("val", name, agent, env_ref=env_ref, images=images, extra={"seed": seed, "cond": cond})
                rows += r
                d = pd.DataFrame(r)
                print(f"[exit-shift] {cond} {name} seed={seed}: steps/n={d.steps_norm.mean():.3f} succ={d.success.mean():.2f} "
                      f"({time.time() - t0:.0f}s)", flush=True)
                P.save(rows, POST / "exit_shift.csv")
    pd.DataFrame(meta).to_csv(POST / "exit_shift_exit_frac.csv", index=False)
    print("frozen rounds used for nse:", fr["nse"]["nse"])


# ----------------------------------------------------------------------------- what the teacher's labels encode
def _teacher_decisions(set_name: str, cond: str) -> list[dict]:
    from labyrinth.navigation.ranker import ExitAwareTeacher, teacher_costs

    env_ref, recs = [None], []
    util = P.handcrafted("utility_tuned")

    def label(rec, env):
        rec["teacher"] = int(np.argmin(teacher_costs(rec["cells"], env)))

    for spec in P.maze_set(set_name):
        env = make_env_cond(spec, cond)
        env_ref[0] = env
        NavAgent(ExitAwareTeacher(env_ref), pose="oracle", recorder=recs, label_policy=util).run(env, on_decision=label)
    return [r for r in recs if len(r["cells"]) > 1]


def cmd_shortcut(a) -> None:
    """On teacher-driven decision states: how often does the exit-aware teacher's choice coincide with simple
    agent-visible rules, and how much do the trained rankers rely on the distance-from-start inputs?"""
    import torch

    def choose(model, recs, mode=None, mean=None):
        out = []
        with torch.no_grad():
            for r in recs:
                x = r["feats"].copy()
                if mode == "zero":
                    x[:, START_FEATS] = 0.0
                elif mode == "mean":      # removes every between-candidate difference in distance from the start
                    x[:, 3], x[:, 4], x[:, 5] = mean[0], mean[1], mean[0] - mean[1]
                s = model(torch.from_numpy(x)[None], torch.ones(1, len(x), dtype=torch.bool))[0].numpy()
                out.append(int(np.argmax(s)))
        return np.array(out)

    models = {f"nse_s{s}": P.nse_policy("nse", s).model for s in SEEDS}
    models |= {f"nse_bc_s{s}": P.nse_policy("nse", s, 0).model for s in SEEDS}
    res = {}
    for set_name in a.sets:
        for cond in EXIT_CONDITIONS:
            recs = _teacher_decisions(set_name, cond)
            t = np.array([r["teacher"] for r in recs])
            far = np.array([int(np.argmax(r["feats"][:, 3])) for r in recs])
            util = np.array([r["label"] for r in recs])
            d_start = np.array([r["feats"][r["teacher"], 3] - r["feats"][0, 3] for r in recs]) * 20   # cells
            differ = t != 0
            mean = (float(np.mean([r["feats"][:, 3].mean() for r in recs])), float(np.mean([r["feats"][0, 4] for r in recs])))
            row = {"n_decisions": len(recs), "mean_candidates": float(np.mean([len(r["cells"]) for r in recs])),
                   "teacher_is_nearest": float((t == 0).mean()), "teacher_is_farthest_from_start": float((t == far).mean()),
                   "nearest_is_farthest_from_start": float((far == 0).mean()),
                   "teacher_is_utility_tuned": float((t == util).mean()),
                   "when_teacher_differs_from_nearest": {
                       "n": int(differ.sum()), "teacher_farther_from_start": float((d_start[differ] > 0).mean()),
                       "teacher_closer_to_start": float((d_start[differ] < 0).mean()),
                       "mean_extra_distance_from_start_cells": float(d_start[differ].mean())},
                   "models": {}}
            for name, model in models.items():
                c = choose(model, recs)
                cz, cm = choose(model, recs, "zero"), choose(model, recs, "mean", mean)
                row["models"][name] = {"agree_teacher": float((c == t).mean()), "is_nearest": float((c == 0).mean()),
                                       "is_farthest_from_start": float((c == far).mean()),
                                       "agree_teacher_start_feats_zeroed": float((cz == t).mean()),
                                       "choice_changes_start_feats_zeroed": float((cz != c).mean()),
                                       "agree_teacher_start_feats_mean": float((cm == t).mean()),
                                       "choice_changes_start_feats_mean": float((cm != c).mean())}
            res[f"{set_name}|{cond}"] = row
            m = pd.DataFrame(row["models"]).T.mean()
            print(f"[shortcut] {set_name} exit={cond}: n={row['n_decisions']} teacher=nearest {row['teacher_is_nearest']:.3f} "
                  f"teacher=farthest-from-start {row['teacher_is_farthest_from_start']:.3f} "
                  f"(nearest=farthest {row['nearest_is_farthest_from_start']:.3f}) | models: agree {m['agree_teacher']:.3f}, "
                  f"changes when start features are mean-imputed {m['choice_changes_start_feats_mean']:.3f}", flush=True)
            P._json(POST / "shortcut.json", res)


# ----------------------------------------------------------------------------- consecutive-view check
class RecEnv(NavEnv):
    """NavEnv that records (previous view, new view, action, slipped, moved) for every step. Scoring only."""

    log: list = []

    def reset(self) -> dict:
        obs = super().reset()
        self._last_view = obs["view"]
        return obs

    def step(self, action: int):
        prev = self._last_view
        out = super().step(action)
        RecEnv.log.append((prev, out[0]["view"], int(action), bool(self._slipped), bool(out[0]["moved"])))
        self._last_view = out[0]["view"]
        return out


def _agree(a: np.ndarray, b: np.ndarray, mask: np.ndarray | None = None) -> tuple[int, int]:
    """(agreeing cells, mutually known cells) between two views, optionally inside a mask."""
    both = (a != 0) & (b != 0)
    if mask is not None:
        both &= mask
    return int((a[both] == b[both]).sum()), int(both.sum())


def check_stats(log: list) -> dict:
    front = np.zeros((7, 7), dtype=bool)
    front[:4] = True                                    # rows ahead of the agent plus its own row: a 180-degree sensor
    n = dict(turns=0, slips=0, tp=0, fn=0, fp=0, ties=0, tie_slips=0)
    alt = {k: dict(tp=0, fn=0, fp=0, undecided=0) for k in ("rate_full_view", "rate_front_half_view")}

    def tally(key, agree_same, n_same, agree_rot, n_rot, slipped):
        # agreement RATE on mutually known cells (robust to dropout); no overlap or equal rates: trust the report
        if not (n_same and n_rot) or agree_same / n_same == agree_rot / n_rot:
            alt[key]["undecided"] += 1
            pred = False
        else:
            pred = agree_same / n_same > agree_rot / n_rot
        alt[key]["tp"] += pred and slipped
        alt[key]["fn"] += (not pred) and slipped
        alt[key]["fp"] += pred and not slipped
    m_ok, m_slip = [], []
    fwd = dict(moves=0, ambiguous=0, detector_wrong=0, blocked=0, blocked_wrong=0)
    for pv, v, act, slipped, moved in log:
        if act in (LEFT, RIGHT):
            k = -1 if act == LEFT else 1
            rot = np.rot90(pv, k=k)
            same, rotated = int((v == pv).sum()), int((v == rot).sum())
            pred = turn_slipped(pv, v, act)
            n["turns"] += 1
            n["slips"] += slipped
            n["tp"] += pred and slipped
            n["fn"] += (not pred) and slipped
            n["fp"] += pred and not slipped
            n["ties"] += same == rotated
            n["tie_slips"] += (same == rotated) and slipped
            (m_slip if slipped else m_ok).append((same - rotated) if slipped else (rotated - same))
            # the same test with a forward-facing half view: old and new views overlap only in one quadrant
            tally("rate_full_view", *_agree(v, pv), *_agree(v, rot), slipped)
            tally("rate_front_half_view", *_agree(v, pv, front), *_agree(v, rot, front & np.rot90(front, k=k)), slipped)
        elif act == FORWARD:
            a_stay, n_stay = _agree(v, pv)
            a_shift, n_shift = _agree(v[1:], pv[:-1])   # after one step forward the old view appears one row lower
            if moved:
                fwd["moves"] += 1
                fwd["ambiguous"] += (a_stay == n_stay)   # an unmoved agent would have seen nothing inconsistent
                fwd["detector_wrong"] += (a_stay / max(n_stay, 1)) >= (a_shift / max(n_shift, 1))
            else:
                fwd["blocked"] += 1
                fwd["blocked_wrong"] += (a_shift / max(n_shift, 1)) > (a_stay / max(n_stay, 1))
    q = lambda x: [float(v) for v in np.percentile(x, [0, 1, 50])] if len(x) else []  # noqa: E731
    return {**n, "recall": n["tp"] / max(n["slips"], 1), "precision": n["tp"] / max(n["tp"] + n["fp"], 1),
            "margin_cells_true_turn_min_p1_median": q(m_ok), "margin_cells_slip_min_p1_median": q(m_slip),
            "alternative_checks": {k: {**c, "recall": c["tp"] / max(n["slips"], 1), "precision": c["tp"] / max(c["tp"] + c["fp"], 1)}
                                   for k, c in alt.items()},
            "forward": {**fwd, "ambiguous_frac": fwd["ambiguous"] / max(fwd["moves"], 1),
                        "two_frame_move_detector_error_on_moves": fwd["detector_wrong"] / max(fwd["moves"], 1),
                        "two_frame_move_detector_error_on_bumps": fwd["blocked_wrong"] / max(fwd["blocked"], 1)}}


def cmd_view_check(a) -> None:
    """(1) closed-loop cost of dr / vo / true pose at several slip rates, (2) accuracy of the two-frame turn
    check, its margin and its behaviour under heavier cell dropout or a forward-only field of view,
    (3) how often a forward move would be undetectable from two frames (the analogous check for translation)."""
    env_ref, rows, det = [None], [], {}
    for slip in a.slips:
        for pose in ("dr", "vo", "true_pose(priv)"):
            agent, images = P.build_agent(Nearest(), pose, 0, None, env_ref)
            r = P.rollout("val", pose, agent, slip, env_ref, images, extra={"dropout": float(P.CFG["environment"]["dropout"])})
            rows += r
            d = pd.DataFrame(r)
            print(f"[view-check] p={slip} {pose}: steps/n={d.steps_norm.mean():.3f} succ={d.success.mean():.2f} "
                  f"loc_fail={d.loc_fail.mean():.2f} heading_err_frac={d.heading_err_frac.mean():.4f}", flush=True)
    for slip, dropout in [(s, None) for s in a.slips] + [(P.SLIP, d) for d in a.dropouts]:
        RecEnv.log = []
        with patched_env(lambda spec, slip_=P.SLIP, images=False, d=dropout: make_env_cond(spec, "registered", slip_, d, RecEnv)):
            agent, _ = P.build_agent(Nearest(), "vo", 0, None, env_ref)
            r = P.rollout("val", "vo", agent, slip, env_ref, False)
            if dropout is not None:
                agent, _ = P.build_agent(Nearest(), "true_pose(priv)", 0, None, env_ref)
                n_vo = len(RecEnv.log)
                r2 = P.rollout("val", "true_pose(priv)", agent, slip, env_ref, False)
                log = RecEnv.log[:n_vo]
                rows += [{**x, "dropout": dropout} for x in r + r2]
            else:
                log = RecEnv.log
        key = f"slip={slip}|dropout={P.CFG['environment']['dropout'] if dropout is None else dropout}"
        det[key] = {**check_stats(log), "vo_steps_norm": float(pd.DataFrame(r).steps_norm.mean()),
                    "vo_loc_fail": float(pd.DataFrame(r).loc_fail.mean())}
        s = det[key]
        alt = " ".join(f"{k}: R={c['recall']:.3f} P={c['precision']:.3f}" for k, c in s["alternative_checks"].items())
        print(f"[view-check] {key}: turns={s['turns']} slips={s['slips']} recall={s['recall']:.4f} precision={s['precision']:.4f} "
              f"ties={s['ties']} | {alt} | forward moves a still agent could not tell apart: "
              f"{s['forward']['ambiguous_frac']:.3f}", flush=True)
        P._json(POST / "view_check.json", det)
    P.save(rows, POST / "view_check_rollouts.csv")


def cmd_phase3_retro(a) -> None:
    """The two-frame turn check applied to stored Phase III DEVELOPMENT trajectories (never protected splits)."""
    res = {}
    for split in a.splits:
        root = Path("data/labyrinth_v3") / split
        if split.startswith("pt_"):
            raise SystemExit("protected Phase III splits are not used for post-hoc analysis")
        obs, lab = np.load(root / "obs.npz"), np.load(root / "labels.npz")
        codes, act, tid, phantom = obs["codes"], obs["prev_action"], obs["traj_id"], lab["phantom"]
        n = dict(turns=0, slips=0, tp=0, fn=0, fp=0)
        clean: dict[int, bool] = {}
        for t in range(1, len(codes)):
            clean.setdefault(int(tid[t]), True)
            if tid[t] != tid[t - 1] or act[t] not in (LEFT, RIGHT):
                continue
            pred, truth = turn_slipped(codes[t - 1], codes[t], int(act[t])), bool(phantom[t])
            n["turns"] += 1
            n["slips"] += truth
            n["tp"] += pred and truth
            n["fn"] += (not pred) and truth
            n["fp"] += pred and not truth
            if pred != truth:
                clean[int(tid[t])] = False
        res[split] = {**n, "recall": n["tp"] / max(n["slips"], 1), "precision": n["tp"] / max(n["tp"] + n["fp"], 1),
                      "trajectories": len(clean), "trajectories_with_every_turn_classified_correctly": int(sum(clean.values()))}
        print(f"[phase3-retro] {split}: {res[split]}", flush=True)
    P._json(POST / "phase3_retro.json", res)


# ----------------------------------------------------------------------------- paired statistics on stored results
def _sign_test(wins: int, losses: int) -> float:
    """Exact two-sided sign test (ties dropped)."""
    from math import comb

    n, k = wins + losses, min(wins, losses)
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def episode_paired(d: pd.DataFrame, a: str, b: str, beta: float, n_boot: int = 2000) -> dict:
    """Paired comparison a - b on one (set, noise) slice of stored episode results.

    Episode level: one pair per (maze, model seed); a method without seeds is paired with every seed of
    the other. Confidence intervals resample MAZES (all seeds of a maze stay together)."""
    d = d.assign(succ_b=(d.success & (d.steps_norm <= beta)).astype(float), succ_full=d.success.astype(float))
    cols = ["steps_norm", "succ_b", "succ_full", "path_eff", "revisit_rate", "coverage"]
    A, B = d[d.method == a], d[d.method == b]
    if A.empty or B.empty:
        return {"a": a, "b": b, "n_pairs": 0}
    if (B.seed < 0).all() or (A.seed < 0).all():
        m = A.merge(B, on="index", suffixes=("_a", "_b"))
        m["seed"] = np.where(m.seed_a >= 0, m.seed_a, m.seed_b)
    else:
        m = A.merge(B, on=["index", "seed"], suffixes=("_a", "_b"))
    out: dict = {"a": a, "b": b, "n_pairs": int(len(m)), "n_mazes": int(m["index"].nunique()),
                 "seeds": sorted(int(x) for x in m.seed.unique())}
    rng = np.random.default_rng(0)
    mazes = m["index"].unique()
    draws = [rng.integers(len(mazes), size=len(mazes)) for _ in range(n_boot)]
    for c in cols:
        m["diff"] = m[f"{c}_a"] - m[f"{c}_b"]
        per_maze = m.groupby("index")["diff"].agg(["sum", "count", "mean"]).loc[mazes]
        sums, counts, mz = per_maze["sum"].to_numpy(), per_maze["count"].to_numpy(), per_maze["mean"].to_numpy()
        boots = np.array([sums[i].sum() / counts[i].sum() for i in draws])
        lo, hi = np.percentile(boots, [2.5, 97.5])
        out[c] = {"a": float(m[f"{c}_a"].mean()), "b": float(m[f"{c}_b"].mean()), "diff": float(m["diff"].mean()),
                  "ci_lo": float(lo), "ci_hi": float(hi),
                  "dz_maze_level": float(mz.mean() / mz.std(ddof=1)) if mz.std(ddof=1) > 0 else 0.0,
                  "per_seed_diff": {str(int(sd)): float(g["diff"].mean()) for sd, g in m.groupby("seed")}}
    lower_is_better = m["steps_norm_a"] - m["steps_norm_b"]
    mz = lower_is_better.groupby(m["index"]).mean()
    w, l = int((mz < 0).sum()), int((mz > 0).sum())
    out["steps_norm"]["episodes_a_better_tie_worse"] = [int((lower_is_better < 0).sum()), int((lower_is_better == 0).sum()),
                                                        int((lower_is_better > 0).sum())]
    out["steps_norm"]["mazes_a_better_tie_worse"] = [w, int((mz == 0).sum()), l]
    out["steps_norm"]["sign_test_p_maze_level"] = _sign_test(w, l)
    try:
        from scipy.stats import wilcoxon

        out["steps_norm"]["wilcoxon_p_maze_level"] = float(wilcoxon(mz.to_numpy()).pvalue) if (mz != 0).any() else 1.0
    except ImportError:
        pass
    sa, sb = m["succ_b_a"] > 0, m["succ_b_b"] > 0
    out["succ_b"]["episodes_only_a_succeeds"] = int((sa & ~sb).sum())
    out["succ_b"]["episodes_only_b_succeeds"] = int((~sa & sb).sum())
    ms = (m["succ_b_a"] - m["succ_b_b"]).groupby(m["index"]).mean()
    out["succ_b"]["mazes_a_better_tie_worse"] = [int((ms > 0).sum()), int((ms == 0).sum()), int((ms < 0).sum())]
    out["succ_b"]["sign_test_p_maze_level"] = _sign_test(int((ms > 0).sum()), int((ms < 0).sum()))
    return out


def cmd_paired(a) -> None:
    """Paired episode-level statistics on the STORED frozen-test results (reads result files; runs no episode).
    The registered decision rules are applied by `phase4 report`; this adds descriptive detail to them."""
    fr = _frozen()
    beta, final, strong = fr["primary_budget"], fr["final_nse"], fr["strongest_handcrafted"]
    pol = pd.read_csv(P.OUT / "test" / "policy.csv")
    pairs = [(final, strong), ("nse_bc", strong), ("nse", "nse_bc"), ("nse_im", strong), ("nse_im_bc", strong),
             ("nse_im", "nse_im_bc"), ("nse", "nse_im"), (final, "nearest"), (strong, "nearest"), (final, "teacher(priv)")]
    res: dict = {"primary_budget": beta, "final_nse": final, "strongest_handcrafted": strong, "slices": {}}
    for set_name in P.TEST_SETS:
        for slip in sorted(pol[pol.set == set_name].slip.unique()):
            d = pol[(pol.set == set_name) & np.isclose(pol.slip, slip)]
            res["slices"][f"{set_name}|p={slip:g}"] = {f"{x} vs {y}": episode_paired(d, x, y, beta) for x, y in dict.fromkeys(pairs)}
    P._json(POST / "paired_test.json", res)
    for k, v in res["slices"].items():
        h = v[f"{final} vs {strong}"]
        if h["n_pairs"]:
            print(f"[paired] {k} {final} vs {strong}: succ@{beta} {h['succ_b']['diff']:+.3f} [{h['succ_b']['ci_lo']:+.3f}, "
                  f"{h['succ_b']['ci_hi']:+.3f}]  steps/n {h['steps_norm']['diff']:+.3f} [{h['steps_norm']['ci_lo']:+.3f}, "
                  f"{h['steps_norm']['ci_hi']:+.3f}]  mazes better/tie/worse {h['steps_norm']['mazes_a_better_tie_worse']}")


# ----------------------------------------------------------------------------- summary of the post-hoc runs
def _val_frame() -> pd.DataFrame:
    """Validation episodes under the registered conditions, one method label per comparison arm."""
    v = pd.read_csv(POST / "val_policies.csv")
    fr = _frozen()["nse"]
    parts = [v[v.seed < 0]]
    for tag in ("nse", "nse_im"):
        d = v[v.method == tag]
        parts.append(pd.concat([d[(d.seed == int(sd)) & (d["round"] == r)] for sd, r in fr[tag].items()]))   # frozen rounds
        parts.append(d[d["round"] == 0].assign(method=f"{tag}_bc"))
        parts += [d[d["round"] == r].assign(method=f"{tag}_r{r}") for r in sorted(d["round"].unique())]
    n = pd.read_csv(POST / "nostart" / "val_episodes.csv")
    parts += [n[n["round"] == r].assign(method=f"nse_nostart_r{r}") for r in sorted(n["round"].unique())]
    # the registered round rule (lowest validation steps/n among DAgger rounds) restricted to rounds 1-2,
    # the DAgger rounds that all three seeds of both models completed
    for name, d in (("nse", v[v.method == "nse"]), ("nse_nostart", n)):
        d = d[d["round"].isin([1, 2])]
        best = d.groupby(["seed", "round"]).steps_norm.mean().reset_index().sort_values(["steps_norm", "round"]).groupby("seed").head(1)
        chosen = [d[(d.seed == sd) & (d["round"] == r)] for sd, r in zip(best.seed, best["round"])]
        parts.append(pd.concat(chosen).assign(method=f"{name}_sel12"))
    return pd.concat(parts, ignore_index=True)


def cmd_summary(a) -> None:
    fr = _frozen()
    beta = fr["primary_budget"]
    val = _val_frame()
    out: dict = {"note": "POST-HOC. Validation mazes and Phase III development trajectories only; nothing here was "
                         "pre-registered and nothing was used to change a frozen choice.", "primary_budget": beta}
    v = pd.read_csv(POST / "val_policies.csv")
    n = pd.read_csv(POST / "nostart" / "val_episodes.csv")
    out["val_steps_norm_by_round"] = {
        tag: {f"s{sd}": {int(r): round(float(x), 4) for r, x in g.groupby("round").steps_norm.mean().items()}
              for sd, g in d.groupby("seed")}
        for tag, d in (("nse", v[v.method == "nse"]), ("nse_im", v[v.method == "nse_im"]), ("nse_nostart", n))}
    pairs = [("nse", "utility_tuned"), ("nse_bc", "utility_tuned"), ("nse", "nse_bc"), ("nse", "nearest"), ("nse_bc", "nearest"),
             ("nse_im", "utility_tuned"), ("nse_im", "nse_im_bc"), ("utility_tuned", "utility_nofar"), ("utility_tuned", "nearest"),
             ("nse_nostart_r0", "nse_r0"), ("nse_nostart_r1", "nse_r1"), ("nse_nostart_r2", "nse_r2"), ("nse_nostart_r3", "nse_r3"),
             ("nse_nostart_sel12", "nse_sel12"), ("nse_nostart_r0", "nearest"), ("nse_nostart_sel12", "nearest"),
             ("nse_nostart_r0", "utility_tuned")]
    out["val_paired"] = {f"{x} vs {y}": episode_paired(val, x, y, beta) for x, y in pairs}
    # ---- exit placement
    shift = pd.read_csv(POST / "exit_shift.csv")
    frames = {"registered": val[val.method.isin(["nearest", "utility_tuned", "utility_nofar", "nse", "nse_bc"])]}
    frames |= {c: shift[shift.cond == c] for c in shift.cond.unique()}
    ep = [("nse", "nearest"), ("nse_bc", "nearest"), ("nse", "utility_nofar"), ("nse_bc", "utility_nofar"),
          ("utility_tuned", "utility_nofar"), ("utility_tuned", "nearest"), ("nse", "utility_tuned"), ("nse", "nse_bc")]
    ef = pd.read_csv(POST / "exit_shift_exit_frac.csv").groupby("cond").exit_frac.mean().to_dict()
    ef["registered"] = float(np.mean([exit_fraction(spec, "registered") for spec in P.maze_set("val")]))
    out["exit_shift"] = {"mean_exit_distance_fraction": ef,
                         "steps_norm": {c: d.groupby("method").steps_norm.mean().round(4).to_dict() for c, d in frames.items()},
                         "paired": {c: {f"{x} vs {y}": episode_paired(d, x, y, beta) for x, y in ep} for c, d in frames.items()},
                         "interaction_vs_registered": {}}
    rng = np.random.default_rng(0)
    for c in (k for k in frames if k != "registered"):
        for x, y in ep:
            def gap(d):
                return d[d.method == x].groupby("index").steps_norm.mean() - d[d.method == y].groupby("index").steps_norm.mean()
            dd = (gap(frames[c]) - gap(frames["registered"])).dropna().to_numpy()
            boots = [dd[rng.integers(len(dd), size=len(dd))].mean() for _ in range(2000)]
            lo, hi = np.percentile(boots, [2.5, 97.5])
            out["exit_shift"]["interaction_vs_registered"][f"{c}: ({x} - {y})"] = {
                "change_in_gap": float(dd.mean()), "ci_lo": float(lo), "ci_hi": float(hi), "n_mazes": int(len(dd))}
    for name in ("shortcut", "view_check", "phase3_retro", "val_policies_reproduction"):
        out[name] = json.loads((POST / f"{name}.json").read_text())
    out["nostart_run"] = json.loads((POST / "nostart" / "run.json").read_text())
    out["nostart_train_log"] = pd.read_csv(POST / "nostart" / "train_log.csv").round(4).to_dict("records")
    P._json(Path("docs/phase4_posthoc_analysis.json"), out)

    def show(name, h):
        if not h.get("n_pairs"):
            return print(f"{name}: no pairs")
        s_, b_ = h["steps_norm"], h["succ_b"]
        print(f"{name}: seeds={h['seeds']} steps {s_['a']:.3f} vs {s_['b']:.3f} d={s_['diff']:+.3f} [{s_['ci_lo']:+.3f},{s_['ci_hi']:+.3f}] "
              f"mazes b/t/w={s_['mazes_a_better_tie_worse']} | succ@b d={b_['diff']:+.3f} [{b_['ci_lo']:+.3f},{b_['ci_hi']:+.3f}]")

    print(json.dumps(out["val_steps_norm_by_round"]))
    for k, h in out["val_paired"].items():
        show("VAL " + k, h)
    print(json.dumps(out["exit_shift"]["mean_exit_distance_fraction"]), json.dumps(out["exit_shift"]["steps_norm"]))
    for c, d in out["exit_shift"]["paired"].items():
        for k, h in d.items():
            show(f"EXIT {c} {k}", h)
    for k, h in out["exit_shift"]["interaction_vs_registered"].items():
        print(f"INTERACTION {k}: {h['change_in_gap']:+.3f} [{h['ci_lo']:+.3f},{h['ci_hi']:+.3f}]")
    print("saved docs/phase4_posthoc_analysis.json")


def main(argv=None) -> None:
    if os.environ.get("LABYRINTH_NAV_TEST") == "1":
        raise SystemExit("post-hoc diagnostics must not run with LABYRINTH_NAV_TEST=1 (they never use test sets)")
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("nostart"); q.add_argument("--budget", type=float, default=1200.0)
    q.add_argument("--seeds", type=int, nargs="+", default=SEEDS); q.set_defaults(fn=cmd_nostart)
    sub.add_parser("val-policies").set_defaults(fn=cmd_val_policies)
    q = sub.add_parser("exit-shift"); q.add_argument("--conditions", nargs="+", default=["uniform", "near"]); q.set_defaults(fn=cmd_exit_shift)
    q = sub.add_parser("shortcut"); q.add_argument("--sets", nargs="+", default=["val"]); q.set_defaults(fn=cmd_shortcut)
    q = sub.add_parser("view-check"); q.add_argument("--slips", type=float, nargs="+", default=[0.05, 0.10, 0.20])
    q.add_argument("--dropouts", type=float, nargs="+", default=[0.2, 0.4, 0.6]); q.set_defaults(fn=cmd_view_check)
    q = sub.add_parser("phase3-retro"); q.add_argument("--splits", nargs="+", default=["dev_p05", "dev_p10"]); q.set_defaults(fn=cmd_phase3_retro)
    sub.add_parser("paired").set_defaults(fn=cmd_paired)
    sub.add_parser("summary").set_defaults(fn=cmd_summary)
    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
