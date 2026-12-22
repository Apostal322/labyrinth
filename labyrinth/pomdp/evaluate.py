"""Evaluation of localization systems on trajectory sets (Phase V, protocol section 7).

Every system is scored on the same stored trajectories with the same frame-free measure
(place-consistency F1). Systems (protocol 7.3):

    dead_reckoning, two_frame, beam_slam           classical, no map
    nbn_track:<tag>                                dead reckoning with a model's most probable motion
    nbn_beam:<alpha>                               beam_slam whose motion prior is the model's posterior ** alpha
    map_filter                                     exact filter on the TRUE map (reference only)

Model predictions are computed first, from agent-visible arrays only; labels are used for scoring.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from labyrinth.environments.simulator import FORWARD
from labyrinth.navigation.belief import DELTAS
from labyrinth.pomdp.estimators import BeamSlam, MapFilter, TwoFrame
from labyrinth.pomdp.model import MotionConfig, SensorConfig

CATASTROPHIC_F1 = 0.30


def track(actions: np.ndarray, outcomes: np.ndarray) -> np.ndarray:
    """Cells (frames, 2) of dead reckoning in the agent's own frame, given the motion assumed at every step."""
    r = c = h = 0
    out = np.zeros((len(actions), 2), dtype=np.int64)
    for t in range(1, len(actions)):
        k = int(outcomes[t])
        if actions[t] == FORWARD:
            r, c = r + k * DELTAS[h][0], c + k * DELTAS[h][1]
        else:
            h = (h + (-1 if actions[t] == 1 else 1) * k) % 4
        out[t] = (r, c)
    return out


def reported_outcomes(actions: np.ndarray, moved: np.ndarray) -> np.ndarray:
    """What plain dead reckoning assumes: every turn is a quarter turn, every reported move is one cell."""
    return np.where(actions == FORWARD, moved.astype(np.int64), 1)


def run_stepper(est, view: np.ndarray, actions: np.ndarray, moved: np.ndarray, prior: np.ndarray | None = None,
                alpha: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Run an online estimator over one stored trajectory. Returns (cells, assumed outcomes)."""
    n = len(actions)
    cells, outs = np.zeros((n, 2), dtype=np.int64), np.ones(n, dtype=np.int64)
    est.reset({"view": view[0], "moved": False})
    for t in range(1, n):
        obs = {"view": view[t], "moved": bool(moved[t])}
        if prior is not None:
            est.step(int(actions[t]), obs, prior_logp=prior[t], alpha=alpha)
        else:
            est.step(int(actions[t]), obs)
        cells[t] = est.pose[:2]
        outs[t] = est.last_outcome
    return cells, outs


def score(true_cell: np.ndarray, cells: np.ndarray, outcome: np.ndarray, nominal: np.ndarray, est_outcome: np.ndarray | None,
          missed_2f: np.ndarray | None, min_gap: int) -> dict:
    from labyrinth.phase5 import pair_consistency

    row = pair_consistency(true_cell, cells, min_gap)
    row["catastrophic"] = bool(row["pair_f1"] < CATASTROPHIC_F1)
    if est_outcome is not None:
        valid = outcome >= 0
        err, ok = valid & (outcome != nominal), valid & (outcome == nominal)
        hit = est_outcome == outcome
        row.update(n_events=int(err.sum()), events_identified=int(hit[err].sum()), n_clean=int(ok.sum()),
                   false_alarms=int((~hit)[ok].sum()))
        if missed_2f is not None:
            row.update(n_events_missed_2f=int((err & missed_2f).sum()), events_identified_missed_2f=int(hit[err & missed_2f].sum()))
    return row


def evaluate_arrays(d: dict, sensor: SensorConfig, motion: MotionConfig, logps: dict[str, np.ndarray], *, alphas=(),
                    beam_models=(), mazes=None, min_gap: int = 10, beam: dict | None = None, two_frame: dict | None = None,
                    n_types: int = 3, progress=None) -> list[dict]:
    """Score every system on every trajectory of ``d`` (arrays shaped (trajectories, frames, ...)).

    ``logps``: model name -> log-probabilities (trajectories, frames, 3).
    ``beam_models``: model names whose posterior is also used inside the multi-hypothesis mapper, with every ``alphas``.
    ``mazes``: optional list of (maze, start, heading0) to add the true-map reference."""
    rows = []
    n = len(d["view"])
    for i in range(n):
        view, act, moved = d["view"][i], d["prev_action"][i].astype(np.int64), d["moved"][i]
        truth, y, nom = d["pos"][i].astype(np.int64), d["outcome"][i].astype(np.int64), d["nominal"][i].astype(np.int64)
        res: dict[str, tuple] = {}
        t0 = time.perf_counter()
        dr = reported_outcomes(act, moved)
        res["dead_reckoning"] = (track(act, dr), dr, time.perf_counter() - t0)
        t0 = time.perf_counter()
        cells, outs = run_stepper(TwoFrame(sensor, motion, n_types, **(two_frame or {})), view, act, moved)
        res["two_frame"] = (cells, outs, time.perf_counter() - t0)
        missed = outs != y
        t0 = time.perf_counter()
        cells, _ = run_stepper(BeamSlam(sensor, motion, n_types, **(beam or {})), view, act, moved)
        res["beam_slam"] = (cells, None, time.perf_counter() - t0)
        for name, lp in logps.items():
            t0 = time.perf_counter()
            o = lp[i].argmax(-1)
            res[f"nbn_track:{name}"] = (track(act, o), o, time.perf_counter() - t0)
        for name in beam_models:
            for a in alphas:
                t0 = time.perf_counter()
                cells, _ = run_stepper(BeamSlam(sensor, motion, n_types, **(beam or {})), view, act, moved, prior=logps[name][i], alpha=a)
                res[f"nbn_beam:{name}:a{a:g}"] = (cells, None, time.perf_counter() - t0)
        if mazes is not None:
            maze, start, h0 = mazes[i]
            t0 = time.perf_counter()
            mf = MapFilter(maze, start, h0, sensor, motion, n_types)
            cells, _ = run_stepper(mf, view, act, moved)
            res["map_filter"] = (cells, None, time.perf_counter() - t0)
        for system, (cells, outs, sec) in res.items():
            rows.append({"traj": i, "system": system, "steps_per_s": (len(act) - 1) / max(sec, 1e-9),
                         **score(truth, cells, y, nom, outs, missed if system != "two_frame" else None, min_gap)})
        if progress is not None:
            progress(i + 1, n)
    return rows


def ece(logp: np.ndarray, outcome: np.ndarray, bins: int = 15) -> dict:
    """Expected calibration error of the motion posterior over steps that follow a command."""
    valid = outcome >= 0
    conf = np.exp(logp.max(-1))[valid]
    correct = (logp.argmax(-1) == outcome)[valid]
    edges = np.linspace(0, 1, bins + 1)
    total, table = 0.0, []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
            table.append({"lo": float(lo), "hi": float(hi), "share": float(m.mean()), "confidence": float(conf[m].mean()),
                          "accuracy": float(correct[m].mean())})
    return {"ece": float(total), "mean_confidence": float(conf.mean()), "accuracy": float(correct.mean()), "bins": table}


def history_controls(model, d: dict, device: str = "cpu", n_queries: int = 20, seed: int = 0) -> dict:
    """Does the recurrent model use frames older than the previous one? (protocol 7.5, secondary)

    For sampled steps t the model sees (a) the true history, (b) the same frames with everything before
    frame t-1 shuffled in time, (c) only the last 2, 8 and 30 frames. Accuracy is reported on motion-error
    events and on error-free steps. A model that relies on long-term memory must lose accuracy in (b) and (c)."""
    import torch

    rng = np.random.default_rng(seed)
    n_traj, frames = d["view"].shape[:2]
    y, nom = d["outcome"].astype(np.int64), d["nominal"].astype(np.int64)
    picks = []
    for i in range(n_traj):
        err = np.flatnonzero((y[i] != nom[i]) & (y[i] >= 0) & (np.arange(frames) >= 40))
        ok = np.flatnonzero((y[i] == nom[i]) & (np.arange(frames) >= 40))
        take = list(rng.choice(err, size=min(len(err), n_queries // 2), replace=False)) if len(err) else []
        take += list(rng.choice(ok, size=n_queries - len(take), replace=False))
        picks += [(i, int(t)) for t in take]
    variants = {"full": None, "shuffled": "shuffle", "last_2": 2, "last_8": 8, "last_30": 30}
    pred = {k: [] for k in variants}
    model = model.to(device).eval()
    with torch.no_grad():
        for b in range(0, len(picks), 64):
            chunk = picks[b:b + 64]
            for name, v in variants.items():
                seqs = []
                for i, t in chunk:
                    idx = np.arange(t + 1)
                    if v == "shuffle":
                        idx = np.concatenate([rng.permutation(t - 1), [t - 1, t]])
                    elif isinstance(v, int):
                        idx = idx[-v:]
                    seqs.append(idx)
                L = max(len(s) for s in seqs)
                view = np.zeros((len(chunk), L, 7, 7), dtype=np.int64)
                act = np.full((len(chunk), L), 3, dtype=np.int64)
                rep = np.zeros((len(chunk), L), dtype=np.int64)
                for j, ((i, t), s) in enumerate(zip(chunk, seqs)):
                    view[j, :len(s)], act[j, :len(s)], rep[j, :len(s)] = d["view"][i][s], d["prev_action"][i][s], d["moved"][i][s]
                x = model.encode(torch.from_numpy(view).to(device), torch.from_numpy(act).to(device), torch.from_numpy(rep).to(device))
                packed = torch.nn.utils.rnn.pack_padded_sequence(x, torch.tensor([len(s) for s in seqs]), batch_first=True,
                                                                 enforce_sorted=False)
                pred[name] += model.head(model.gru(packed)[1][0]).argmax(-1).cpu().tolist()
    truth = np.array([y[i, t] for i, t in picks])
    is_err = np.array([y[i, t] != nom[i, t] for i, t in picks])
    return {"n_queries": len(picks), "n_error_events": int(is_err.sum()),
            **{name: {"error_event_accuracy": float((np.array(p)[is_err] == truth[is_err]).mean()),
                      "clean_step_accuracy": float((np.array(p)[~is_err] == truth[~is_err]).mean())} for name, p in pred.items()}}


def summarize(rows, by=("system",)):
    import pandas as pd

    df = pd.DataFrame(rows)
    g = df.groupby(list(by))
    out = g[["pair_f1", "pair_precision", "pair_recall", "catastrophic"]].mean()
    for num, den, name in (("events_identified", "n_events", "event_accuracy"), ("false_alarms", "n_clean", "false_alarm_rate"),
                           ("events_identified_missed_2f", "n_events_missed_2f", "event_accuracy_missed_2f")):
        if num in df:
            out[name] = g[num].sum() / g[den].sum().replace(0, np.nan)
    out["steps_per_s"] = g["steps_per_s"].median()
    return out


def checkpoint_path(root: Path, tag: str, seed: int) -> Path:
    return Path(root) / f"{tag}_s{seed}" / "best.pt"
