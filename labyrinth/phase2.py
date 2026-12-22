"""Phase II orchestration (see docs/PHASE_II_DESIGN.md).

    python -m labyrinth.phase2 build-data
    python -m labyrinth.phase2 gate1
    python -m labyrinth.phase2 baselines      # fit Platt/LF on train, choose params on val
    python -m labyrinth.phase2 train          # NSFN variants x seeds (frozen encoders)
    python -m labyrinth.phase2 evaluate       # frozen params -> test splits
    python -m labyrinth.phase2 primary        # pre-registered primary comparison
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

ROOT = "data/labyrinth_v2"
OUT = Path("experiments/phase2")
ENCODERS = {
    "cnn": ["experiments/20261109-000607_cnn_s0/best.pt", "experiments/20261109-003130_cnn_s1/best.pt",
            "experiments/20261109-005730_cnn_s2/best.pt"],
    "gru": ["experiments/20261109-001311_gru_s0/best.pt", "experiments/20261109-003757_gru_s1/best.pt",
            "experiments/20261109-011134_gru_s2/best.pt"],
}
SWEEP = ["test_id_p00", "test_id_p01", "test_id_p03", "test_id_p05", "test_id_p10", "test_id_p15"]
SHIFTS = ["test_struct_p05", "test_size_p05", "test_appearance_p05", "test_long_p05", "test_flip_q05"]
GATED_R = (0.0, 1.0, 2.0, 4.0, float("inf"))
PROB_GRID = [(p, e) for p in (0.01, 0.03, 0.05, 0.1, 0.2) for e in (0.003, 0.01, 0.03, 0.1)]


def _json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))


# ----------------------------------------------------------------------------- data + gate 1
def cmd_build_data(a) -> None:
    from labyrinth.datasets.noisy_trajectories import build_v2

    build_v2(yaml.safe_load(Path(a.config).read_text()), Path("data"))


def cmd_gate1(a) -> None:
    from labyrinth.evaluation.fusion_benchmark import aggregate, get_fd, reference_maps

    out = OUT / "gate1"
    rows, counts = [], []
    meta = json.loads((Path(ROOT) / "dataset.json").read_text())
    for split in ["val_p05", *SWEEP, *SHIFTS, "test_odom_native"]:
        fd = get_fd(ROOT, split)
        tdf = pd.read_csv(Path(ROOT) / split / "trajectories.csv")
        for kind in ("B0", "B1", "oracle"):
            agg = aggregate(reference_maps(fd, kind))
            rows.append({"split": split, "method": kind, **{k: agg[k] for k in
                         ("pair_f1", "closure_precision", "closure_recall", "incorrect_merges", "collapse_freq")}})
        c = fd.revisit_counts()
        counts.append({"split": split, **c, "slip_rate_observed": float(tdf.n_phantom.sum() / max(tdf.n_turn_commands.sum(), 1)),
                       "final_drift_mean": float(tdf.final_drift_l1.mean()),
                       "heading_wrong_frac_mean": float(tdf.heading_wrong_frac.mean())})
        print(f"[gate1] {split}: {c} B1 F1={rows[-2]['pair_f1']:.3f}", flush=True)
    # injection vs native simulator at 5%, same maze size (15x15) and generator families
    nat = pd.read_csv(Path(ROOT) / "test_odom_native" / "trajectories.csv")
    inj = pd.read_csv(Path(ROOT) / "test_id_p05" / "trajectories.csv")
    inj = inj[inj["size"] == 15]
    cross = {}
    for name, df in (("native_sim_5pct", nat), ("injected_5pct_size15", inj)):
        cross[name] = {"n_traj": len(df), "slip_rate": float(df.n_phantom.sum() / df.n_turn_commands.sum()),
                       "final_drift_mean": float(df.final_drift_l1.mean()), "final_drift_median": float(df.final_drift_l1.median()),
                       "heading_wrong_frac": float(df.heading_wrong_frac.mean()),
                       "steps_per_traj": float(df.n_steps.mean())}
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "reference_maps.csv", index=False)
    pd.DataFrame(counts).to_csv(out / "revisit_counts.csv", index=False)
    _json(out / "native_vs_injected.json", cross)
    _json(out / "dataset_summary.json", meta["summary"])
    print(pd.DataFrame(rows).to_string(), flush=True)
    print(json.dumps(cross, indent=1), flush=True)


# ----------------------------------------------------------------------------- baselines (val only)
def _embeddings(kind: str, seed: int):
    from labyrinth.evaluation.fusion_scorers import Embeddings

    if kind == "ring":
        return Embeddings("ring_dft")
    return Embeddings(f"{kind}_s{seed}", ENCODERS[kind][seed])


def _train_pairs(fd, n_pass: int, seed: int):
    return [fd.sample_pairs(np.random.default_rng([seed, 991, k]), pool="mixed") for k in range(n_pass)]


def build_baselines(seed: int, log: bool = True) -> dict[str, Any]:
    """Construct and fit every non-NSFN scorer for one encoder seed (fits use TRAIN only)."""
    from sklearn.linear_model import LogisticRegression

    from labyrinth.evaluation import calibration as cal
    from labyrinth.evaluation.fusion_benchmark import bench_pairs, get_fd
    from labyrinth.evaluation.fusion_scorers import Gated, LinearFusion, Probabilistic, VisualCos

    tr = get_fd(ROOT, "train_p05")
    val = get_fd(ROOT, "val_p05")
    vp = bench_pairs(val)
    train_pairs = _train_pairs(tr, 1, seed)
    scorers: dict[str, Any] = {}
    for vk in ("ring", "cnn", "gru"):
        emb = _embeddings(vk, seed)
        scorers[f"V-{vk}"] = VisualCos(emb)
        for r in GATED_R:
            scorers[f"Gated-{vk}-r{r:g}"] = Gated(emb, r=r)
        # Platt scaling of the visual cosine on TRAIN pairs (2 parameters)
        E = emb.get(tr)
        cos = np.concatenate([(E[p.c] * E[p.q]).sum(1) for p in train_pairs])
        y = np.concatenate([p.label for p in train_pairs])
        lr = LogisticRegression(C=1e6, max_iter=1000).fit(cos[:, None], y)
        a_, b_ = float(lr.coef_[0, 0]), float(lr.intercept_[0])
        # slip-rate prior p_hat and eps chosen on VAL pairs by log-loss
        best = None
        for p_hat, eps in PROB_GRID:
            sc = Probabilistic(emb, a=a_, b=b_, p_hat=p_hat, eps=eps)
            ll = cal.log_loss(cal.sigmoid(np.nan_to_num(sc.pair_scores(val, vp.c, vp.q), neginf=-50, posinf=50)), vp.label)
            if best is None or ll < best[0]:
                best = (ll, p_hat, eps)
        scorers[f"Prob-{vk}"] = Probabilistic(emb, a=a_, b=b_, p_hat=best[1], eps=best[2])
        scorers[f"LF-{vk}"] = LinearFusion(emb).fit([tr], train_pairs)
        if log:
            print(f"[baselines s{seed}] {vk}: platt a={a_:.2f} b={b_:.2f} p_hat={best[1]} eps={best[2]}", flush=True)
    return scorers


def cmd_baselines(a) -> None:
    from labyrinth.evaluation.fusion_benchmark import (aggregate, bench_pairs, calibrate_mapper, get_fd, matrices,
                                                        pair_eval, recall_at_k, run_maps, threshold_from_val)

    val = get_fd(ROOT, "val_p05")
    vp = bench_pairs(val)
    rows = []
    for seed in a.seeds:
        t0 = time.time()
        scorers = build_baselines(seed)
        for name, sc in scorers.items():
            if seed > 0 and name.split("-")[1] == "ring":
                continue  # ring-DFT is deterministic: one copy suffices
            s = sc.pair_scores(val, vp.c, vp.q)
            thr = threshold_from_val(s, vp.label)
            pm = pair_eval(s, vp, thr, sc.probabilistic)
            mats = matrices(sc, val)
            calib = calibrate_mapper(mats, val)
            agg = aggregate(run_maps(mats, val, calib["tau"], calib["margin"], calib["delta"], path_metrics=False))
            agg_f1 = aggregate(run_maps(mats, val, calib["tau_f1"], calib["margin_f1"], calib["delta"], path_metrics=False))
            rk = recall_at_k(mats, val)
            row = {"seed": seed, "method": name, **{f"mapF1pt_{k}": agg_f1[k] for k in ("pair_f1", "closure_precision", "closure_recall", "collapse_freq")}, "pair_thr": thr, **{f"pair_{k}": v for k, v in pm.items() if not isinstance(v, (list, dict))},
                   **rk, **{f"map_{k}": v for k, v in agg.items()}, "tau": calib["tau"], "margin": calib["margin"],
                   "rule": calib["rule"]}
            rows.append(row)
            _json(OUT / "calibration" / f"{name}_s{seed}.json", {**calib, "pair_thr": thr, "params": _params(sc)})
            print(f"[val s{seed}] {name:22s} AP={pm['ap']:.3f} AUROC={pm['auroc']:.3f} R@1={rk['recall@1']:.3f} | map F1={agg['pair_f1']:.3f} "
                  f"P={agg['closure_precision']:.3f} R={agg['closure_recall']:.3f} collapse={agg['collapse_freq']:.2f} rule={calib['rule']} "
                  f"| F1pt {agg_f1['pair_f1']:.3f} t={time.time() - t0:.0f}s", flush=True)
        with open(OUT / "calibration" / f"scorers_s{seed}.pkl", "wb") as f:
            pickle.dump({k: _params(v) for k, v in scorers.items()}, f)
    df = pd.DataFrame(rows)
    path = OUT / "val_baselines.csv"
    if path.exists():
        df = pd.concat([pd.read_csv(path), df]).drop_duplicates(["seed", "method"], keep="last")
    df.to_csv(path, index=False)


def _params(sc) -> dict[str, Any]:
    d = {k: v for k, v in sc.__dict__.items() if isinstance(v, (int, float, str))}
    if getattr(sc, "model", None) is not None and hasattr(sc.model, "coef_"):
        d["coef"] = sc.model.coef_.tolist()
        d["intercept"] = sc.model.intercept_.tolist()
    return d


# ----------------------------------------------------------------------------- NSFN (Experiment A, D)
VARIANTS = {
    # name: (encoder kind, use_visual, use_motion, training noise splits)
    "NSFN": ("gru", True, True, ("train_p05",)),
    "NSFN-cnn": ("cnn", True, True, ("train_p05",)),
    "NSFN-vis": ("gru", True, False, ("train_p05",)),
    "NSFN-mot": ("gru", False, True, ("train_p05",)),
    "NSFN-varied": ("gru", True, True, ("train_p01", "train_p03", "train_p10")),
}


def _nsfn_training_pairs(splits: tuple[str, ...], seed: int):
    from labyrinth.evaluation.fusion_benchmark import get_fd

    passes = 3 // len(splits)  # same number of sampling passes (~ same pair count) for fixed and varied
    fds, pairs = [], []
    for sp in splits:
        fd = get_fd(ROOT, sp)
        for p in _train_pairs(fd, passes, seed):
            fds.append(fd)
            pairs.append(p)
    return fds, pairs


def load_nsfn_scorer(variant: str, seed: int):
    from labyrinth.evaluation.fusion_scorers import NSFNScorer
    from labyrinth.training.train_fusion import load_nsfn

    kind = VARIANTS[variant][0]
    return NSFNScorer(_embeddings(kind, seed), load_nsfn(OUT / "runs" / f"{variant}_s{seed}" / "best.pt"), tag=variant)


def cmd_train(a) -> None:
    from labyrinth.evaluation.fusion_benchmark import (aggregate, bench_pairs, calibrate_mapper, get_fd, matrices,
                                                        pair_eval, recall_at_k, run_maps, threshold_from_val)
    from labyrinth.training.train_fusion import pair_tensors, train_nsfn

    val = get_fd(ROOT, "val_p05")
    vp = bench_pairs(val)
    rows = []
    for variant in a.variants:
        kind, vis, mot, splits = VARIANTS[variant]
        for seed in a.seeds:
            emb = _embeddings(kind, seed)
            fds, pairs = _nsfn_training_pairs(splits, seed)
            t0 = time.time()
            tr_t = pair_tensors(emb, fds, pairs)
            va_t = pair_tensors(emb, [val], [vp])
            meta = {"variant": variant, "encoder": ENCODERS[kind][seed], "train_splits": list(splits),
                    "dataset_version": json.loads((Path(ROOT) / "dataset.json").read_text())["version"],
                    "n_train_pairs": int(len(tr_t.y)), "pos_frac": float(tr_t.y.mean())}
            out = OUT / "runs" / f"{variant}_s{seed}"
            model, summ = train_nsfn(tr_t, va_t, out, seed=seed,
                                     model_cfg={"emb_dim": tr_t.vis.shape[1] // 2, "use_visual": vis, "use_motion": mot},
                                     resume=a.resume, meta=meta)
            sc = load_nsfn_scorer(variant, seed)
            s = sc.pair_scores(val, vp.c, vp.q)
            thr = threshold_from_val(s, vp.label)
            pm = pair_eval(s, vp, thr, True)
            mats = matrices(sc, val)
            calib = calibrate_mapper(mats, val)
            agg = aggregate(run_maps(mats, val, calib["tau"], calib["margin"], calib["delta"], path_metrics=False))
            agg_f1 = aggregate(run_maps(mats, val, calib["tau_f1"], calib["margin_f1"], calib["delta"], path_metrics=False))
            rk = recall_at_k(mats, val)
            _json(OUT / "calibration" / f"{variant}_s{seed}.json", {**calib, "pair_thr": thr})
            rows.append({"seed": seed, "method": variant, **{f"mapF1pt_{k}": agg_f1[k] for k in ("pair_f1", "closure_precision", "closure_recall", "collapse_freq")}, "pair_thr": thr, **{f"pair_{k}": v for k, v in pm.items()},
                         **rk, **{f"map_{k}": v for k, v in agg.items()}, "tau": calib["tau"], "margin": calib["margin"],
                         "rule": calib["rule"], "train_seconds": summ["seconds"], "best_epoch": summ["best_epoch"],
                         "n_params": summ["n_params"]})
            print(f"[nsfn] {variant}_s{seed}: train {summ['seconds']}s ({summ['n_train_pairs']} pairs, best ep {summ['best_epoch']}) "
                  f"val AP={pm['ap']:.3f} AUROC={pm['auroc']:.3f} ECE={pm['ece']:.3f} R@1={rk['recall@1']:.3f} | map F1={agg['pair_f1']:.3f} "
                  f"P={agg['closure_precision']:.3f} R={agg['closure_recall']:.3f} collapse={agg['collapse_freq']:.2f} "
                  f"rule={calib['rule']} | F1pt {agg_f1['pair_f1']:.3f} total {time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    path = OUT / "val_nsfn.csv"
    if path.exists():
        df = pd.concat([pd.read_csv(path), df]).drop_duplicates(["seed", "method"], keep="last")
    df.to_csv(path, index=False)


# ----------------------------------------------------------------------------- selection (val only)
def _sel_key(row) -> tuple:
    met = row["rule"] == "precision>=0.9"
    return (met, row["map_closure_recall"] if met else row["map_pair_f1"])


def val_selection() -> dict[str, Any]:
    """Choices made on VAL only: best gate radius per visual source, best LF source and the
    strongest fair non-learned baseline (by val map pair-F1, seed-averaged; B1 included)."""
    vb = pd.read_csv(OUT / "val_baselines.csv")
    sel: dict[str, Any] = {"gated": {}}
    for vk in ("ring", "cnn", "gru"):
        g = vb[vb.method.str.startswith(f"Gated-{vk}-")]
        g = g.groupby("method").agg({"map_closure_recall": "mean", "map_pair_f1": "mean", "rule": lambda r: r.mode()[0]}).reset_index()
        sel["gated"][vk] = max(g.to_dict("records"), key=_sel_key)["method"]
    cands = [sel["gated"][v] for v in sel["gated"]] + [f"Prob-{v}" for v in ("ring", "cnn", "gru")]
    f1 = vb[vb.method.isin(cands)].groupby("method")["map_pair_f1"].mean().to_dict()
    ref = pd.read_csv(OUT / "gate1" / "reference_maps.csv")
    f1["B1"] = float(ref[(ref.split == "val_p05") & (ref.method == "B1")]["pair_f1"].iloc[0])
    sel["nonlearned_val_f1"] = f1
    sel["strongest_nonlearned"] = max(f1, key=f1.get)
    lf = vb[vb.method.str.startswith("LF-")].groupby("method")["map_pair_f1"].mean()
    sel["best_lf"] = lf.idxmax()
    _json(OUT / "val_selection.json", sel)
    return sel


# ----------------------------------------------------------------------------- test evaluation
def cmd_evaluate(a) -> None:
    from labyrinth.evaluation.fusion_benchmark import (aggregate, bench_pairs, get_fd, matrices, pair_eval, recall_at_k,
                                                        reference_maps, run_maps)
    from labyrinth.evaluation import calibration as cal

    sel = val_selection()
    print(f"[eval] val selection: {json.dumps(sel)}", flush=True)
    strongest = sel["strongest_nonlearned"]
    core = [m for m in (strongest, sel["best_lf"], "NSFN", "NSFN-varied") if m != "B1"]
    primary_all = list(dict.fromkeys(
        [f"V-{v}" for v in ("ring", "cnn", "gru")] + list(sel["gated"].values()) + [f"Prob-{v}" for v in ("ring", "cnn", "gru")]
        + [f"LF-{v}" for v in ("ring", "cnn", "gru")] + list(VARIANTS)))
    plan = {"test_id_p05": primary_all, **{s: core for s in SWEEP if s != "test_id_p05"},
            **{s: core for s in SHIFTS}}
    if a.splits:
        plan = {s: plan[s] for s in a.splits}
    pair_rows, map_rows, per_rows, rel = [], [], [], {}
    out = OUT / "test"
    out.mkdir(parents=True, exist_ok=True)
    for split, methods in plan.items():
        fd = get_fd(ROOT, split)
        gp, sp = bench_pairs(fd, "genuine"), bench_pairs(fd, "short")
        for kind in ("B0", "B1", "oracle"):
            per = reference_maps(fd, kind)
            agg = aggregate(per)
            map_rows.append({"split": split, "method": kind, "seed": -1, "op": "n/a", **agg})
            per_rows += [{"split": split, "method": kind, "seed": -1, "op": "n/a", **p} for p in per]
        for seed in a.seeds:
            scorers = build_baselines(seed, log=False)
            for m in methods:
                if m.startswith("NSFN"):
                    sc = load_nsfn_scorer(m, seed)
                else:
                    if m.endswith("ring") or "-ring-" in m:
                        if seed > 0:
                            continue  # deterministic
                    sc = scorers[m]
                calib = json.loads((OUT / "calibration" / f"{m}_s{seed}.json").read_text())
                t0 = time.time()
                for pool, pairs in (("genuine", gp), ("short", sp)):
                    s = sc.pair_scores(fd, pairs.c, pairs.q)
                    pm = pair_eval(s, pairs, calib["pair_thr"], sc.probabilistic)
                    pair_rows.append({"split": split, "method": m, "seed": seed, "pool": pool, **pm})
                    if pool == "genuine" and sc.probabilistic and split == "test_id_p05":
                        r = cal.reliability(cal.sigmoid(np.nan_to_num(s, neginf=-50, posinf=50)), pairs.label, 15)
                        rel[f"{m}_s{seed}"] = {k: v.tolist() for k, v in r.items()}
                mats = matrices(sc, fd)
                rk = recall_at_k(mats, fd)
                pair_rows[-2].update(rk)
                for op, tau, mg in (("safe", calib["tau"], calib["margin"]), ("f1", calib["tau_f1"], calib["margin_f1"])):
                    per = run_maps(mats, fd, tau, mg, calib["delta"])
                    agg = aggregate(per)
                    map_rows.append({"split": split, "method": m, "seed": seed, "op": op, "rule": calib["rule"], **agg})
                    per_rows += [{"split": split, "method": m, "seed": seed, "op": op, **p} for p in per]
                a_ = map_rows[-2]
                print(f"[eval] {split} {m}_s{seed}: AP={pair_rows[-2]['ap']:.3f} R@1={rk['recall@1']:.3f} | safe F1={a_['pair_f1']:.3f} "
                      f"P={a_['closure_precision']:.3f} R={a_['closure_recall']:.3f} collapse={a_['collapse_freq']:.2f} | "
                      f"f1-op F1={map_rows[-1]['pair_f1']:.3f} ({time.time() - t0:.0f}s)", flush=True)
                del mats
        # write incrementally (long run)
        pd.DataFrame(pair_rows).to_csv(out / "pair_metrics.csv", index=False)
        pd.DataFrame(map_rows).to_csv(out / "map_metrics.csv", index=False)
        pd.DataFrame(per_rows).to_csv(out / "map_per_maze.csv", index=False)
        _json(out / "reliability_test_id_p05.json", rel)


def cmd_primary(a) -> None:
    """Pre-registered primary comparison on test_id_p05 (safe operating point)."""
    from labyrinth.evaluation.fusion_benchmark import paired_bootstrap

    sel = json.loads((OUT / "val_selection.json").read_text())
    per = pd.read_csv(OUT / "test" / "map_per_maze.csv", keep_default_na=False, na_values=[""])
    per = per[per.split == "test_id_p05"]
    base = sel["strongest_nonlearned"]
    res: dict[str, Any] = {"baseline": base, "metric": "per-maze pair F1 (seed-averaged)"}
    for op in ("safe", "f1"):
        def per_maze(method: str) -> pd.DataFrame:
            d = per[(per.method == method) & ((per.op == op) | (per.op == "n/a"))]
            return d.groupby("traj_id")[["pair_f1", "incorrect_merges", "correct_closures", "pred_closures", "collapsed"]].mean()
        n, b = per_maze("NSFN"), per_maze(base)
        out = {}
        for k in ("pair_f1", "incorrect_merges"):
            out[k] = paired_bootstrap(n[k].to_numpy(), b[k].to_numpy())
        rng = np.random.default_rng(0)
        idx = np.arange(len(n))
        diffs = []
        for _ in range(2000):
            s = rng.choice(idx, len(idx))
            pn = n["correct_closures"].to_numpy()[s].sum() / max(n["pred_closures"].to_numpy()[s].sum(), 1e-9)
            pb = b["correct_closures"].to_numpy()[s].sum() / max(b["pred_closures"].to_numpy()[s].sum(), 1e-9)
            diffs.append(pn - pb)
        out["closure_precision"] = {"nsfn": float(n.correct_closures.sum() / n.pred_closures.sum()),
                                    "baseline": float(b.correct_closures.sum() / max(b.pred_closures.sum(), 1e-9)),
                                    "diff_ci": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]}
        out["collapse_freq"] = {"nsfn": float(n.collapsed.mean()), "baseline": float(b.collapsed.mean())}
        out["nsfn_f1_mean"], out["baseline_f1_mean"] = float(n.pair_f1.mean()), float(b.pair_f1.mean())
        res[op] = out
    _json(OUT / "primary_comparison.json", res)
    print(json.dumps(res, indent=1))


def cmd_visualize(a) -> None:
    """Replay one test trajectory: truth vs dead reckoning, observation, the method's map, closure info."""
    import matplotlib
    matplotlib.use("Agg")
    from labyrinth.evaluation.fusion_benchmark import MAX_DEGREE, get_fd
    from labyrinth.models.mapping import build_map, dead_reckoning_map
    from labyrinth.visualization.replay import ReplayFigure, export_replay, load_maze

    fd = get_fd(ROOT, a.split)
    d = fd.d
    s, e = int(d.traj_start[a.traj]), int(d.traj_end[a.traj])
    if a.method == "B1":
        res, thr = dead_reckoning_map(d.prev_action[s:e], d.moved[s:e]), float("nan")
    else:
        sc = load_nsfn_scorer(a.method, a.seed) if a.method.startswith("NSFN") else build_baselines(a.seed, log=False)[a.method]
        calib = json.loads((OUT / "calibration" / f"{a.method}_s{a.seed}.json").read_text())
        M = sc.matrix(fd, a.traj)
        thr = calib["tau"]
        res = build_map(M, d.moved[s:e], thr, calib["margin"], defer_threshold=thr - calib["delta"], max_degree=MAX_DEGREE)
    # dead-reckoned track -> world frame (alignment uses the true start pose: DISPLAY ONLY)
    dr = fd.dr[s:e, :2].copy()
    for _ in range(int(d.headings()[s])):
        dr = np.stack([dr[:, 1], -dr[:, 0]], axis=1)
    dr = dr + d.positions()[s]
    fig = ReplayFigure(d, a.traj, load_maze(ROOT, a.split, a.traj), res, thr, dr_track=dr,
                       method=f"{a.method} (seed {a.seed})", title=f"{a.split} traj {a.traj} | {a.method}")
    out = export_replay(fig, Path(a.out), every=a.every, max_frames=a.max_frames)
    print(f"saved {out}")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="labyrinth.phase2")
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build-data"); b.add_argument("--config", default="configs/dataset_v2.yaml"); b.set_defaults(fn=cmd_build_data)
    g = sub.add_parser("gate1"); g.set_defaults(fn=cmd_gate1)
    v = sub.add_parser("baselines"); v.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2]); v.set_defaults(fn=cmd_baselines)
    t = sub.add_parser("train"); t.add_argument("--variants", nargs="+", default=list(VARIANTS))
    t.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2]); t.add_argument("--resume", action="store_true")
    t.set_defaults(fn=cmd_train)
    e = sub.add_parser("evaluate"); e.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    e.add_argument("--splits", nargs="*", default=None); e.set_defaults(fn=cmd_evaluate)
    q = sub.add_parser("primary"); q.set_defaults(fn=cmd_primary)
    r = sub.add_parser("visualize"); r.add_argument("--method", default="NSFN"); r.add_argument("--seed", type=int, default=0)
    r.add_argument("--split", default="test_id_p05"); r.add_argument("--traj", type=int, default=4)
    r.add_argument("--out", default="artifacts/phase2_replay.gif"); r.add_argument("--every", type=int, default=2)
    r.add_argument("--max-frames", type=int, default=150); r.set_defaults(fn=cmd_visualize)
    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
