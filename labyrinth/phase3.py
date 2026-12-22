"""Phase III orchestration (protocol: docs/PHASE_III_PROTOCOL.md).

    python -m labyrinth.phase3 build-data
    python -m labyrinth.phase3 prep            # Platt fits + reliability tracks (setting E) + estimator accuracy
    python -m labyrinth.phase3 train           # RANF A1-A4 (long + short-only) x 3 seeds
    python -m labyrinth.phase3 dev             # development evaluation, selection, H3/H4 on dev
    python -m labyrinth.phase3 freeze          # writes experiments/phase3/frozen.json
    LABYRINTH_PROTECTED_EVAL=1 python -m labyrinth.phase3 protected
"""

from __future__ import annotations

import argparse
import json
import time
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from labyrinth.models.motion_prior import ReliabilityEstimator, log_lr_odo, one_slip_counts

ROOT2, ROOT3 = "data/labyrinth_v2", "data/labyrinth_v3"
OUT = Path("experiments/phase3")
EPS = 0.01
EPS0 = 1e-4        # amendment B2: reliability-dependent denominator (see motion_prior.log_lr_odo)
PRIOR_SCALE = 0.03   # amendment B1: chosen on dev (scripts/phase3_prior_select.py)
SEEDS = (0, 1, 2)
TRAIN_SHORT = [(ROOT2, "train_p01"), (ROOT2, "train_p03"), (ROOT2, "train_p05"), (ROOT2, "train_p10"), (ROOT3, "train_p00")]
TRAIN_LONG = [(ROOT3, f"train_long_p{x}") for x in ("00", "01", "03", "05", "10")]
DEV = ["dev_p05", "dev_p00", "dev_p01", "dev_p10", "dev_long_p05", "dev_app_p05", "dev_var"]
PROTECTED = ["pt_id_p00", "pt_id_p01", "pt_id_p03", "pt_id_p05", "pt_id_p10", "pt_id_p15", "pt_long_p05", "pt_long_p01",
             "pt_struct_p05", "pt_app_p05", "pt_app_noisy_p05", "pt_flip_q05", "pt_var"]
VARIANTS = ("A1", "A2", "A3", "A4")


def _json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))


def get(root: str, split: str):
    from labyrinth.evaluation.fusion_benchmark import get_fd

    return get_fd(root, split)


def free(root: str, split: str) -> None:
    from labyrinth.evaluation import fusion_benchmark as fb

    fb._FD.pop((root, split), None)


# ----------------------------------------------------------------------------- per-seed context
class Ctx:
    """Frozen encoder + train-fitted Platt model + reliability estimator for one encoder seed."""

    def __init__(self, seed: int, kind: str = "gru", checkpoint: str | None = None):
        from sklearn.linear_model import LogisticRegression

        from labyrinth.evaluation.fusion_scorers import Embeddings
        from labyrinth.phase2 import ENCODERS

        self.seed, self.kind = seed, kind
        ck = checkpoint or ENCODERS[kind][seed]
        self.tag = f"{kind}_s{seed}" if checkpoint is None else Path(checkpoint).parent.name
        self.emb = Embeddings(self.tag, ck)
        cache = OUT / "platt" / f"{self.tag}.json"
        if cache.exists():
            pl = json.loads(cache.read_text())
        else:
            tr = get(ROOT2, "train_p05")
            E = self.emb.get(tr)
            pairs = tr.sample_pairs(np.random.default_rng([seed, 991, 0]), pool="mixed")
            cos = (E[pairs.c] * E[pairs.q]).sum(1)
            lr = LogisticRegression(C=1e6, max_iter=1000).fit(cos[:, None], pairs.label)
            pl = {"a": float(lr.coef_[0, 0]), "b": float(lr.intercept_[0]), "pos_frac": float(pairs.label.mean())}
            _json(cache, pl)
        self.a, self.b, self.pos_frac = pl["a"], pl["b"], pl["pos_frac"]
        self.est = ReliabilityEstimator(self.a, self.b, self.pos_frac, prior_scale=PRIOR_SCALE)

    # ---- reliability tracks (per frame) ----
    def ptrack(self, fd, setting: str) -> np.ndarray:
        d = fd.d
        if setting == "F":
            return np.full(d.n, 0.05)
        if setting == "K":
            cfg = json.loads((d.root / "dataset.json").read_text())["config"]["derived"].get(d.split, {})
            out = np.full(d.n, float(cfg.get("turn_slip", 0.0)))
            if cfg.get("slip_schedule"):
                for s, e in zip(d.traj_start, d.traj_end):
                    frac = np.arange(e - s) / max(e - s, 1)
                    for f0, pv in cfg["slip_schedule"]:
                        out[s:e][frac >= f0] = pv
            return out
        path = OUT / "cache" / f"pE_{self.tag}" / d.root.name / f"{d.split}.npy"
        if path.exists():
            return np.load(path)
        E = self.emb.get(fd)
        out = np.empty(d.n)
        for s, e in zip(d.traj_start, d.traj_end):
            out[s:e], _ = self.est.estimate(fd.dr[s:e, :2], fd.turns_cum[s:e], fd.arrival[s:e], E[s:e])
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, out)
        return out

    # ---- pair inputs ----
    def m1(self, fd, c: np.ndarray, q: np.ndarray) -> np.ndarray:
        d = fd.d
        out = np.zeros(len(c), dtype=np.int64)
        order = np.argsort(q, kind="stable")
        uq, starts = np.unique(q[order], return_index=True)
        ends = np.r_[starts[1:], len(order)]
        for qq, a, b in zip(uq, starts, ends):
            idx = order[a:b]
            s = int(d.traj_start[d.traj_id[qq]])
            e = int(d.traj_end[d.traj_id[qq]])
            cnt = one_slip_counts(fd.dr[s:e, :2], d.prev_action[s:e], d.t[s:e] > 0, int(qq - s))
            out[idx] = cnt[c[idx] - s]
        return out

    def inputs(self, fd, c: np.ndarray, q: np.ndarray, ptr: np.ndarray, m1: np.ndarray | None = None) -> dict[str, np.ndarray]:
        from labyrinth.models.neural_fusion import visual_pair_features

        E = self.emb.get(fd)
        cos = (E[c] * E[q]).sum(1)
        p = ptr[q]
        mot = np.column_stack([fd.motion_features(c, q), np.log(p + 1e-3)]).astype(np.float32)
        l1, n = fd.odometry_terms(c, q)
        dz = l1 == 0
        if m1 is None:
            m1 = self.m1(fd, c, q)
        llr = np.clip(log_lr_odo(dz, m1, n, p, EPS, eps0=EPS0), -30, 30)
        with np.errstate(divide="ignore"):
            lp0 = np.clip(n * np.log1p(-p), -30, 0)
        ana = np.column_stack([dz, np.log1p(m1), lp0 / 10, llr / 10]).astype(np.float32)
        base = np.clip(self.a * cos + self.b + llr, -40, 40).astype(np.float32)
        return {"vis": visual_pair_features(E[c], E[q]), "mot": mot, "ana": ana, "base": base, "cos": cos,
                "llr": llr, "dz": dz, "n": n, "p": p, "dt": (q - c).astype(np.float32)}


# ----------------------------------------------------------------------------- scorers
class P3Scorer:
    """name, and score(inputs) -> logits. All use identical inputs from Ctx.inputs."""

    def __init__(self, name: str, ctx: Ctx, model=None):
        self.name, self.ctx, self.model = name, ctx, model

    def score(self, x: dict[str, np.ndarray]) -> np.ndarray:
        if self.name == "B6":
            return x["base"]
        if self.name == "B5":  # Phase II no-slip likelihood with the setting's p
            with np.errstate(divide="ignore", invalid="ignore"):
                q0 = np.exp(np.maximum(x["n"], 0) * np.log1p(-x["p"]))
                lr = np.where(x["dz"], np.log(q0 / EPS + (1 - q0)), np.log(np.maximum(1 - q0, 1e-300)))
            return np.clip(self.ctx.a * x["cos"] + self.ctx.b + np.clip(lr, -30, 30), -40, 40).astype(np.float32)
        if self.name == "V":
            return x["cos"].astype(np.float32)
        import torch

        with torch.no_grad():
            return self.model(*(torch.from_numpy(np.ascontiguousarray(x[k])) for k in ("vis", "mot", "ana", "base"))).numpy()

    def pair_scores(self, fd, c, q, ptr):
        return self.score(self.ctx.inputs(fd, c, q, ptr))

    def matrix(self, fd, tr: int, ptr: np.ndarray) -> np.ndarray:
        d = fd.d
        s, e = int(d.traj_start[tr]), int(d.traj_end[tr])
        M = np.full((e - s, e - s), -np.inf, dtype=np.float32)
        P, acts, t0 = fd.dr[s:e, :2], d.prev_action[s:e], d.t[s:e] > 0
        for r in np.flatnonzero(fd.arrival[s:e]):
            if r == 0:
                continue
            c = np.arange(s, s + r)
            q = np.full(r, s + r)
            m1 = one_slip_counts(P, acts, t0, int(r))
            M[r, :r] = self.score(self.ctx.inputs(fd, c, q, ptr, m1=m1))
        return M


def load_variant(name: str, ctx: Ctx) -> P3Scorer:
    from labyrinth.training.train_ranf import load_ranf

    if name in ("B5", "B6", "V"):
        return P3Scorer(name, ctx)
    return P3Scorer(name, ctx, load_ranf(OUT / "runs" / f"{name}_{ctx.tag}" / "best.pt"))


# ----------------------------------------------------------------------------- data
def cmd_build_data(a) -> None:
    from labyrinth.datasets.protected import build_v3

    build_v3(yaml.safe_load(Path(a.config).read_text()), Path("data"), Path("docs/phase3_protected_manifest.json"))


def cmd_prep(a) -> None:
    """Platt fits, setting-E reliability tracks for train/dev splits, estimator accuracy on dev."""
    rows = []
    for seed in a.seeds:
        ctx = Ctx(seed)
        for root, sp in TRAIN_SHORT + TRAIN_LONG + [(ROOT3, s) for s in DEV]:
            fd = get(root, sp)
            t0 = time.time()
            pe = ctx.ptrack(fd, "E")
            pk = ctx.ptrack(fd, "K")
            arr = fd.arrival
            err = np.abs(pe[arr] - pk[arr])
            rows.append({"seed": seed, "split": sp, "p_true_mean": float(pk.mean()), "p_hat_mean": float(pe[arr].mean()),
                         "abs_err_mean": float(err.mean()), "p_hat_end_mean": float(
                             np.mean([pe[e - 1] for e in fd.d.traj_end])), "seconds": round(time.time() - t0, 1)})
            print(f"[prep s{seed}] {sp}: true p={rows[-1]['p_true_mean']:.3f} p_hat={rows[-1]['p_hat_mean']:.3f} "
                  f"|err|={rows[-1]['abs_err_mean']:.3f} ({rows[-1]['seconds']}s)", flush=True)
            if root == ROOT3 and sp.startswith("train_long"):
                free(root, sp)
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "estimator_accuracy.csv", index=False)


# ----------------------------------------------------------------------------- training
def _tensors(ctx: Ctx, splits, setting: str, max_q: int, seed: int, pool: str = "mixed"):
    from labyrinth.training.train_ranf import RanfTensors

    parts = {k: [] for k in ("vis", "mot", "ana", "base", "y", "dt")}
    for root, sp in splits:
        fd = get(root, sp)
        ptr = ctx.ptrack(fd, setting)
        p = fd.sample_pairs(np.random.default_rng([seed, zlib.crc32(sp.encode()), 7]), pool=pool, max_queries=max_q)
        x = ctx.inputs(fd, p.c, p.q, ptr)
        for k in ("vis", "mot", "ana", "base", "dt"):
            parts[k].append(x[k].astype(np.float32))
        parts["y"].append(p.label.astype(np.float32))
        if root == ROOT3 and sp.startswith("train_long"):
            free(root, sp)
    return RanfTensors(**{k: np.concatenate(v) for k, v in parts.items()})


def _dev_tensors(ctx: Ctx, setting: str = "E"):
    from labyrinth.evaluation.fusion_benchmark import bench_pairs
    from labyrinth.training.train_ranf import RanfTensors

    parts = {k: [] for k in ("vis", "mot", "ana", "base", "y", "dt")}
    for sp in ("dev_p05", "dev_long_p05"):
        fd = get(ROOT3, sp)
        p = bench_pairs(fd)
        x = ctx.inputs(fd, p.c, p.q, ctx.ptrack(fd, setting))
        for k in ("vis", "mot", "ana", "base", "dt"):
            parts[k].append(x[k].astype(np.float32))
        parts["y"].append(p.label.astype(np.float32))
    return RanfTensors(**{k: np.concatenate(v) for k, v in parts.items()})


def cmd_train(a) -> None:
    from labyrinth.training.train_ranf import train_ranf

    for seed in a.seeds:
        ctx = Ctx(seed)
        t0 = time.time()
        long_t = _tensors(ctx, TRAIN_SHORT + TRAIN_LONG, "E", a.max_queries, seed)
        short_t = _tensors(ctx, TRAIN_SHORT, "E", a.max_queries, seed) if a.short else None
        val = _dev_tensors(ctx)
        print(f"[train s{seed}] features: long+short {len(long_t)} pairs, short-only "
              f"{len(short_t) if short_t is not None else 0}, dev {len(val)} ({time.time() - t0:.0f}s)", flush=True)
        for v in a.variants:
            for tag, data in (("", long_t), ("-short", short_t)):
                if tag and not a.short:
                    continue
                name = f"{v}{tag}"
                model, s = train_ranf(data, val, OUT / "runs" / f"{name}_{ctx.tag}", variant=v, seed=seed,
                                      meta={"train": "short+long" if not tag else "short", "setting": "E",
                                            "encoder": ctx.tag}, resume=a.resume)
                print(f"[train s{seed}] {name}: dev AP={s['best_val_ap']:.3f} steps={s['steps']} {s['seconds']}s "
                      f"params={s['n_params']}", flush=True)


# ----------------------------------------------------------------------------- evaluation helpers
def evaluate_split(scorers: list[P3Scorer], root: str, split: str, setting: str, calib: dict[str, dict],
                   confirm_variants: tuple[str, ...] = ()) -> tuple[list[dict], list[dict], list[dict]]:
    """Pair metrics + map metrics (frozen calib) for each scorer on one split."""
    from labyrinth.evaluation.fusion_benchmark import aggregate, bench_pairs, pair_eval, recall_at_k, reference_maps, run_maps

    fd = get(root, split)
    gp = bench_pairs(fd)
    pair_rows, map_rows, per_rows = [], [], []
    for kind in ("B1", "B0"):
        per = reference_maps(fd, kind)
        map_rows.append({"split": split, "method": kind, "seed": -1, "setting": "-", "mapper": "-", **aggregate(per)})
        per_rows += [{"split": split, "method": kind, "seed": -1, "setting": "-", "mapper": "-", **p} for p in per]
    for sc in scorers:
        ptr = sc.ctx.ptrack(fd, setting)
        key = f"{sc.name}|{sc.ctx.tag}"
        cb = calib[key]
        t0 = time.time()
        s = sc.pair_scores(fd, gp.c, gp.q, ptr)
        pm = pair_eval(s, gp, cb["pair_thr"], sc.name != "V")
        mats = [sc.matrix(fd, tr, ptr) for tr in range(fd.d.n_traj)]
        pm.update(recall_at_k(mats, fd))
        pair_rows.append({"split": split, "method": sc.name, "seed": sc.ctx.seed, "setting": setting, **pm})
        for mapper in ("plain",) + (("confirm",) if sc.name in confirm_variants else ()):
            per = run_maps(mats, fd, cb["tau"], cb["margin"], cb["delta"], confirm=(mapper == "confirm"))
            agg = aggregate(per)
            map_rows.append({"split": split, "method": sc.name, "seed": sc.ctx.seed, "setting": setting, "mapper": mapper,
                             "score_seconds": round(time.time() - t0, 1), **agg})
            per_rows += [{"split": split, "method": sc.name, "seed": sc.ctx.seed, "setting": setting, "mapper": mapper, **p}
                         for p in per]
        print(f"[eval] {split} {setting} {sc.name}_{sc.ctx.tag}: AP={pm['ap']:.3f} R@1={pm['recall@1']:.3f} | "
              f"F1={map_rows[-1 - (1 if sc.name in confirm_variants else 0)]['pair_f1']:.3f} "
              f"P={map_rows[-1 - (1 if sc.name in confirm_variants else 0)]['closure_precision']:.3f} "
              f"R={map_rows[-1 - (1 if sc.name in confirm_variants else 0)]['closure_recall']:.3f}"
              + (f" | confirm F1={map_rows[-1]['pair_f1']:.3f} P={map_rows[-1]['closure_precision']:.3f} "
                 f"R={map_rows[-1]['closure_recall']:.3f}" if sc.name in confirm_variants else "")
              + f" ({time.time() - t0:.0f}s)", flush=True)
        del mats
    return pair_rows, map_rows, per_rows


def calibrate_all(scorers: list[P3Scorer], setting: str = "E") -> dict[str, dict]:
    from labyrinth.evaluation.fusion_benchmark import bench_pairs, calibrate_mapper, threshold_from_val

    fd = get(ROOT3, "dev_p05")
    gp = bench_pairs(fd)
    path = OUT / "calibration.json"
    calib = json.loads(path.read_text()) if path.exists() else {}
    for sc in scorers:
        key = f"{sc.name}|{sc.ctx.tag}"
        if key in calib:
            continue
        ptr = sc.ctx.ptrack(fd, setting)
        thr = threshold_from_val(sc.pair_scores(fd, gp.c, gp.q, ptr), gp.label)
        mats = [sc.matrix(fd, tr, ptr) for tr in range(fd.d.n_traj)]
        c = calibrate_mapper(mats, fd)
        calib[key] = {"tau": c["tau"], "margin": c["margin"], "delta": c["delta"], "rule": c["rule"], "pair_thr": thr}
        _json(path, calib)
        print(f"[calib] {key}: tau={c['tau']:.3f} margin={c['margin']} rule={c['rule']}", flush=True)
    return calib


def cmd_dev(a) -> None:
    methods = list(a.methods)
    out = OUT / "dev"
    out.mkdir(parents=True, exist_ok=True)
    P, M, Q = [], [], []
    for seed in a.seeds:
        ctx = Ctx(seed)
        scorers = [load_variant(m, ctx) for m in methods]
        calib = calibrate_all(scorers)
        for split in a.splits:
            settings = ("E", "F", "K") if split in ("dev_var", "dev_p00") else ("E",)
            for st in settings:
                p, m, q = evaluate_split(scorers, ROOT3, split, st, calib, confirm_variants=tuple(a.confirm))
                P += p
                M += m
                Q += q
            pd.DataFrame(P).to_csv(out / f"pair_metrics{a.tag}.csv", index=False)
            pd.DataFrame(M).to_csv(out / f"map_metrics{a.tag}.csv", index=False)
            pd.DataFrame(Q).to_csv(out / f"map_per_maze{a.tag}.csv", index=False)


# ----------------------------------------------------------------------------- selection, freeze
TOL = {"fm_increase": 0.5, "precision_drop": 0.02, "recall_floor": 0.20}


def _agg_methods(mm: pd.DataFrame, split: str, setting: str = "E", mapper: str = "plain") -> pd.DataFrame:
    d = mm[(mm.split == split) & (((mm.setting == setting) & (mm.mapper == mapper)) | (mm.method.isin(["B1", "B0"])))]
    return d.groupby("method")[["pair_f1", "closure_precision", "closure_recall", "false_merges_per_maze",
                                "collapse_freq"]].mean()


def cmd_select(a) -> dict:
    """Dev-only choice of the strongest fair non-learned baseline and the final neural candidate."""
    mm = pd.read_csv(OUT / "dev" / "map_metrics.csv", keep_default_na=False, na_values=[""])
    g = _agg_methods(mm, "dev_p05")
    base_cands = [m for m in ("B1", "B5", "B6") if m in g.index]
    baseline = max(base_cands, key=lambda m: g.loc[m, "pair_f1"])
    b = g.loc[baseline]
    rows = {}
    for m in ("A2", "A3", "A4"):
        if m not in g.index:
            continue
        r = g.loc[m]
        ok = (r.false_merges_per_maze - b.false_merges_per_maze <= TOL["fm_increase"]
              and b.closure_precision - r.closure_precision <= TOL["precision_drop"]
              and r.closure_recall >= TOL["recall_floor"] and r.collapse_freq <= b.collapse_freq)
        rows[m] = {"pair_f1": float(r.pair_f1), "within_tolerances": bool(ok)}
    ok_set = {m: v for m, v in rows.items() if v["within_tolerances"]}
    pool = ok_set or rows
    final = max(pool, key=lambda m: pool[m]["pair_f1"])
    sel = {"baseline": baseline, "baseline_dev": g.loc[baseline].to_dict(), "final": final, "candidates": rows,
           "final_within_tolerances": bool(ok_set), "dev_table": g.round(4).to_dict(orient="index"), "tolerances": TOL}
    _json(OUT / "dev_selection.json", sel)
    print(json.dumps(sel, indent=1))
    return sel


def cmd_freeze(a) -> None:
    import hashlib

    sel = json.loads((OUT / "dev_selection.json").read_text())
    man = Path("docs/phase3_protected_manifest.json")
    frozen = {"final": sel["final"], "baseline": sel["baseline"], "control": "A1", "short_ablation": f"{sel['final']}-short",
              "h5": {"cnn": f"{sel['final']}@cnn", "cnn_aug": f"{sel['final']}@cnn_aug"},
              "setting_primary": "E", "eps": EPS, "eps0": EPS0, "prior_scale": PRIOR_SCALE, "tolerances": TOL,
              "calibration": json.loads((OUT / "calibration.json").read_text()),
              "manifest_sha256": hashlib.sha256(man.read_bytes()).hexdigest(),
              "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    _json(OUT / "frozen.json", frozen)
    print(f"frozen: final={frozen['final']} baseline={frozen['baseline']} manifest={frozen['manifest_sha256'][:12]}")


# ----------------------------------------------------------------------------- H5 encoders
def aug_checkpoints() -> list[str]:
    runs = sorted(Path("experiments").glob("2026*_cnn_aug_s?"))
    by_seed = {}
    for r in runs:  # latest run per seed
        by_seed[int(r.name[-1])] = str(r / "best.pt")
    return [by_seed[s] for s in sorted(by_seed)]


def cmd_train_h5(a) -> None:
    """Train the final variant on frozen Phase I CNN and on the appearance-augmented CNN."""
    from labyrinth.training.train_ranf import train_ranf

    variant = json.loads((OUT / "dev_selection.json").read_text())["final"]
    aug = aug_checkpoints()
    for seed in a.seeds:
        for ctx in (Ctx(seed, "cnn"), Ctx(seed, "cnn", checkpoint=aug[seed])):
            data = _tensors(ctx, TRAIN_SHORT + TRAIN_LONG, "E", a.max_queries, seed)
            val = _dev_tensors(ctx)
            _, s = train_ranf(data, val, OUT / "runs" / f"{variant}_{ctx.tag}", variant=variant, seed=seed,
                              meta={"train": "short+long", "setting": "E", "encoder": ctx.tag})
            print(f"[h5 s{seed}] {variant}_{ctx.tag}: dev AP={s['best_val_ap']:.3f} {s['seconds']}s", flush=True)


def h5_scorers(variant: str, seed: int) -> list[P3Scorer]:
    aug = aug_checkpoints()
    out = []
    for ctx, label in ((Ctx(seed, "cnn"), "@cnn"), (Ctx(seed, "cnn", checkpoint=aug[seed]), "@cnn_aug")):
        sc = load_variant(variant, ctx)
        sc.name = f"{variant}{label}"
        out.append(sc)
    return out


def cmd_dev_h5(a) -> None:
    """Calibrate (dev_p05) and evaluate the H5 scorers on dev_p05 and dev_app_p05."""
    variant = json.loads((OUT / "dev_selection.json").read_text())["final"]
    out = OUT / "dev"
    P, M, Q = [], [], []
    for seed in a.seeds:
        scs = h5_scorers(variant, seed)
        calib = calibrate_all(scs)
        for split in ("dev_p05", "dev_app_p05"):
            p, m, q = evaluate_split(scs, ROOT3, split, "E", calib)
            P += p; M += m; Q += q
    pd.DataFrame(P).to_csv(out / "h5_pair_metrics.csv", index=False)
    pd.DataFrame(M).to_csv(out / "h5_map_metrics.csv", index=False)
    pd.DataFrame(Q).to_csv(out / "h5_map_per_maze.csv", index=False)


# ----------------------------------------------------------------------------- protected evaluation
def protected_plan(fr: dict) -> dict[str, dict]:
    f, b = fr["final"], fr["baseline"]
    core = [m for m in dict.fromkeys([f, b, "B6"]) if m != "B1"]  # B1 is always computed as a reference map
    plan = {"pt_id_p05": {"methods": list(dict.fromkeys(core + ["A1", "B5", fr["short_ablation"]])), "settings": ("E",),
                          "confirm": tuple(m for m in (f, b) if m != "B1"), "h5": True}}
    for sp in ("pt_id_p00", "pt_id_p01", "pt_id_p03", "pt_id_p10", "pt_id_p15", "pt_struct_p05", "pt_flip_q05"):
        plan[sp] = {"methods": core, "settings": ("E",) if sp != "pt_id_p00" else ("E", "F"), "confirm": (), "h5": False}
    for sp in ("pt_long_p05", "pt_long_p01"):
        plan[sp] = {"methods": list(dict.fromkeys(core + ["A1", fr["short_ablation"]])), "settings": ("E",), "confirm": (),
                    "h5": False}
    for sp in ("pt_app_p05", "pt_app_noisy_p05"):
        plan[sp] = {"methods": core, "settings": ("E",), "confirm": (), "h5": True}
    plan["pt_var"] = {"methods": core, "settings": ("E", "F", "K"), "confirm": (), "h5": False}
    return plan


def cmd_protected(a) -> None:
    import hashlib
    import os

    from labyrinth.datasets.protected import verify_manifest

    if os.environ.get("LABYRINTH_PROTECTED_EVAL") != "1":
        raise SystemExit("set LABYRINTH_PROTECTED_EVAL=1 for the single, frozen protected evaluation")
    fr = json.loads((OUT / "frozen.json").read_text())
    man_path = Path("docs/phase3_protected_manifest.json")
    if hashlib.sha256(man_path.read_bytes()).hexdigest() != fr["manifest_sha256"]:
        raise SystemExit("manifest changed since freeze")
    bad = verify_manifest(Path("data"), json.loads(man_path.read_text()))
    if bad:
        raise SystemExit(f"protected files changed: {bad}")
    out = OUT / "protected"
    if (out / "map_metrics.csv").exists() and not a.resume:
        raise SystemExit("protected results already exist; the protected evaluation runs once")
    out.mkdir(parents=True, exist_ok=True)
    calib = fr["calibration"]
    plan = protected_plan(fr)
    if a.splits:
        plan = {k: v for k, v in plan.items() if k in a.splits}
    P, M, Q = ([], [], []) if not a.resume else [pd.read_csv(out / f).to_dict("records") for f in
                                                 ("pair_metrics.csv", "map_metrics.csv", "map_per_maze.csv")]
    done = {r["split"] for r in M}
    for split, spec in plan.items():
        if split in done:
            continue
        for seed in SEEDS:
            ctx = Ctx(seed)
            scorers = [load_variant(m, ctx) for m in spec["methods"]]
            if spec["h5"]:
                scorers += h5_scorers(fr["final"], seed)
            for st in spec["settings"]:
                sc_list = scorers if st == "E" else [s for s in scorers if s.name in (fr["final"], "B6")]
                p, m, q = evaluate_split(sc_list, ROOT3, split, st, calib, confirm_variants=tuple(spec["confirm"]))
                if seed > 0:  # references are seed-independent
                    m = [r for r in m if r["method"] not in ("B0", "B1")]
                    q = [r for r in q if r["method"] not in ("B0", "B1")]
                P += p; M += m; Q += q
        free(ROOT3, split)
        pd.DataFrame(P).to_csv(out / "pair_metrics.csv", index=False)
        pd.DataFrame(M).to_csv(out / "map_metrics.csv", index=False)
        pd.DataFrame(Q).to_csv(out / "map_per_maze.csv", index=False)
        print(f"[protected] {split} done", flush=True)


def cmd_protected_gap(a) -> None:
    """H2 detail (part of the single protected evaluation): pair AP by revisit gap on pt_long_p05."""
    import os

    from labyrinth.evaluation.fusion_benchmark import bench_pairs
    from labyrinth.evaluation.metrics import binary_metrics

    if os.environ.get("LABYRINTH_PROTECTED_EVAL") != "1":
        raise SystemExit("protected evaluation only")
    fr = json.loads((OUT / "frozen.json").read_text())
    bins = [20, 60, 150, 400, 1000, 10**9]
    rows = []
    fd = get(ROOT3, "pt_long_p05")
    p = bench_pairs(fd)
    dt = p.q - p.c
    for seed in SEEDS:
        ctx = Ctx(seed)
        ptr = ctx.ptrack(fd, "E")
        x = ctx.inputs(fd, p.c, p.q, ptr)
        for m in (fr["final"], "A1", fr["short_ablation"], "B6", "V"):
            s = load_variant(m, ctx).score(x)
            s = np.where(np.isfinite(s), s, np.where(s > 0, 50.0, -50.0))
            for lo, hi in zip(bins[:-1], bins[1:]):
                k = (dt >= lo) & (dt < hi)
                if k.sum() >= 50 and 0 < p.label[k].sum() < k.sum():
                    rows.append({"seed": seed, "method": m, "dt_bin": f"[{lo},{hi})", "n": int(k.sum()),
                                 "ap": binary_metrics(s[k], p.label[k])["ap"]})
    df = pd.DataFrame(rows)
    out = df.groupby(["method", "dt_bin"])["ap"].agg(["mean", "std"]).round(4)
    _json(OUT / "protected" / "long_gap_ap.json", {f"{m}|{b}": v for (m, b), v in out.to_dict(orient="index").items()})
    print(out.to_string())


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="labyrinth.phase3")
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build-data"); b.add_argument("--config", default="configs/dataset_v3.yaml"); b.set_defaults(fn=cmd_build_data)
    r = sub.add_parser("prep"); r.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS)); r.set_defaults(fn=cmd_prep)
    t = sub.add_parser("train"); t.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    t.add_argument("--variants", nargs="+", default=list(VARIANTS)); t.add_argument("--max-queries", type=int, default=4000)
    t.add_argument("--short", action="store_true", help="also train short-only versions (H2 ablation)")
    t.add_argument("--resume", action="store_true"); t.set_defaults(fn=cmd_train)
    d = sub.add_parser("dev"); d.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    d.add_argument("--methods", nargs="+", default=["B5", "B6", "A1", "A2", "A3", "A4"])
    d.add_argument("--splits", nargs="+", default=DEV); d.add_argument("--confirm", nargs="*", default=[])
    d.add_argument("--tag", default="", help="suffix for output CSVs (stage 1 = selection, '' )")
    d.set_defaults(fn=cmd_dev)
    sub.add_parser("select").set_defaults(fn=cmd_select)
    sub.add_parser("freeze").set_defaults(fn=cmd_freeze)
    dh = sub.add_parser("dev-h5"); dh.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS)); dh.set_defaults(fn=cmd_dev_h5)
    h = sub.add_parser("train-h5"); h.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    h.add_argument("--max-queries", type=int, default=4000); h.set_defaults(fn=cmd_train_h5)
    q = sub.add_parser("protected"); q.add_argument("--splits", nargs="*", default=None)
    q.add_argument("--resume", action="store_true"); q.set_defaults(fn=cmd_protected)
    sub.add_parser("protected-gap").set_defaults(fn=cmd_protected_gap)
    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
