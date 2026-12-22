"""Phase III Stage 3: why does the Phase II NSFN fail on long trajectories?

Uses only SPENT (Phase II test_long_p05, test_id_p05) and training data. Writes
experiments/phase3/diagnosis/*.json|csv and artifacts/phase3_diagnosis.png.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from labyrinth.evaluation import calibration as cal  # noqa: E402
from labyrinth.evaluation.fusion_benchmark import bench_pairs, get_fd, matrices  # noqa: E402
from labyrinth.evaluation.metrics import binary_metrics  # noqa: E402
from labyrinth.models.neural_fusion import visual_pair_features  # noqa: E402
from labyrinth.phase2 import ROOT, build_baselines, load_nsfn_scorer  # noqa: E402

OUT = Path("experiments/phase3/diagnosis")
OUT.mkdir(parents=True, exist_ok=True)
DT_BINS = [20, 60, 150, 400, 10**6]
_T0 = __import__("time").time()


def log(msg: str) -> None:
    print(f"[{__import__('time').time() - _T0:7.1f}s] {msg}", flush=True)


def finite(x):
    return np.where(np.isfinite(x), x, np.where(x > 0, 50.0, -50.0))


def main() -> None:
    res: dict = {}
    nsfn = load_nsfn_scorer("NSFN", 0)
    log('loaded NSFN')
    base = build_baselines(0, log=False)
    prob, vis = base["Prob-gru"], base["V-gru"]
    log('built baselines')
    # ---------------- 1. feature ranges: train vs long
    tr = get_fd(ROOT, "train_p05")
    tp = tr.sample_pairs(np.random.default_rng(0), "mixed")
    ranges = {}
    for name, fd, p in (("train_p05", tr, tp), ("test_id_p05", get_fd(ROOT, "test_id_p05"), None),
                        ("test_long_p05", get_fd(ROOT, "test_long_p05"), None)):
        p = p if p is not None else bench_pairs(fd)
        f = fd.motion_features(p.c, p.q)
        dt, nt = p.q - p.c, fd.turns_cum[p.q] - fd.turns_cum[p.c]
        l1, _ = fd.odometry_terms(p.c, p.q)
        ranges[name] = {k: np.percentile(v, [50, 90, 99]).round(1).tolist() for k, v in
                        (("dt", dt), ("turns", nt), ("disp_l1", l1), ("log1p_dt", f[:, 10]), ("log1p_turns", f[:, 8]))}
        ranges[name]["frac_zero_disp_pos"] = float(f[p.label == 1, 3].mean())
    res["feature_ranges"] = ranges
    log('feature ranges done')
    # ---------------- 2. per-dt diagnostics on the long split
    fd = get_fd(ROOT, "test_long_p05")
    p = bench_pairs(fd)
    dt = p.q - p.c
    nt = fd.turns_cum[p.q] - fd.turns_cum[p.c]
    s = {"NSFN": nsfn.pair_scores(fd, p.c, p.q), "Prob-gru": prob.pair_scores(fd, p.c, p.q),
         "V-gru (vision only)": vis.pair_scores(fd, p.c, p.q)}
    rows = []
    for lo, hi in zip(DT_BINS[:-1], DT_BINS[1:]):
        m = (dt >= lo) & (dt < hi)
        r = {"dt_bin": f"[{lo},{hi})", "n": int(m.sum()), "pos_frac": float(p.label[m].mean()),
             "median_turns": float(np.median(nt[m])), "frac_pos_zero_disp": float(
                 (fd.odometry_terms(p.c[m & (p.label == 1)], p.q[m & (p.label == 1)])[0] == 0).mean())}
        for k, v in s.items():
            r[f"AP {k}"] = binary_metrics(finite(v[m]), p.label[m])["ap"]
        for k in ("NSFN", "Prob-gru"):
            pr = cal.sigmoid(finite(s[k][m]))
            r[f"ECE {k}"] = cal.ece(pr, p.label[m])
            r[f"mean P(pos) {k}"] = float(pr[p.label[m] == 1].mean())
            r[f"mean P(neg) {k}"] = float(pr[p.label[m] == 0].mean())
        rows.append(r)
    bins_df = pd.DataFrame(rows)
    bins_df.to_csv(OUT / "long_by_dt.csv", index=False)
    log('dt bins done')
    # ---------------- 3. motion-branch extrapolation: NSFN logit vs log dt with visual input held fixed
    E = nsfn.emb.get(fd)
    pos = np.flatnonzero(p.label == 1)[:400]
    vf = torch.from_numpy(visual_pair_features(E[p.c[pos]], E[p.q[pos]]))
    mot = fd.motion_features(p.c[pos], p.q[pos])
    sweep = []
    model = nsfn.model
    for scale in (0.25, 0.5, 1, 2, 4, 8):
        m2 = mot.copy()
        m2[:, 10] = np.log1p(np.expm1(mot[:, 10]) * scale)  # dt
        m2[:, 8] = np.log1p(np.expm1(mot[:, 8]) * scale)    # turns
        m2[:, 9] = np.log1p(np.expm1(mot[:, 9]) * scale)    # moves
        with torch.no_grad():
            h = model.mot(torch.from_numpy(m2.astype(np.float32)))
            lg = model(vf, torch.from_numpy(m2.astype(np.float32))).numpy()
        sweep.append({"horizon_scale": scale, "mean_logit_pos": float(lg.mean()),
                      "frac_motion_units_dead": float((h == 0).float().mean()),
                      "mean_motion_activation": float(h.mean())})
    res["motion_extrapolation"] = sweep
    log('extrapolation sweep done')
    # ---------------- 4. retrieval vs thresholding vs merge errors (map level, NSFN, long split)
    calib = json.loads(Path("experiments/phase2/calibration/NSFN_s0.json").read_text())
    mats = matrices(nsfn, fd)
    d = fd.d
    stats = {"gt_revisit_events": 0, "true_place_top1": 0, "top1_above_tau": 0, "wrong_top1_above_tau": 0}
    by_dt_wrong = []
    for tr_i, M in enumerate(mats):
        s0, e0 = int(d.traj_start[tr_i]), int(d.traj_end[tr_i])
        for r in np.flatnonzero(fd.arrival[s0:e0]):
            q = s0 + r
            prev = np.flatnonzero(d.place[s0:q] == d.place[q])
            if len(prev) == 0 or r < 2:
                continue
            row = M[r, :r]
            c_best = int(np.argmax(row))
            stats["gt_revisit_events"] += 1
            ok = d.place[s0 + c_best] == d.place[q]
            stats["true_place_top1"] += int(ok)
            if row[c_best] >= calib["tau"]:
                stats["top1_above_tau"] += 1
                if not ok:
                    stats["wrong_top1_above_tau"] += 1
                    by_dt_wrong.append(r - c_best)
    stats["wrong_accepted_dt_median"] = float(np.median(by_dt_wrong)) if by_dt_wrong else None
    res["retrieval_vs_threshold_long"] = stats
    log('retrieval analysis done')
    # ---------------- 5. aliasing in the observation model (labels)
    al = {}
    for name in ("test_id_p05", "test_long_p05"):
        df = pd.read_csv(Path(ROOT) / name / "trajectories.csv")
        al[name] = float(df.aliased_cell_frac.mean())
    res["aliased_cell_frac"] = al
    (OUT / "diagnosis.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=1))
    print(bins_df.round(3).to_string(index=False))
    # ---------------- figure
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    x = np.arange(len(bins_df))
    for k, c in (("AP NSFN", "#d62728"), ("AP Prob-gru", "#1f77b4"), ("AP V-gru (vision only)", "#7f7f7f")):
        ax[0].plot(x, bins_df[k], "o-", color=c, label=k[3:])
    ax[0].set_xticks(x, bins_df.dt_bin, fontsize=8)
    ax[0].set_title("test_long: pair AP by revisit gap (steps)", fontsize=10)
    ax[0].legend(fontsize=8)
    ax[1].plot(x, bins_df["mean P(neg) NSFN"], "o-", color="#d62728", label="NSFN, negatives")
    ax[1].plot(x, bins_df["mean P(neg) Prob-gru"], "o-", color="#1f77b4", label="Prob-gru, negatives")
    ax[1].plot(x, bins_df["mean P(pos) NSFN"], "s--", color="#d62728", label="NSFN, positives")
    ax[1].plot(x, bins_df["mean P(pos) Prob-gru"], "s--", color="#1f77b4", label="Prob-gru, positives")
    ax[1].set_xticks(x, bins_df.dt_bin, fontsize=8)
    ax[1].set_title("mean predicted P(same) by gap", fontsize=10)
    ax[1].legend(fontsize=7)
    sw = pd.DataFrame(sweep)
    ax[2].plot(sw.horizon_scale, sw.mean_logit_pos, "o-", color="#d62728", label="mean NSFN logit (positives)")
    ax2 = ax[2].twinx()
    ax2.plot(sw.horizon_scale, sw.frac_motion_units_dead, "s--", color="#555", label="dead motion units")
    ax[2].set_xscale("log", base=2)
    ax[2].set_xlabel("horizon scale applied to dt/turns/moves (same visual input)")
    ax[2].set_title("NSFN motion-branch extrapolation", fontsize=10)
    ax[2].legend(fontsize=7, loc="upper right")
    ax2.legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig("artifacts/phase3_diagnosis.png", dpi=130)


if __name__ == "__main__":
    main()
