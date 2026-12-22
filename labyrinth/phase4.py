"""Phase IV orchestration: navigation in unseen labyrinths (protocol: docs/PHASE_IV_PROTOCOL.md).

    python -m labyrinth.phase4 manifest      # maze sets; test sets are frozen and hashed
    python -m labyrinth.phase4 mapping       # mapping-utility study on val (Gate A)
    python -m labyrinth.phase4 baselines     # handcrafted policies (train: tune, val: select) + budget
    python -m labyrinth.phase4 train --tags nse nse_im nse_m30 nse_m0 nse_nostart   # BC + DAgger
    python -m labyrinth.phase4 freeze
    LABYRINTH_NAV_TEST=1 python -m labyrinth.phase4 test [--resume]
    python -m labyrinth.phase4 report        # pre-registered decision rules on the frozen test results
    python -m labyrinth.phase4 replay --policy nse --set val --index 3
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from labyrinth.environments.generator import generate_maze
from labyrinth.navigation.agent import NavAgent
from labyrinth.navigation.env import NavEnv
from labyrinth.navigation.explore import DepthFirst, Nearest, Policy, RandomFrontier, Utility

OUT = Path("experiments/phase4")
MANIFEST = Path("docs/phase4_nav_manifest.json")
CONFIG = Path("configs/phase4_navigation.yaml")
FIG = Path("artifacts/phase4_test.png")
CFG = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
BUDGET = float(CFG["environment"]["budget_factor"])   # rollouts run to 8 actions per free cell
BETAS = tuple(CFG["environment"]["betas"])            # tighter normalized budgets are read off afterwards
SLIP = float(CFG["environment"]["primary_slip"])
SETS = CFG["sets"]
TRAIN = CFG["training"]


def _json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))


# ----------------------------------------------------------------------------- maze sets
def cmd_manifest(a) -> None:
    from labyrinth.datasets.generate import maze_hash

    seen: dict[str, str] = {}
    for csv in Path("data").glob("labyrinth_v*/**/trajectories.csv"):
        for h in pd.read_csv(csv, usecols=["maze_hash"])["maze_hash"]:
            seen.setdefault(h, str(csv.parent.name))
    n_prior = len(seen)
    man: dict[str, Any] = {"n_prior_mazes_deduplicated_against": n_prior,
                           "config_sha256": hashlib.sha256(CONFIG.read_bytes()).hexdigest(), "sets": {}}
    for name, spec in SETS.items():
        rng = np.random.default_rng([spec["offset"], 4242])
        rows = []
        for i in range(spec["n"]):
            gen = spec["gens"][i % len(spec["gens"])]
            size = spec["sizes"][(i // len(spec["gens"])) % len(spec["sizes"])]
            dens = float(rng.choice([0.0, 0.05, 0.15]))
            theme = int(rng.integers(4))
            for attempt in range(100):
                seed = spec["offset"] * 10_000_000 + i * 100 + attempt
                h = maze_hash(generate_maze(size, gen, seed, landmark_density=dens).grid)
                if h not in seen:
                    break
            seen[h] = name
            rows.append({"index": i, "generator": gen, "size": size, "seed": seed, "landmark_density": dens,
                         "theme": theme, "env_seed": 1000 * spec["offset"] + i, "maze_hash": h})
        man["sets"][name] = {"test": bool(spec.get("test")), "mazes": rows}
        print(f"[manifest] {name}: {len(rows)} mazes", flush=True)
    _json(MANIFEST, man)
    print("manifest sha256:", hashlib.sha256(MANIFEST.read_bytes()).hexdigest())


_MAN: dict | None = None


def maze_set(name: str) -> list[dict]:
    global _MAN
    if _MAN is None:
        _MAN = json.loads(MANIFEST.read_text())
    s = _MAN["sets"][name]
    if s["test"] and os.environ.get("LABYRINTH_NAV_TEST") != "1":
        raise PermissionError(f"{name} is a frozen Phase IV test set; set LABYRINTH_NAV_TEST=1 only for the final evaluation")
    return s["mazes"]


def make_env(spec: dict, slip: float = SLIP, images: bool = False) -> NavEnv:
    maze = generate_maze(spec["size"], spec["generator"], spec["seed"], landmark_density=spec["landmark_density"])
    return NavEnv(maze, turn_slip=slip, budget_factor=BUDGET, seed=spec["env_seed"], theme=spec["theme"],
                  dropout=float(CFG["environment"]["dropout"]), render_images=images)


# ----------------------------------------------------------------------------- rollouts
def rollout(set_name: str, method: str, agent: NavAgent, slip: float = SLIP, env_ref: list | None = None,
            images: bool = False, limit: int | None = None, extra: dict | None = None) -> list[dict]:
    rows = []
    for spec in maze_set(set_name)[:limit]:
        env = make_env(spec, slip, images)
        if env_ref is not None:
            env_ref[0] = env
        r = agent.run(env)
        if agent.relocalizer is not None:
            rl = agent.relocalizer
            r.update({"closures": rl.closures, "closures_rejected": rl.rejected, "pose_corrections": rl.pose_changes})
        rows.append({"set": set_name, "index": spec["index"], "size": spec["size"], "generator": spec["generator"],
                     "method": method, "slip": slip, **(extra or {}), **r})
    return rows


def summarize(df: pd.DataFrame, by=("set", "slip", "method")) -> pd.DataFrame:
    d = df.copy()
    for b in BETAS:
        d[f"succ@{b:g}"] = d.success & (d.steps_norm <= b)
    cols = {"n": ("success", "size"), "steps_norm": ("steps_norm", "mean"), "path_eff": ("path_eff", "mean"),
            "coverage": ("coverage", "mean"), "revisit": ("revisit_rate", "mean"), "loc_fail": ("loc_fail", "mean"),
            "map_acc": ("map_acc", "mean"), **{f"succ@{b:g}": (f"succ@{b:g}", "mean") for b in BETAS}}
    return d.groupby(list(by)).agg(**cols)


def paired(df: pd.DataFrame, a: str, b: str, metric: str = "steps_norm", n_boot: int = 2000, seed: int = 0) -> dict:
    """Paired maze bootstrap of mean(metric_a - metric_b); methods averaged over model seeds per maze."""
    A = df[df.method == a].groupby("index")[metric].mean()
    B = df[df.method == b].groupby("index")[metric].mean()
    idx = A.index.intersection(B.index)
    d = (A.loc[idx] - B.loc[idx]).to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    boots = np.array([d[rng.integers(len(d), size=len(d))].mean() for _ in range(n_boot)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"a": a, "b": b, "metric": metric, "a_mean": float(A.loc[idx].mean()), "b_mean": float(B.loc[idx].mean()),
            "diff": float(d.mean()), "ci_lo": float(lo), "ci_hi": float(hi), "n_mazes": int(len(d)),
            "a_better_frac": float((d < 0).mean()) if metric == "steps_norm" else float((d > 0).mean())}


def save(rows: list[dict], path: Path) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


# ----------------------------------------------------------------------------- stage: handcrafted baselines
_UG = CFG["baselines"]["utility_grid"]
UTILITY_GRID = [(g, f, t) for g in _UG["w_gain"] for f in _UG["w_far"] for t in _UG["w_turn"]]


def cmd_baselines(a) -> None:
    """Tune the utility rule on TRAIN, select the strongest handcrafted policy on VAL, fix the budget.

    Every policy runs on the mapping variant selected at Gate A (same as the neural policies later)."""
    t0 = time.time()
    pose, env_ref = policy_pose(), [None]

    def agent_for(pol):
        return build_agent(pol, pose, 0, env_ref=env_ref) if pol is not None else (NavAgent(None), False)

    rows = []
    for g, f, t in UTILITY_GRID:
        pol = Utility(g, f, t)
        ag, img = agent_for(pol)
        rows += rollout("train", pol.name, ag, env_ref=env_ref, images=img, limit=int(CFG["baselines"]["utility_tuning_mazes"]))
    tr = save(rows, OUT / "baselines" / "utility_grid_train.csv")
    grid = tr.groupby("method")["steps_norm"].mean().sort_values()
    best_name = grid.index[0]
    g, f, t = next(w for w in UTILITY_GRID if Utility(*w).name == best_name)
    print(grid.head(6).round(4).to_string(), flush=True)
    rows = []
    cands: dict[str, Policy | None] = {"nearest": Nearest(), "dfs": DepthFirst(), "utility_tuned": Utility(g, f, t),
                                       "random_frontier": RandomFrontier(), "random_walk": None}
    for name, pol in cands.items():
        ag, img = agent_for(pol)
        rows += rollout("val", name, ag, env_ref=env_ref, images=img)
    val = save(rows, OUT / "baselines" / "val.csv")
    s = summarize(val)
    print(s.round(3).to_string(), flush=True)
    order = val[val.method.isin(["nearest", "dfs", "utility_tuned"])].groupby("method")["steps_norm"].mean().sort_values()
    strongest = order.index[0]
    sv = val[val.method == strongest]
    rates = {b: float((sv.success & (sv.steps_norm <= b)).mean()) for b in BETAS[:6]}
    target = float(CFG["baselines"]["budget_target_success"])
    beta = min(rates, key=lambda b: abs(rates[b] - target))
    sel = {"pose": pose, "utility_weights": {"w_gain": g, "w_far": f, "w_turn": t}, "strongest_handcrafted": strongest,
           "val_steps_norm": order.round(4).to_dict(), "val_success_by_budget": rates, "primary_budget": beta,
           "budget_rule": f"beta in {{0.5..2.0}} whose val success rate for the strongest handcrafted policy is closest to {target}",
           "seconds": round(time.time() - t0, 1)}
    _json(OUT / "baselines" / "selection.json", sel)
    print(json.dumps(sel, indent=1))


def handcrafted(name: str) -> Policy | None:
    fixed = {"nearest": Nearest, "dfs": DepthFirst, "random_frontier": RandomFrontier}
    if name in fixed:
        return fixed[name]()
    if name == "random_walk":
        return None
    sel = json.loads((OUT / "baselines" / "selection.json").read_text())   # choices made on train/val
    if name == "strongest":
        return handcrafted(sel["strongest_handcrafted"])
    if name == "utility_tuned":
        w = sel["utility_weights"]
        return Utility(w["w_gain"], w["w_far"], w["w_turn"])
    raise KeyError(name)


# ----------------------------------------------------------------------------- stage: mapping-utility study
VERIFY = float(CFG["mapping"]["verify_agreement"])   # fixed a priori: aligned views must agree on >= 90% of known cells


def reloc(kind: str, seed: int = 0, verify: float | None = None, env_ref: list | None = None):
    """Loop-closure relocalizer from a Phase III mapper: kind in {'B6', 'A4', 'oracle_place'}."""
    from labyrinth.navigation.online_mapping import FusionScorer, LoopClosureRelocalizer, OraclePlaceScorer

    if kind == "oracle_place":
        return LoopClosureRelocalizer(OraclePlaceScorer(env_ref), threshold=0.0, verify=verify)
    from labyrinth import phase3

    fr = json.loads((phase3.OUT / "frozen.json").read_text())
    ctx = phase3.Ctx(seed)
    cal = fr["calibration"][f"{kind}|{ctx.tag}"]
    model = None if kind == "B6" else phase3.load_variant(kind, ctx).model
    return LoopClosureRelocalizer(FusionScorer(kind, ctx, model), threshold=cal["tau"], margin=cal["margin"], verify=verify)


MAPPINGS = ("dr", "vo", "dr+B6", "dr+B6+verify", "dr+A4", "dr+A4+verify", "true_pose(priv)", "dr+oracle_closure(priv)")


def build_agent(policy: Policy | None, mapping: str, enc_seed: int = 0, memory: int | None = None,
                env_ref: list | None = None) -> tuple[NavAgent, bool]:
    """(agent, needs_images) for a mapping variant. '(priv)' variants use privileged state."""
    if mapping in ("dr", "vo"):
        return NavAgent(policy, pose=mapping, memory=memory), False
    if mapping == "true_pose(priv)":
        return NavAgent(policy, pose="oracle", memory=memory), False
    if mapping == "dr+oracle_closure(priv)":
        return NavAgent(policy, pose="dr", memory=memory, relocalizer=reloc("oracle_place", env_ref=env_ref)), False
    kind = "B6" if "B6" in mapping else "A4"
    verify = VERIFY if mapping.endswith("+verify") else None
    return NavAgent(policy, pose="dr", memory=memory, relocalizer=reloc(kind, enc_seed, verify)), True


def cmd_mapping(a) -> None:
    rows, env_ref = [], [None]
    out = OUT / "mapping" / f"{a.set}.csv"
    for seed in a.seeds:
        for name in MAPPINGS:
            agent, images = build_agent(Nearest(), name, seed, env_ref=env_ref)
            if seed > a.seeds[0] and not images:
                continue  # variants without a learned encoder do not depend on the encoder seed
            for slip in a.slips:
                t0 = time.time()
                rows += rollout(a.set, name, agent, slip, env_ref, images, extra={"enc_seed": seed})
                d = pd.DataFrame(rows[-len(maze_set(a.set)):])
                print(f"[mapping] s{seed} p={slip} {name}: steps/n={d.steps_norm.mean():.3f} succ={d.success.mean():.2f} "
                      f"loc_fail={d.loc_fail.mean():.2f} map_acc={d.map_acc.mean():.3f} ({time.time() - t0:.0f}s)", flush=True)
                save(rows, out)
    df = save(rows, out)
    print(summarize(df).round(3).to_string())
    if a.set == "val":   # Gate A (validation only, primary noise level, non-privileged variants)
        fair = df[(df.slip == SLIP) & ~df.method.str.contains("priv")]
        order = fair.groupby("method")["steps_norm"].mean().sort_values()
        best = order.index[0]
        vs_best = {m: paired(fair, m, best) for m in order.index if m != best}
        # simplest variant whose paired difference to the best has a CI that includes 0 (MAPPINGS is in simplicity order)
        selected = next(m for m in MAPPINGS if m in order.index and (m == best or vs_best[m]["ci_lo"] <= 0))
        learned = [m for m in ("dr+A4", "dr+A4+verify") if m in order.index]
        learned_vs = {f"{l} vs {m}": paired(fair, l, m) for l in learned for m in ("dr", "vo", "dr+B6", "dr+B6+verify")
                      if m in order.index}
        gate = {"val_steps_norm": order.round(4).to_dict(), "best": best, "selected_pose": selected,
                "rule": "simplest non-privileged mapping variant whose validation steps/n at 5% slips is not significantly "
                        "worse than the best variant (paired maze bootstrap, 95% CI)",
                "vs_best": vs_best, "learned_mapping_vs": learned_vs}
        _json(OUT / "mapping" / "gate_a.json", gate)
        print(json.dumps(gate, indent=1))


# ----------------------------------------------------------------------------- stage: imitation learning
def collect(set_name: str, driver: Policy, env_ref: list, memory: int | None, limit: int | None = None,
            expert: Policy | None = None) -> tuple[list[dict], list[dict]]:
    """Roll out ``driver`` and label every decision it faces. Returns (decision records, episode rows).

    The rollout uses the true pose (training-time privilege) so that labels refer to an exact map.
    ``expert=None``: soft target from the PRIVILEGED exit-aware cost (teacher 'privileged').
    ``expert=<policy>``: one-hot of the choice that information-matched policy makes in the same
    decision state (teacher 'matched'); no privileged quantity enters the label.
    """
    from labyrinth.navigation.ranker import soft_target, teacher_costs

    recs: list[dict] = []
    rows = []
    temperature = float(TRAIN["target_temperature"])

    def on_decision(rec: dict, env: NavEnv) -> None:
        if expert is None:
            costs = teacher_costs(rec["cells"], env)
            rec["target"] = soft_target(costs, temperature)
            rec["teacher"] = int(np.argmin(costs))
        else:
            rec["target"] = np.eye(len(rec["cells"]), dtype=np.float32)[rec["label"]]
            rec["teacher"] = rec["label"]

    for spec in maze_set(set_name)[:limit]:
        env = make_env(spec)
        env_ref[0] = env
        n0 = len(recs)
        r = NavAgent(driver, pose="oracle", memory=memory, recorder=recs, label_policy=expert).run(env, on_decision=on_decision)
        for rec in recs[n0:]:
            rec["maze"] = spec["index"]
        rows.append({"index": spec["index"], **r})
    return recs, rows


def pack(recs: list[dict]):
    """Decision records -> flat arrays plus an index matrix, so a padded batch is one gather.

    Returns (feats (C+1, F), targets (C+1,), idx (N, K), mask (N, K), teacher (N,)); the last flat row is zero
    padding. Equivalent to ``ranker.pad_batch`` (tested) without a Python loop per batch.
    """
    from labyrinth.navigation.explore import MAX_CANDIDATES, N_FEATS

    n = np.array([len(r["cells"]) for r in recs])
    flat = np.concatenate([r["feats"] for r in recs] + [np.zeros((1, N_FEATS), np.float32)]).astype(np.float32, copy=False)
    tflat = np.concatenate([r["target"] for r in recs] + [np.zeros(1, np.float32)]).astype(np.float32, copy=False)
    mask = np.arange(MAX_CANDIDATES)[None, :] < n[:, None]
    idx = np.full((len(recs), MAX_CANDIDATES), len(flat) - 1, dtype=np.int64)
    idx[mask] = np.arange(int(n.sum()))          # row-major order == concatenation order
    return flat, tflat, idx, mask, np.array([r["teacher"] for r in recs], dtype=np.int64)


def fit_ranker(train: list[dict], val: list[dict], seed: int, feature_mask: list[int] | None = None,
               epochs: int | None = None, patience: int | None = None, lr: float | None = None, batch: int | None = None):
    """Listwise training on decisions with >= 2 candidates; model selection on validation loss."""
    epochs, patience = epochs or int(TRAIN["epochs"]), patience or int(TRAIN["patience"])
    lr, batch = lr or float(TRAIN["lr"]), batch or int(TRAIN["batch"])
    import torch

    from labyrinth.navigation.ranker import FrontierRanker, ranking_loss

    tr = [r for r in train if len(r["cells"]) > 1]
    va = [r for r in val if len(r["cells"]) > 1]
    torch.set_num_threads(2)   # tiny model: more threads are slower on this 4-core machine (measured)
    torch.manual_seed(seed)
    model = FrontierRanker(hidden=int(TRAIN["hidden"]), feature_mask=feature_mask)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=float(TRAIN["weight_decay"]))
    P, Pv = pack(tr), pack(va)

    def batch_of(packed, rows):
        flat, tflat, idx, mask, _ = packed
        i = idx[rows]
        return torch.from_numpy(flat[i]), torch.from_numpy(tflat[i]), torch.from_numpy(mask[rows])

    def evaluate(packed):
        n, loss, hits = len(packed[2]), 0.0, 0.0
        with torch.no_grad():
            for b in range(0, n, 2048):
                rows = np.arange(b, min(b + 2048, n))
                x, y, m = batch_of(packed, rows)
                sc = model(x, m)
                loss += ranking_loss(sc, y, m).item() * len(rows)
                hits += (sc.argmax(1) == torch.from_numpy(packed[4][rows])).float().sum().item()
        return loss / n, hits / n

    rng = np.random.default_rng([seed, 5])
    best, best_state, bad, hist = np.inf, None, 0, []
    for ep in range(epochs):
        model.train()
        perm = rng.permutation(len(tr))
        losses = []
        for b in range(0, len(tr), batch):
            x, y, m = batch_of(P, np.sort(perm[b:b + batch]))
            loss = ranking_loss(model(x, m), y, m)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        model.eval()
        vloss, agree = evaluate(Pv)
        hist.append({"epoch": ep, "train_loss": float(np.mean(losses)), "val_loss": vloss, "val_top1": agree})
        if vloss < best - 1e-4:
            best, bad = vloss, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    _, agree = evaluate(Pv)
    nearest_agree = float(np.mean([r["teacher"] == 0 for r in va]))
    return model, {"val_loss": best, "val_top1": agree, "val_top1_of_nearest": nearest_agree, "epochs": len(hist),
                   "n_train_decisions": len(tr), "n_val_decisions": len(va), "history": hist}


def save_ranker(model, path: Path, meta: dict) -> None:
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": model.state_dict(), "config": model.config(), "meta": meta}, path)


def load_ranker(path: Path | str):
    import torch

    from labyrinth.navigation.ranker import FrontierRanker

    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = FrontierRanker(**ck["config"])
    m.load_state_dict(ck["state"])
    return m.eval(), ck["meta"]


TAGS: dict[str, dict] = CFG["models"]   # tag -> {teacher, memory, feature_mask, rounds}


def policy_pose() -> str:
    """Mapping variant used for every policy in the policy study: the Gate A selection."""
    g = OUT / "mapping" / "gate_a.json"
    if not g.exists():
        raise SystemExit("run `python -m labyrinth.phase4 mapping` first: Gate A fixes the mapping variant")
    return json.loads(g.read_text())["selected_pose"]


def cmd_train(a) -> None:
    """Behaviour cloning on expert-driven states (round 0), then DAgger rounds on student-driven states.

    teacher 'privileged': exit-aware cost labels. teacher 'matched': the strongest handcrafted policy's
    choice in the same decision state. The student never receives a privileged input in either case.
    """
    from labyrinth.navigation.ranker import ExitAwareTeacher, NeuralPolicy

    env_ref = [None]
    man_sha = hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
    pose = policy_pose()
    log_rows = []
    for tag in a.tags:
        spec = TAGS[tag]
        memory, fmask = spec["memory"], spec["feature_mask"]
        rounds = a.rounds if a.rounds is not None else int(spec["rounds"])
        matched = spec["teacher"] == "matched"
        expert = handcrafted("strongest") if matched else None
        for seed in a.seeds:
            t0 = time.time()
            run = OUT / "runs" / f"{tag}_s{seed}"
            first_driver = expert if matched else ExitAwareTeacher(env_ref)
            D, _ = collect("train", first_driver, env_ref, memory, a.limit, expert)
            V, _ = collect("val", first_driver, env_ref, memory, None, expert)
            n_labels = len(D)
            for rnd in range(rounds + 1):
                model, m = fit_ranker(D, V, seed, fmask)
                pol = NeuralPolicy(model, f"{tag}_r{rnd}")
                agent, images = build_agent(pol, pose, seed, memory, env_ref)
                ev = pd.DataFrame(rollout("val", pol.name, agent, env_ref=env_ref, images=images))
                rec = {"tag": tag, "seed": seed, "round": rnd, "teacher": spec["teacher"], "pose": pose, "n_labels": n_labels,
                       "val_top1": m["val_top1"], "val_top1_of_nearest": m["val_top1_of_nearest"], "val_loss": m["val_loss"],
                       "epochs": m["epochs"], "val_steps_norm": float(ev.steps_norm.mean()),
                       "val_success": float(ev.success.mean()), "elapsed_s": round(time.time() - t0, 1)}
                log_rows.append(rec)
                save_ranker(model, run / f"round{rnd}.pt", {**rec, "memory": memory, "feature_mask": fmask,
                                                             "manifest_sha256": man_sha, "history": m["history"]})
                print(f"[train] {tag}_s{seed} round {rnd}: labels={n_labels} val_top1={m['val_top1']:.3f} "
                      f"(nearest would get {m['val_top1_of_nearest']:.3f}) closed-loop val steps/n={rec['val_steps_norm']:.3f} "
                      f"succ={rec['val_success']:.2f} t={rec['elapsed_s']}s", flush=True)
                if rnd < rounds:  # DAgger: the student drives, the teacher labels the states it reaches
                    Dn, _ = collect("train", pol, env_ref, memory, a.limit, expert)
                    Vn, _ = collect("val", pol, env_ref, memory, None, expert)
                    D += Dn
                    V += Vn
                    n_labels = len(D)
            pd.DataFrame(log_rows).to_csv(OUT / "runs" / f"train_log_{'_'.join(a.tags)}.csv", index=False)


# ----------------------------------------------------------------------------- freeze + frozen test
def train_log() -> pd.DataFrame:
    return pd.concat([pd.read_csv(f) for f in sorted((OUT / "runs").glob("train_log_*.csv"))], ignore_index=True)


def best_round(tag: str, seed: int) -> int:
    """Round with the lowest closed-loop validation steps/n; DAgger models choose among rounds >= 1."""
    log = train_log()
    d = log[(log.tag == tag) & (log.seed == seed)]
    d = d[d["round"] >= min(1, int(d["round"].max()))]
    return int(d.sort_values(["val_steps_norm", "round"]).iloc[0]["round"])


def cmd_freeze(a) -> None:
    sel = json.loads((OUT / "baselines" / "selection.json").read_text())
    gate = json.loads((OUT / "mapping" / "gate_a.json").read_text())
    seeds = [int(x) for x in TRAIN["seeds"]]
    log = train_log()
    # A (model, seed) run enters the training log only after its last registered round, so the log lists
    # exactly the complete runs. Runs cut off by the compute limit are recorded, never evaluated.
    have = set(zip(log.tag, log.seed.astype(int)))
    rounds = {tag: {str(s): best_round(tag, s) for s in seeds if (tag, s) in have} for tag in TAGS}
    missing = [f"{tag}_s{s}" for tag in TAGS for s in seeds if (tag, s) not in have]
    if any(m.rsplit("_s", 1)[0] in ("nse", "nse_im") for m in missing):
        raise SystemExit(f"primary models incomplete: {missing}")
    val_score = {tag: float(np.mean([log[(log.tag == tag) & (log.seed == s) & (log["round"] == rounds[tag][str(s)])]
                                     ["val_steps_norm"].iloc[0] for s in seeds])) for tag in ("nse", "nse_im")}
    fr = {"strongest_handcrafted": sel["strongest_handcrafted"], "utility_weights": sel["utility_weights"],
          "primary_budget": sel["primary_budget"], "pose_for_policy_study": gate["selected_pose"],
          "nse": rounds, "runs_not_completed_within_compute_limit": missing,
          "final_nse": min(val_score, key=val_score.get), "final_nse_val_steps_norm": val_score,
          "final_rule": "of nse (privileged teacher, DAgger) and nse_im (matched expert): lowest seed-mean validation steps/n",
          "config_sha256": hashlib.sha256(CONFIG.read_bytes()).hexdigest(),
          "manifest_sha256": hashlib.sha256(MANIFEST.read_bytes()).hexdigest(), "verify": VERIFY,
          "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    _json(OUT / "frozen.json", fr)
    print(json.dumps(fr, indent=1))


def nse_policy(tag: str, seed: int, rnd: int | None = None):
    from labyrinth.navigation.ranker import NeuralPolicy

    if rnd is None:
        rnd = json.loads((OUT / "frozen.json").read_text())["nse"][tag][str(seed)]
    model, _ = load_ranker(OUT / "runs" / f"{tag}_s{seed}" / f"round{rnd}.pt")
    return NeuralPolicy(model, tag)


TEST_SETS = ("test_id", "test_struct", "test_large", "test_xl")
TEST_SLIPS = (0.0, SLIP, 0.10)
FULL_SYSTEM_MAPPINGS = ("dr+A4", "dr+A4+verify")


class _Sink:
    """Result file of one test stage. A (set, slip, method, seed) group is written only when complete,
    so an interrupted evaluation can resume without repeating or half-counting anything."""

    def __init__(self, path: Path, resume: bool, env_ref: list):
        self.path, self.env_ref = path, env_ref
        self.rows = pd.read_csv(path).to_dict("records") if (resume and path.exists()) else []
        self.done = {(r["set"], round(float(r["slip"]), 4), r["method"], int(r["seed"])) for r in self.rows}

    def run(self, set_name: str, method: str, make_agent, slip: float = SLIP, seed: int = -1) -> None:
        key = (set_name, round(float(slip), 4), method, int(seed))
        if key in self.done:
            print(f"[test] {key} already complete - kept", flush=True)
            return
        t0 = time.time()
        agent, images = make_agent()
        r = rollout(set_name, method, agent, slip, self.env_ref, images, extra={"seed": seed})
        d = pd.DataFrame(r)
        print(f"[test] {set_name} p={slip} {method} seed={seed}: steps/n={d.steps_norm.mean():.3f} "
              f"succ={d.success.mean():.2f} ({time.time() - t0:.0f}s)", flush=True)
        self.rows += r
        self.done.add(key)
        save(self.rows, self.path)


def cmd_test(a) -> None:
    """Single frozen evaluation on the Phase IV test sets (``--resume`` continues an interrupted run)."""
    from labyrinth.navigation.ranker import ExitAwareTeacher

    if os.environ.get("LABYRINTH_NAV_TEST") != "1":
        raise SystemExit("set LABYRINTH_NAV_TEST=1 for the frozen test evaluation")
    fr = json.loads((OUT / "frozen.json").read_text())
    if hashlib.sha256(MANIFEST.read_bytes()).hexdigest() != fr["manifest_sha256"]:
        raise SystemExit("manifest changed since freeze")
    if hashlib.sha256(CONFIG.read_bytes()).hexdigest() != fr["config_sha256"]:
        raise SystemExit("config changed since freeze")
    out = OUT / "test"
    if (out / "done.json").exists():
        raise SystemExit("the frozen test evaluation has already been completed; it runs once")
    if any(out.glob("*.csv")) and not a.resume:
        raise SystemExit("partial test results exist; continue the interrupted run with --resume")
    pose = fr["pose_for_policy_study"]
    env_ref = [None]
    seeds = [int(x) for x in TRAIN["seeds"]]
    strongest_name = fr["strongest_handcrafted"]
    t_start = time.time()

    def agent_of(policy_fn, mapping, enc_seed=0, memory=None):
        return lambda: build_agent(policy_fn(), mapping, enc_seed, memory, env_ref)

    def frozen_seeds(tag):  # ablation runs that did not finish inside the compute limit are not evaluated
        return [s for s in seeds if str(s) in fr["nse"].get(tag, {})]

    # ---- policy study (same mapping variant for every policy) ----
    sink = _Sink(out / "policy.csv", a.resume, env_ref)
    for set_name in TEST_SETS:
        for slip in (TEST_SLIPS if set_name == "test_id" else (SLIP,)):
            sink.run(set_name, "random_walk", lambda: (NavAgent(None), False), slip)
            for name in ("nearest", "dfs", "utility_tuned"):
                sink.run(set_name, name, agent_of(lambda n=name: handcrafted(n), pose), slip)
            sink.run(set_name, "teacher(priv)", lambda: (NavAgent(ExitAwareTeacher(env_ref), pose="oracle"), False), slip)
            for sd in seeds:
                for meth, tag, rnd in (("nse", "nse", None), ("nse_bc", "nse", 0), ("nse_im", "nse_im", None),
                                       ("nse_im_bc", "nse_im", 0)):
                    sink.run(set_name, meth, agent_of(lambda t=tag, q=sd, r=rnd: nse_policy(t, q, r), pose, sd), slip, sd)
    # ---- memory ablation + feature ablation (test_id, primary noise) ----
    sink = _Sink(out / "ablation.csv", a.resume, env_ref)
    for mem, tag in ((30, "nse_m30"), (0, "nse_m0")):
        for name in dict.fromkeys(("nearest", strongest_name)):
            sink.run("test_id", f"{name}_m{mem}", agent_of(lambda n=name: handcrafted(n), pose, 0, mem))
        for sd in frozen_seeds(tag):
            sink.run("test_id", tag, agent_of(lambda t=tag, q=sd: nse_policy(t, q), pose, sd, mem), seed=sd)
    for sd in frozen_seeds("nse_nostart"):
        sink.run("test_id", "nse_nostart", agent_of(lambda q=sd: nse_policy("nse_nostart", q), pose, sd), seed=sd)
    # ---- mapping study (nearest-frontier policy for every mapping variant) ----
    sink = _Sink(out / "mapping.csv", a.resume, env_ref)
    for name in MAPPINGS:
        learned = ("B6" in name) or ("A4" in name)          # only these depend on the encoder seed
        for sd in (seeds if learned else seeds[:1]):
            for slip in TEST_SLIPS:
                sink.run("test_id", name, agent_of(Nearest, name, sd), slip, sd)
    # ---- full learned system: learned mapping + final learned exploration policy ----
    sink = _Sink(out / "full_system.csv", a.resume, env_ref)
    for sd in seeds:
        for mapping in FULL_SYSTEM_MAPPINGS:
            sink.run("test_id", f"{mapping}+nse", agent_of(lambda q=sd: nse_policy(fr["final_nse"], q), mapping, sd), seed=sd)
    _json(out / "done.json", {"finished_at": time.strftime("%Y-%m-%d %H:%M:%S"), "resumed": bool(a.resume),
                              "seconds_this_invocation": round(time.time() - t_start, 1)})
    print("[test] complete", flush=True)


# ----------------------------------------------------------------------------- analysis of the frozen test
def _boot(d: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    b = np.array([d[rng.integers(len(d), size=len(d))].mean() for _ in range(n_boot)])
    lo, hi = np.percentile(b, [2.5, 97.5])
    return float(lo), float(hi)


def compare(df: pd.DataFrame, a: str, b: str, beta: float) -> dict:
    """Paired maze-level comparison a - b on one (set, slip) slice. Model seeds are averaged per maze first."""
    d = df.assign(succ_b=(df.success & (df.steps_norm <= beta)).astype(float), succ_full=df.success.astype(float),
                  loc_fail=df.loc_fail.astype(float))
    cols = ["succ_b", "succ_full", "steps_norm", "loc_fail", "path_eff", "revisit_rate", "coverage"]
    A, B = d[d.method == a].groupby("index")[cols].mean(), d[d.method == b].groupby("index")[cols].mean()
    idx = A.index.intersection(B.index)
    out: dict[str, Any] = {"a": a, "b": b, "n_mazes": int(len(idx))}
    if len(idx) == 0:
        return out
    for c in cols:
        diff = (A.loc[idx, c] - B.loc[idx, c]).to_numpy(dtype=float)
        lo, hi = _boot(diff)
        out[c] = {"a": float(A.loc[idx, c].mean()), "b": float(B.loc[idx, c].mean()), "diff": float(diff.mean()),
                  "ci_lo": lo, "ci_hi": hi}
    return out


def cmd_report(a) -> None:
    """Apply the pre-registered decision rules (docs/PHASE_IV_PROTOCOL.md section 6) to the frozen test results."""
    fr = json.loads((OUT / "frozen.json").read_text())
    gate = json.loads((OUT / "mapping" / "gate_a.json").read_text())
    T = OUT / "test"
    pol, abl, mp = pd.read_csv(T / "policy.csv"), pd.read_csv(T / "ablation.csv"), pd.read_csv(T / "mapping.csv")
    full = pd.read_csv(T / "full_system.csv") if (T / "full_system.csv").exists() else pd.DataFrame()
    beta, final, strong, pose = fr["primary_budget"], fr["final_nse"], fr["strongest_handcrafted"], fr["pose_for_policy_study"]

    def sl(df, set_name="test_id", slip=SLIP):
        return df[(df.set == set_name) & np.isclose(df.slip, slip)]

    res: dict[str, Any] = {"primary_budget": beta, "final_nse": final, "strongest_handcrafted": strong, "pose": pose}
    # ---- H2 (primary)
    h2 = compare(sl(pol), final, strong, beta)
    checks = {"success_at_budget_ci_above_0": h2["succ_b"]["ci_lo"] > 0, "steps_not_higher": h2["steps_norm"]["diff"] <= 0,
              "full_budget_success_drop_le_0.02": h2["succ_full"]["diff"] >= -0.02}
    verdict = "supported" if all(checks.values()) else ("negative" if h2["succ_b"]["ci_hi"] < 0 else "inconclusive"
                                                        if not checks["success_at_budget_ci_above_0"] else "trade-off")
    res["H2"] = {**h2, "checks": checks, "verdict": verdict,
                 "other_noise": {str(p): compare(sl(pol, slip=p), final, strong, beta) for p in TEST_SLIPS if p != SLIP}}
    # ---- H1 (mapping)
    vs = gate["val_steps_norm"]
    pick = lambda names: min((n for n in names if n in vs), key=lambda n: vs[n], default=None)  # noqa: E731
    L, C = pick(("dr+A4", "dr+A4+verify")), pick(("dr+B6", "dr+B6+verify"))
    m5 = sl(mp)
    if L is not None and (m5.method == L).any():
        h1 = compare(m5, L, "dr", beta)
        res["H1"] = {"learned_variant": L, **h1,
                     "supported": bool(h1["steps_norm"]["ci_hi"] < 0 and h1["succ_full"]["diff"] >= 0),
                     "vs_classical_fusion": compare(m5, L, C, beta) if C else {}, "vs_view_check": compare(m5, L, "vo", beta)}
        # ---- H5 (verification)
        h5 = {str(p): compare(sl(mp, slip=p), "dr+A4+verify", "dr+A4", beta) for p in (SLIP, 0.10)}
        ok = all(v.get("loc_fail", {}).get("ci_hi", 1) < 0 and v["succ_full"]["diff"] >= -0.02 for v in h5.values())
        res["H5"] = {"by_slip": h5, "supported": bool(ok),
                     "classical_pair": {str(p): compare(sl(mp, slip=p), "dr+B6+verify", "dr+B6", beta) for p in (SLIP, 0.10)}}
    # ---- H3 (memory)
    mem = pd.concat([sl(pol), sl(abl)], ignore_index=True)
    h3 = {m: compare(mem, "nse", m, beta) for m in ("nse_m30", "nse_m0")}
    res["H3"] = {"nse_full_vs": h3, "supported": bool(all(v["steps_norm"]["ci_hi"] < 0 for v in h3.values())),
                 "handcrafted": {f"{n} vs {n}_m{k}": compare(mem, n, f"{n}_m{k}", beta)
                                 for n in dict.fromkeys((strong, "nearest")) for k in (30, 0)}}
    # ---- H4 (generalization)
    h4 = {st: compare(sl(pol, st), final, strong, beta) for st in TEST_SETS[1:]}
    falsified = any(v["succ_b"]["ci_hi"] < 0 or v["succ_full"]["diff"] < -0.05 for v in h4.values())
    res["H4"] = {"by_set": h4, "supported": not falsified,
                 "advantage_on": [st for st, v in h4.items() if v["succ_b"]["ci_lo"] > 0]}
    # ---- registered secondary comparisons
    sec = {"dagger_vs_bc(nse)": compare(sl(pol), "nse", "nse_bc", beta),
           "dagger_vs_bc(nse_im)": compare(sl(pol), "nse_im", "nse_im_bc", beta),
           "nse_vs_nse_im": compare(sl(pol), "nse", "nse_im", beta),
           "nse_nostart_vs_nse": compare(mem, "nse_nostart", "nse", beta),
           "final_vs_nearest": compare(sl(pol), final, "nearest", beta),
           "final_vs_teacher(priv)": compare(sl(pol), final, "teacher(priv)", beta)}
    if len(full) and L is not None:
        both = pd.concat([sl(pol)[sl(pol).method == final].assign(method="gate_pose+nse"), sl(full)], ignore_index=True)
        sec["full_system_vs_gate_pose"] = compare(both, f"{L}+nse", "gate_pose+nse", beta)
    res["secondary"] = sec
    # ---- variance: model seeds vs mazes
    v = sl(pol)
    res["variance"] = {m: {"seed_sd_steps_norm": float(v[v.method == m].groupby("seed").steps_norm.mean().std()),
                           "maze_sd_steps_norm": float(v[v.method == m].groupby("index").steps_norm.mean().std())}
                       for m in ("nse", "nse_im", strong)}
    _json(T / "analysis.json", res)
    # ---- tables
    lines = [f"# Phase IV frozen test (final NSE = {final}, strongest handcrafted = {strong}, mapping = {pose}, beta* = {beta})\n"]
    for title, df in (("Policy study", pol), ("Memory and feature ablation (test_id)", abl), ("Mapping study (test_id, nearest policy)", mp),
                      ("Full learned system (test_id)", full)):
        if len(df):
            lines += [f"\n## {title}\n", "```", summarize(df).round(3).to_string(), "```"]
    by_size = pol.assign(succ_b=pol.success & (pol.steps_norm <= beta)).groupby(["size", "method"])[["steps_norm", "succ_b", "success"]].mean()
    lines += ["\n## By maze size (p = 5% where the set has one noise level; test_id pooled over noise)\n", "```",
              by_size.round(3).to_string(), "```"]
    (T / "report_tables.md").write_text("\n".join(lines), encoding="utf-8")
    # ---- figure
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    d = sl(pol)
    show = [("random_walk", "#999999"), ("nearest", "#1f77b4"), (strong, "#2ca02c"), (final, "#d62728"), ("teacher(priv)", "#000000")]
    for m, c in dict(show).items():
        g = d[d.method == m]
        if len(g):
            ax[0].plot(BETAS, [float((g.success & (g.steps_norm <= b)).mean()) for b in BETAS], marker="o", color=c, label=m)
    ax[0].axvline(beta, color="k", lw=0.8, ls=":")
    ax[0].set_xscale("log"); ax[0].set_xlabel("action budget per free cell"); ax[0].set_ylabel("success rate")
    ax[0].set_title("test_id, 5% turn slips: success within budget", fontsize=9); ax[0].legend(fontsize=8)
    sets = [st for st in TEST_SETS if (pol.set == st).any()]
    w = 0.8 / 3
    for k, (m, c) in enumerate((("nearest", "#1f77b4"), (strong, "#2ca02c"), (final, "#d62728"))):
        vals = [sl(pol, st)[sl(pol, st).method == m].steps_norm.mean() for st in sets]
        ax[1].bar(np.arange(len(sets)) + (k - 1) * w, vals, w, color=c, label=m)
    ax[1].set_xticks(np.arange(len(sets))); ax[1].set_xticklabels(sets); ax[1].set_ylabel("actions per free cell (failures = 8)")
    ax[1].set_title("In-distribution and OOD sets, 5% turn slips", fontsize=9); ax[1].legend(fontsize=8)
    fig.tight_layout()
    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG, dpi=130)
    plt.close(fig)
    brief = {k: res[k].get("verdict", res[k].get("supported")) for k in ("H1", "H2", "H3", "H4", "H5") if k in res}
    print(json.dumps(brief, indent=1))
    print(f"saved {T / 'analysis.json'}, {T / 'report_tables.md'}, {FIG}")


# ----------------------------------------------------------------------------- inference interface
def resolve_policy(name: str, seed: int = 0) -> Policy | None:
    """'nearest' | 'dfs' | 'utility_tuned' | 'strongest' | 'random_frontier' | 'random_walk' |
    'nse' / 'nse_m30' / ... (frozen round) | 'nse:<round>' | path to a ranker checkpoint (.pt)."""
    from labyrinth.navigation.ranker import NeuralPolicy

    if name.endswith(".pt"):
        return NeuralPolicy(load_ranker(name)[0], Path(name).parent.name)
    if name.split(":")[0] in TAGS:
        tag, _, rnd = name.partition(":")
        return nse_policy(tag, seed, int(rnd) if rnd else None)
    return handcrafted(name)


def cmd_run(a) -> None:
    """Episode-level evaluation of one policy on one maze set; writes a machine-readable CSV."""
    env_ref = [None]
    agent, images = build_agent(resolve_policy(a.policy, a.seed), a.mapping, a.seed, a.memory, env_ref)
    df = save(rollout(a.set, a.policy, agent, a.slip, env_ref, images, a.limit), Path(a.out))
    print(summarize(df).round(3).T.to_string())
    print(f"saved {a.out}")


def cmd_replay(a) -> None:
    from labyrinth.navigation.replay import export

    spec = maze_set(a.set)[a.index]
    traces, env_ref = {}, [None]
    for name in a.policies:
        agent, images = build_agent(resolve_policy(name, a.seed), a.mapping, a.seed, a.memory, env_ref)
        env = make_env(spec, a.slip, images)
        env_ref[0] = env
        tr: list = []
        r = agent.run(env, trace=tr)
        traces[f"{name}: {r['steps']} actions, {'exit found' if r['success'] else 'timed out'}"] = tr
    out = export(env.maze, traces, Path(a.out), every=a.every, max_frames=a.max_frames)
    print(f"saved {out}")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="labyrinth.phase4")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("manifest").set_defaults(fn=cmd_manifest)
    sub.add_parser("baselines").set_defaults(fn=cmd_baselines)
    m = sub.add_parser("mapping"); m.add_argument("--set", default="val"); m.add_argument("--seeds", type=int, nargs="+", default=[0])
    m.add_argument("--slips", type=float, nargs="+", default=[SLIP]); m.set_defaults(fn=cmd_mapping)
    t = sub.add_parser("train"); t.add_argument("--tags", nargs="+", default=["nse"], choices=list(TAGS))
    t.add_argument("--seeds", type=int, nargs="+", default=[int(x) for x in TRAIN["seeds"]])
    t.add_argument("--rounds", type=int, default=None); t.add_argument("--limit", type=int, default=None); t.set_defaults(fn=cmd_train)
    sub.add_parser("freeze").set_defaults(fn=cmd_freeze)
    te = sub.add_parser("test"); te.add_argument("--resume", action="store_true"); te.set_defaults(fn=cmd_test)
    sub.add_parser("report").set_defaults(fn=cmd_report)
    for name, fn in (("run", cmd_run), ("replay", cmd_replay)):
        q = sub.add_parser(name)
        q.add_argument("--set", default="val"); q.add_argument("--mapping", default="vo", choices=list(MAPPINGS))
        q.add_argument("--slip", type=float, default=SLIP); q.add_argument("--seed", type=int, default=0)
        q.add_argument("--memory", type=int, default=None)
        if name == "run":
            q.add_argument("--policy", default="nearest"); q.add_argument("--limit", type=int, default=None)
            q.add_argument("--out", default="experiments/phase4/run.csv")
        else:
            q.add_argument("--policies", nargs="+", default=["nearest"]); q.add_argument("--index", type=int, default=0)
            q.add_argument("--out", default="artifacts/phase4_replay.gif"); q.add_argument("--every", type=int, default=2)
            q.add_argument("--max-frames", type=int, default=160)
        q.set_defaults(fn=fn)
    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
