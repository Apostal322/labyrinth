"""Bounded, resumable training of the Neural Belief Navigator's localization models (Phase V).

One run = (tag, seed). Everything a run needs to continue after an interruption is in ``last.pt``:
weights, optimizer, scheduler, epoch, history and the best validation loss. The shuffling of every
epoch is derived from (seed, epoch), so a resumed run repeats exactly what an uninterrupted run does.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from labyrinth.pomdp import data as D
from labyrinth.pomdp.nbn import NBN, outcome_loss


def _tensors(d: dict, idx: np.ndarray, device: str):
    return (torch.from_numpy(d["view"][idx]).to(device), torch.from_numpy(d["prev_action"][idx]).to(device),
            torch.from_numpy(d["moved"][idx].astype(np.int64)).to(device), torch.from_numpy(d["outcome"][idx].astype(np.int64)).to(device))


def _logits(model: NBN, view, act, rep, window: int | None):
    return model(view, act, rep)[0] if window is None else model.forward_window(view, act, rep, int(window))


@torch.no_grad()
def predict(model: NBN, d: dict, window: int | None = None, device: str = "cpu", batch: int = 50) -> np.ndarray:
    """Log-probabilities (trajectories, frames, 3) of the executed motion. Uses agent-visible fields only."""
    model.eval()
    out = []
    for i in range(0, len(d["view"]), batch):
        idx = np.arange(i, min(i + batch, len(d["view"])))
        view = torch.from_numpy(d["view"][idx]).to(device)
        act = torch.from_numpy(d["prev_action"][idx]).to(device)
        rep = torch.from_numpy(d["moved"][idx].astype(np.int64)).to(device)
        out.append(torch.log_softmax(_logits(model, view, act, rep, window), dim=-1).cpu().numpy())
    return np.concatenate(out)


def outcome_metrics(logp: np.ndarray, d: dict) -> dict:
    """Held-out quality of the motion classifier. ``d`` must contain the privileged labels."""
    y, nom = d["outcome"], d["nominal"]
    valid = y >= 0
    pred = logp.argmax(-1)
    err = valid & (y != nom)
    ok = valid & (y == nom)
    nll = float(-np.take_along_axis(logp, np.maximum(y, 0)[..., None].astype(np.int64), -1)[..., 0][valid].mean())
    p = np.bincount(y[valid], minlength=3) / valid.sum()
    return {"nll": nll, "nll_constant": float(-(p[p > 0] * np.log(p[p > 0])).sum()),
            "accuracy": float((pred == y)[valid].mean()), "error_event_accuracy": float((pred == y)[err].mean()),
            "false_alarm_rate": float((pred != y)[ok].mean()), "n_error_events": int(err.sum())}


def train_run(tag: str, seed: int, spec: dict, cfg: dict, out_root: Path, *, device: str = "cpu", data_root: Path | None = None,
              deadline: float | None = None, max_epochs: int | None = None, train: dict | None = None, val: dict | None = None,
              stop_after: int | None = None) -> dict:
    """Train or resume one run. Returns its summary; ``status`` is 'done', 'budget' (stopped by the wall-clock
    limit, resumable) or 'running'."""
    from labyrinth.utils.seeds import git_sha, package_versions

    opt_cfg = cfg["optim"]
    max_epochs = int(max_epochs or opt_cfg["max_epochs"])
    run = Path(out_root) / f"{tag}_s{seed}"
    run.mkdir(parents=True, exist_ok=True)
    train = train or D.load_set("train", root=data_root)
    val = val or D.load_set("val", root=data_root)
    pool = D.subset_indices(spec["subset"], root=data_root) if spec.get("subset") else np.arange(len(train["view"]))
    window = spec.get("window")
    torch.manual_seed(seed)
    model = NBN(mode=spec["mode"], **cfg["model"]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=float(opt_cfg["lr"]), weight_decay=float(opt_cfg["weight_decay"]))
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=float(opt_cfg["lr_factor"]), patience=int(opt_cfg["lr_patience"]))
    state = {"epoch": 0, "best": float("inf"), "best_epoch": -1, "bad": 0, "history": [], "seconds": 0.0, "status": "running"}
    last = run / "last.pt"
    if last.exists():
        ck = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(ck["state"])
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        state = ck["train_state"]
        if state["status"] == "done":
            return _summary(tag, seed, spec, state, model)
        state["status"] = "running"
    batch = int(opt_cfg["batch"])
    done_here = 0
    while state["epoch"] < max_epochs and state["bad"] < int(opt_cfg["patience"]):
        if (deadline is not None and time.time() > deadline) or (stop_after is not None and done_here >= stop_after):
            state["status"] = "budget"       # interrupted between epochs: everything needed to continue is in last.pt
            break
        done_here += 1
        t0 = time.time()
        epoch = state["epoch"]
        order = pool[np.random.default_rng([seed, epoch, 77]).permutation(len(pool))]
        model.train()
        losses = []
        for i in range(0, len(order), batch):
            view, act, rep, y = _tensors(train, np.sort(order[i:i + batch]), device)
            loss = outcome_loss(_logits(model, view, act, rep, window), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(opt_cfg["grad_clip"]))
            opt.step()
            losses.append(float(loss.detach()))
        m = outcome_metrics(predict(model, val, window, device), val)
        sched.step(m["nll"])
        state["epoch"] = epoch + 1
        state["seconds"] += time.time() - t0
        state["history"].append({"epoch": epoch, "train_loss": float(np.mean(losses)), "val_nll": m["nll"],
                                 "val_error_event_accuracy": m["error_event_accuracy"], "val_false_alarm_rate": m["false_alarm_rate"],
                                 "lr": float(opt.param_groups[0]["lr"]), "seconds": round(time.time() - t0, 1)})
        meta = {"tag": tag, "seed": seed, "spec": spec, "model": cfg["model"], "optim": opt_cfg, "git_sha": git_sha(),
                "versions": package_versions(("numpy", "torch")), "manifest_sha256": D.sha256(D.MANIFEST),
                "benchmark_sha256": D.sha256(D.BENCH), "n_train_trajectories": int(len(pool))}
        if m["nll"] < state["best"] - 1e-5:
            state.update(best=m["nll"], best_epoch=epoch, bad=0, best_metrics=m)
            torch.save({"state": model.state_dict(), "cfg": model.cfg, "meta": {**meta, "epoch": epoch, "val": m}}, run / "best.pt")
        else:
            state["bad"] += 1
        torch.save({"state": model.state_dict(), "cfg": model.cfg, "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                    "train_state": state, "meta": meta}, last)
        print(f"[train] {tag}_s{seed} epoch {epoch}: train {np.mean(losses):.4f} val nll {m['nll']:.4f} "
              f"(constant {m['nll_constant']:.4f}) error events {m['error_event_accuracy']:.3f} false alarms "
              f"{m['false_alarm_rate']:.4f} ({time.time() - t0:.0f}s)", flush=True)
    if state["status"] == "running":
        state["status"] = "done"
        ck = torch.load(last, map_location=device, weights_only=False)
        ck["train_state"] = state
        torch.save(ck, last)
    summary = _summary(tag, seed, spec, state, model)
    (run / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8", newline="\n")
    return summary


def _summary(tag: str, seed: int, spec: dict, state: dict, model: NBN) -> dict:
    return {"tag": tag, "seed": seed, "status": state["status"], "epochs": state["epoch"], "best_epoch": state["best_epoch"],
            "best_val_nll": state["best"], "best_metrics": state.get("best_metrics"), "seconds": round(state["seconds"], 1),
            "parameters": model.n_parameters(), "mode": spec["mode"], "window": spec.get("window"), "subset": spec.get("subset")}
