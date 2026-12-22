"""Bounded, reproducible training of place-recognition models.

Each run writes to ``experiments/<run_id>/``: resolved config, per-epoch metrics
(JSONL), TensorBoard logs, ``best.pt`` (selected on validation AP) and ``last.pt``
(for resuming), plus a row in ``experiments/ledger.csv``.
"""

from __future__ import annotations

import copy
import csv
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from labyrinth.datasets.place_pairs import PairSampler, SplitData, fixed_eval_pairs
from labyrinth.evaluation.metrics import binary_metrics
from labyrinth.models.inference import embed_split, pair_probabilities
from labyrinth.models.place_recognition import count_parameters
from labyrinth.training.checkpoints import build_model, load_checkpoint, save_checkpoint
from labyrinth.utils.seeds import git_sha, package_versions, set_seed


def _batch_inputs(model, data: SplitData, idx: np.ndarray, rng: np.random.Generator, device: str, banks=None):
    if model.kind == "cnn":
        return (torch.from_numpy(data.render(idx, rng, banks=banks)).to(device),)
    w = data.windows(idx, model.window)
    x = torch.from_numpy(data.render(w, rng, banks=banks)).to(device)
    a, m = data.window_proprio(w)
    return x, torch.from_numpy(a).to(device), torch.from_numpy(m.astype(np.float32)).to(device)


def pair_loss(model, data: SplitData, batch, rng: np.random.Generator, device: str, aug_prob: float = 0.0) -> torch.Tensor:
    """``aug_prob`` > 0 (Phase III H5): with that probability per pair, render BOTH frames of the
    pair with the same random appearance (appearance is constant within a maze)."""
    banks = None
    if aug_prob > 0:
        from labyrinth.environments.observations import random_tile_banks, tile_bank

        n = len(batch.i)
        banks = random_tile_banks(rng, n)
        keep = rng.random(n) >= aug_prob   # these pairs keep their true theme
        for k in np.flatnonzero(keep):
            banks[k] = tile_bank(int(data.theme[batch.i[k]]))
    ea = model.embed(*_batch_inputs(model, data, batch.i, rng, device, banks))
    eb = model.embed(*_batch_inputs(model, data, batch.j, rng, device, banks))
    logits = model.pair_logits(ea, eb)
    return F.binary_cross_entropy_with_logits(logits, torch.from_numpy(batch.label).to(device))


def validate(model, data: SplitData, pairs, device: str, seed: int) -> dict[str, float]:
    trajs = np.unique(data.traj_id[np.r_[pairs.i, pairs.j]])
    emb = embed_split(model, data, device=device, seed=seed, traj_ids=trajs)
    p = pair_probabilities(model, emb, pairs.i, pairs.j)
    return binary_metrics(p, pairs.label)


def _append_ledger(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    if not new:
        with path.open(newline="") as f:
            header = next(csv.reader(f), None)
        if header is not None and header != list(row):
            row = {k: row.get(k, "") for k in header}
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def train(config: dict[str, Any], resume: str | None = None, experiments_dir: Path = Path("experiments")) -> Path:
    cfg = copy.deepcopy(config)
    if resume:
        # The run's identity (seed, model, data) comes from the checkpoint; the passed config may
        # only extend the budget (max_epochs / max_minutes / patience).
        saved = torch.load(resume, map_location="cpu", weights_only=False)["config"]
        budget = {k: cfg["training"][k] for k in ("max_epochs", "max_minutes", "patience") if k in cfg["training"]}
        cfg = copy.deepcopy(saved)
        cfg.pop("_provenance", None)
        cfg["training"].update(budget)
    tcfg, mcfg = cfg["training"], cfg["model"]
    seed = int(cfg.get("seed", 0))
    set_seed(seed)
    device = tcfg.get("device", "cpu")
    if device == "cuda" and not torch.cuda.is_available():
        print("[train] CUDA unavailable, falling back to CPU", flush=True)
        device = "cpu"
    torch.set_num_threads(int(tcfg.get("num_threads", 4)))

    data_root = Path(cfg["data"]["root"]) / cfg["data"]["name"]
    train_data = SplitData(data_root, "train")
    val_data = SplitData(data_root, "val")
    sampler = PairSampler(train_data, revisit_frac=float(tcfg.get("revisit_frac", 0.5)))
    val_pairs = fixed_eval_pairs(val_data, int(tcfg.get("val_pairs", 4000)), seed=1000)
    n_vt = int(tcfg.get("val_trajs", val_data.n_traj))  # validate on a fixed subset of val mazes (speed)
    keep = val_data.traj_id[val_pairs.i] < n_vt
    val_pairs = type(val_pairs)(val_pairs.i[keep], val_pairs.j[keep], val_pairs.label[keep], val_pairs.kind[keep])

    if resume:
        model, ckpt = load_checkpoint(resume, device)
        model.train()
        run_dir = Path(resume).parent
        start_epoch, step, best = ckpt["epoch"] + 1, ckpt["step"], ckpt["best_score"]
        rng = np.random.default_rng()
        rng.bit_generator.state = ckpt["rng_state"]
        if ckpt.get("torch_rng_state") is not None:
            torch.set_rng_state(ckpt["torch_rng_state"].cpu())  # map_location may have moved it to CUDA
        bad_epochs = ckpt.get("bad_epochs", 0)
    else:
        arch = {"kind": mcfg["kind"], "window": mcfg.get("window", 1), **mcfg.get("encoder", {})}
        model = build_model(arch).to(device)
        run_id = f"{datetime.now():%Y%m%d-%H%M%S}_{cfg.get('name', mcfg['kind'])}_s{seed}"
        run_dir = experiments_dir / run_id
        run_dir.mkdir(parents=True, exist_ok=False)  # never overwrite a previous run
        start_epoch, step, best, bad_epochs = 0, 0, -np.inf, 0
        rng = np.random.default_rng([seed, 2024])
        ckpt = None

    opt = torch.optim.AdamW(model.parameters(), lr=float(tcfg["lr"]), weight_decay=float(tcfg.get("weight_decay", 1e-4)))
    if ckpt is not None and ckpt.get("optimizer_state"):
        opt.load_state_dict(ckpt["optimizer_state"])

    sha = git_sha()
    cfg["_provenance"] = {"git_sha": sha, "packages": package_versions(), "dataset_version": train_data.dataset_version(),
                          "n_params": count_parameters(model), "device": device}
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    from torch.utils.tensorboard import SummaryWriter

    writer = SummaryWriter(str(run_dir / "tb"))
    print(f"[train] run_dir={run_dir} params={count_parameters(model)} device={device}", flush=True)

    B = int(tcfg["batch_pairs"])
    steps_per_epoch = int(tcfg["steps_per_epoch"])
    max_epochs = int(tcfg["max_epochs"])
    max_seconds = float(tcfg.get("max_minutes", 1.75)) * 60
    patience = int(tcfg.get("patience", 3))
    clip = float(tcfg.get("grad_clip", 1.0))
    t0 = time.time()
    stop_reason = "max_epochs"
    epoch = start_epoch - 1
    last_val: dict[str, float] = {}

    def checkpoint(name: str) -> None:
        save_checkpoint(run_dir / name, model, opt, config=cfg, epoch=epoch, step=step, val_metrics=last_val,
                        dataset_version=train_data.dataset_version(), seed=seed, git_sha=sha, best_score=float(best),
                        rng_state=rng.bit_generator.state, torch_rng_state=torch.get_rng_state(), bad_epochs=bad_epochs)

    try:
        for epoch in range(start_epoch, max_epochs):
            model.train()
            losses = []
            for _ in range(steps_per_epoch):
                batch = sampler.sample(B, rng)
                loss = pair_loss(model, train_data, batch, rng, device, aug_prob=float(tcfg.get("appearance_aug", 0.0)))
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"non-finite loss at step {step}")
                opt.zero_grad(set_to_none=True)
                loss.backward()
                gn = torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
                opt.step()
                step += 1
                losses.append(loss.item())
                if step % 25 == 0:
                    writer.add_scalar("train/loss", loss.item(), step)
                    writer.add_scalar("train/grad_norm", float(gn), step)
            last_val = validate(model, val_data, val_pairs, device, seed=1000)
            rec = {"epoch": epoch, "step": step, "train_loss": float(np.mean(losses)), "elapsed_s": round(time.time() - t0, 1),
                   **{f"val_{k}": v for k, v in last_val.items()}}
            with (run_dir / "metrics.jsonl").open("a") as f:
                f.write(json.dumps(rec) + "\n")
            writer.add_scalar("val/ap", last_val["ap"], step)
            writer.add_scalar("val/auroc", last_val["auroc"], step)
            writer.add_scalar("train/epoch_loss", rec["train_loss"], step)
            print(f"[train] epoch {epoch} step {step} loss {rec['train_loss']:.4f} val_ap {last_val['ap']:.4f} "
                  f"val_auroc {last_val['auroc']:.4f} t={rec['elapsed_s']}s", flush=True)
            if last_val["ap"] > best + 1e-4:
                best, bad_epochs = last_val["ap"], 0
                checkpoint("best.pt")
            else:
                bad_epochs += 1
            checkpoint("last.pt")
            if bad_epochs >= patience:
                stop_reason = "early_stopping"
                break
            if time.time() - t0 > max_seconds:
                stop_reason = "time_budget"
                break
    except KeyboardInterrupt:
        stop_reason = "interrupted"
        checkpoint("last.pt")
        print("[train] interrupted; saved last.pt (resume with --resume)", flush=True)
    writer.close()
    summary = {"run_dir": str(run_dir), "stop_reason": stop_reason, "epochs_completed": epoch + 1, "steps": step,
               "best_val_ap": float(best), "train_seconds": round(time.time() - t0, 1), "device": device,
               "n_params": count_parameters(model)}
    (run_dir / "train_summary.json").write_text(json.dumps(summary, indent=2))
    _append_ledger(experiments_dir / "ledger.csv", {
        "run_id": run_dir.name, "timestamp": datetime.now().isoformat(timespec="seconds"), "git_sha": sha,
        "seed": seed, "model": mcfg["kind"], "window": mcfg.get("window", 1),
        "dataset_version": train_data.dataset_version(), "steps": step, "stop_reason": stop_reason,
        "best_val_ap": round(float(best), 5), "train_seconds": summary["train_seconds"], "device": device})
    print(f"[train] done: {summary}", flush=True)
    return run_dir
