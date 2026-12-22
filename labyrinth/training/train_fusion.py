"""Training for the NSFN head on precomputed pair features (frozen encoder = Experiment A).

Bounded and resumable: one checkpoint per epoch (model, optimiser, numpy + torch RNG
state, epoch, step, best score). Model selection uses validation AP on the frozen
genuine-revisit benchmark of ``val_p05``.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from labyrinth.datasets.revisit_sampling import FusionData, PairSet
from labyrinth.evaluation.fusion_scorers import Embeddings
from labyrinth.evaluation.metrics import binary_metrics
from labyrinth.models.neural_fusion import NSFN, visual_pair_features


@dataclass
class PairTensors:
    vis: np.ndarray
    mot: np.ndarray
    y: np.ndarray


def pair_tensors(emb: Embeddings, fds: list[FusionData], pairs: list[PairSet]) -> PairTensors:
    V, M, Y = [], [], []
    for fd, p in zip(fds, pairs):
        E = emb.get(fd)
        V.append(visual_pair_features(E[p.c], E[p.q]))
        M.append(fd.motion_features(p.c, p.q))
        Y.append(p.label)
    return PairTensors(np.concatenate(V), np.concatenate(M), np.concatenate(Y).astype(np.float32))


def _evaluate(model: NSFN, t: PairTensors) -> dict[str, float]:
    model.eval()
    with torch.no_grad():
        logit = model(torch.from_numpy(t.vis), torch.from_numpy(t.mot)).numpy()
    model.train()
    return binary_metrics(logit, t.y)


def train_nsfn(train: PairTensors, val: PairTensors, out_dir: Path, *, seed: int, model_cfg: dict[str, Any],
               lr: float = 1e-3, weight_decay: float = 1e-4, batch: int = 512, max_epochs: int = 40,
               patience: int = 5, resume: bool = False, meta: dict[str, Any] | None = None) -> tuple[NSFN, dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    model = NSFN(**model_cfg)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    rng = np.random.default_rng([seed, 77])
    start_epoch, step, best, bad = 0, 0, -np.inf, 0
    last = out_dir / "last.pt"
    if resume and last.exists():
        ck = torch.load(last, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model_state"])
        opt.load_state_dict(ck["optimizer_state"])
        rng.bit_generator.state = ck["rng_state"]
        torch.set_rng_state(ck["torch_rng_state"].cpu())
        start_epoch, step, best, bad = ck["epoch"] + 1, ck["step"], ck["best"], ck["bad_epochs"]
        if ck["seed"] != seed:
            raise ValueError(f"resume seed mismatch: checkpoint {ck['seed']} vs requested {seed}")
    pos_weight = torch.tensor(float((train.y == 0).sum() / max((train.y == 1).sum(), 1)))
    n = len(train.y)
    t0 = time.time()
    log = []
    for epoch in range(start_epoch, max_epochs):
        perm = rng.permutation(n)
        losses = []
        for b in range(0, n, batch):
            idx = perm[b:b + batch]
            logit = model(torch.from_numpy(train.vis[idx]), torch.from_numpy(train.mot[idx]))
            loss = F.binary_cross_entropy_with_logits(logit, torch.from_numpy(train.y[idx]), pos_weight=pos_weight)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
            losses.append(loss.item())
        vm = _evaluate(model, val)
        rec = {"epoch": epoch, "step": step, "train_loss": float(np.mean(losses)), "val_ap": vm["ap"], "val_auroc": vm["auroc"]}
        log.append(rec)
        with (out_dir / "metrics.jsonl").open("a") as f:
            f.write(json.dumps(rec) + "\n")
        state = {"model_state": model.state_dict(), "model_cfg": model.config(), "optimizer_state": opt.state_dict(),
                 "rng_state": rng.bit_generator.state, "torch_rng_state": torch.get_rng_state(), "epoch": epoch,
                 "step": step, "seed": seed, "meta": meta or {}}
        if vm["ap"] > best + 1e-4:
            best, bad = vm["ap"], 0
            torch.save({**state, "best": best, "bad_epochs": bad, "val_metrics": vm}, out_dir / "best.pt")
        else:
            bad += 1
        torch.save({**state, "best": best, "bad_epochs": bad}, last)
        if bad >= patience:
            break
    ck = torch.load(out_dir / "best.pt", map_location="cpu", weights_only=False)
    model = NSFN(**ck["model_cfg"])
    model.load_state_dict(ck["model_state"])
    model.eval()
    summary = {"best_val_ap": float(best), "best_epoch": ck["epoch"], "steps": step, "seconds": round(time.time() - t0, 1),
               "n_train_pairs": int(n), "n_params": sum(p.numel() for p in model.parameters())}
    (out_dir / "summary.json").write_text(json.dumps({**summary, "meta": meta or {}}, indent=2))
    return model, summary


def load_nsfn(path: Path | str) -> NSFN:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = NSFN(**ck["model_cfg"])
    m.load_state_dict(ck["model_state"])
    m.eval()
    return m
