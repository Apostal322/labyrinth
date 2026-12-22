"""Bounded, resumable training of RANF heads on precomputed pair features (frozen encoders).

Length-aware sampling (Experiment B): every training pair carries a weight that equalises the
total weight of each log-spaced revisit-gap bin, within each class, so long gaps are neither
ignored nor duplicated.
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

from labyrinth.evaluation.metrics import binary_metrics
from labyrinth.models.ranf import RANF

GAP_BINS = np.array([0, 20, 60, 150, 400, 1000, 10**9])


@dataclass
class RanfTensors:
    vis: np.ndarray
    mot: np.ndarray
    ana: np.ndarray
    base: np.ndarray
    y: np.ndarray
    dt: np.ndarray

    def __len__(self) -> int:
        return len(self.y)


def length_aware_weights(dt: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Equal total weight per (class, gap bin); mean weight 1."""
    b = np.digitize(dt, GAP_BINS) - 1
    w = np.zeros(len(dt), dtype=np.float64)
    for cls in (0, 1):
        for k in np.unique(b):
            m = (b == k) & (y == cls)
            if m.any():
                w[m] = 1.0 / m.sum()
    return (w * len(w) / w.sum()).astype(np.float32)


def _logits(model: RANF, t: RanfTensors, idx=None, batch: int = 65536) -> np.ndarray:
    idx = np.arange(len(t)) if idx is None else idx
    out = np.empty(len(idx), dtype=np.float32)
    model.eval()
    with torch.no_grad():
        for b in range(0, len(idx), batch):
            i = idx[b:b + batch]
            out[b:b + batch] = model(*(torch.from_numpy(a[i]) for a in (t.vis, t.mot, t.ana, t.base))).numpy()
    model.train()
    return out


def train_ranf(train: RanfTensors, val: RanfTensors, out_dir: Path, *, variant: str, seed: int,
               length_aware: bool = True, lr: float = 1e-3, weight_decay: float = 1e-4, batch: int = 512,
               max_epochs: int = 40, patience: int = 5, resume: bool = False,
               meta: dict[str, Any] | None = None) -> tuple[RANF, dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    model = RANF(variant, emb_dim=train.vis.shape[1] // 2)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    rng = np.random.default_rng([seed, 31])
    start, step, best, bad = 0, 0, -np.inf, 0
    last = out_dir / "last.pt"
    if resume and last.exists():
        ck = torch.load(last, map_location="cpu", weights_only=False)
        if ck["seed"] != seed or ck["variant"] != variant:
            raise ValueError("resume identity mismatch")
        model.load_state_dict(ck["model_state"])
        opt.load_state_dict(ck["optimizer_state"])
        rng.bit_generator.state = ck["rng_state"]
        torch.set_rng_state(ck["torch_rng_state"].cpu())
        start, step, best, bad = ck["epoch"] + 1, ck["step"], ck["best"], ck["bad_epochs"]
    w = length_aware_weights(train.dt, train.y) if length_aware else np.ones(len(train), np.float32)
    pos_w = float((w * (train.y == 0)).sum() / max((w * (train.y == 1)).sum(), 1e-9))
    t0 = time.time()
    for epoch in range(start, max_epochs):
        perm = rng.permutation(len(train))
        losses = []
        for b in range(0, len(perm), batch):
            i = perm[b:b + batch]
            logit = model(*(torch.from_numpy(a[i]) for a in (train.vis, train.mot, train.ana, train.base)))
            y = torch.from_numpy(train.y[i])
            ww = torch.from_numpy(w[i]) * torch.where(y > 0, torch.tensor(pos_w), torch.tensor(1.0))
            loss = (F.binary_cross_entropy_with_logits(logit, y, reduction="none") * ww).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            step += 1
            losses.append(loss.item())
        vm = binary_metrics(_logits(model, val), val.y)
        with (out_dir / "metrics.jsonl").open("a") as f:
            f.write(json.dumps({"epoch": epoch, "step": step, "loss": float(np.mean(losses)), "val_ap": vm["ap"]}) + "\n")
        state = {"model_state": model.state_dict(), "model_cfg": model.config(), "optimizer_state": opt.state_dict(),
                 "rng_state": rng.bit_generator.state, "torch_rng_state": torch.get_rng_state(), "epoch": epoch,
                 "step": step, "seed": seed, "variant": variant, "meta": meta or {}}
        if vm["ap"] > best + 1e-4:
            best, bad = vm["ap"], 0
            torch.save({**state, "best": best, "bad_epochs": bad}, out_dir / "best.pt")
        else:
            bad += 1
        torch.save({**state, "best": best, "bad_epochs": bad}, last)
        if bad >= patience:
            break
    model = load_ranf(out_dir / "best.pt")
    summary = {"variant": variant, "seed": seed, "best_val_ap": float(best), "steps": step,
               "seconds": round(time.time() - t0, 1), "n_train": len(train), "length_aware": length_aware,
               "n_params": sum(p.numel() for p in model.parameters()), "meta": meta or {}}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return model, summary


def load_ranf(path: Path | str) -> RANF:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = RANF(**ck["model_cfg"])
    m.load_state_dict(ck["model_state"])
    m.eval()
    return m
