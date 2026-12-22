"""Inference interface: per-frame embeddings for a whole split (no gradients, eval mode).

Inputs are agent-visible only: rendered frames (deterministic eval noise) and, for the
temporal model, commanded previous actions and moved flags.
"""

from __future__ import annotations

import numpy as np
import torch

from labyrinth.datasets.place_pairs import SplitData
from labyrinth.models.place_recognition import PlaceModel


@torch.no_grad()
def embed_split(model: PlaceModel, data: SplitData, device: str = "cpu", seed: int = 0,
                batch: int = 512, traj_ids: np.ndarray | None = None) -> np.ndarray:
    """(N, emb_dim) float32 embeddings for every frame (NaN for skipped trajectories)."""
    was_training = model.training
    model.eval()
    out = np.full((data.n, model.encoder.emb_dim if model.kind == "gru" else model.encoder.emb_dim), np.nan, dtype=np.float32)
    trajs = range(data.n_traj) if traj_ids is None else traj_ids
    zero_feat = None
    if model.kind == "gru":
        enc = model.encoder
        zero_feat = enc.visual.features(torch.zeros(1, 3, data.codes.shape[1] * 4, data.codes.shape[2] * 4, device=device))
    for tr in trajs:
        s, e = int(data.traj_start[tr]), int(data.traj_end[tr])
        idx = np.arange(s, e)
        if model.kind == "cnn":
            for b in range(0, len(idx), batch):
                x = torch.from_numpy(data.render_eval(idx[b:b + batch], seed)).to(device)
                out[idx[b:b + batch]] = model.embed(x).cpu().numpy()
            continue
        enc = model.encoder
        feats = []
        for b in range(0, len(idx), batch):
            x = torch.from_numpy(data.render_eval(idx[b:b + batch], seed)).to(device)
            feats.append(enc.visual.features(x))
        f = torch.cat(feats)                                  # (n, feat)
        f = torch.cat([zero_feat, f])                         # row 0 = padding feature
        w = data.windows(idx, model.window)                   # (n, T) global indices or -1
        local = np.where(w < 0, 0, w - s + 1)
        a, m = data.window_proprio(w)
        for b in range(0, len(idx), batch):
            fw = f[torch.from_numpy(local[b:b + batch]).to(device)]
            emb = enc.forward_from_features(fw, torch.from_numpy(a[b:b + batch]).to(device),
                                            torch.from_numpy(m[b:b + batch].astype(np.float32)).to(device))
            out[idx[b:b + batch]] = emb.cpu().numpy()
    model.train(was_training)
    return out


@torch.no_grad()
def pair_probabilities(model: PlaceModel, emb: np.ndarray, i: np.ndarray, j: np.ndarray) -> np.ndarray:
    """P(same place) for frame pairs; reads scorer parameters without moving the model."""
    scale = float(model.scorer.log_scale.exp())
    bias = float(model.scorer.bias)
    logits = scale * (emb[i] * emb[j]).sum(1) + bias
    return (1.0 / (1.0 + np.exp(-logits))).astype(np.float32)
