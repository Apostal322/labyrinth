"""Neural Spatial Fusion Network (NSFN): a small head over frozen place embeddings + reported motion.

    logit = f( [e_q * e_c, |e_q - e_c|]  (visual branch),
               motion features of the reported stream from c to q (motion branch) )

Trained with BCE, so sigmoid(logit) estimates P(same cell | visual pair, reported motion).
Whether it is *calibrated* is measured, not assumed (docs/PHASE_II_DESIGN.md section 8).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from labyrinth.datasets.revisit_sampling import N_MOTION_FEATS


def visual_pair_features(ec: np.ndarray, eq: np.ndarray) -> np.ndarray:
    return np.concatenate([ec * eq, np.abs(ec - eq)], axis=1).astype(np.float32)


class NSFN(nn.Module):
    def __init__(self, emb_dim: int = 64, use_visual: bool = True, use_motion: bool = True,
                 vis_hidden: int = 32, mot_hidden: int = 16, fuse_hidden: int = 32):
        super().__init__()
        if not (use_visual or use_motion):
            raise ValueError("need at least one input branch")
        self.use_visual, self.use_motion, self.emb_dim = use_visual, use_motion, emb_dim
        self.vis = nn.Sequential(nn.Linear(2 * emb_dim, vis_hidden), nn.ReLU()) if use_visual else None
        self.mot = nn.Sequential(nn.Linear(N_MOTION_FEATS, mot_hidden), nn.ReLU()) if use_motion else None
        width = (vis_hidden if use_visual else 0) + (mot_hidden if use_motion else 0)
        self.fuse = nn.Sequential(nn.Linear(width, fuse_hidden), nn.ReLU(), nn.Linear(fuse_hidden, 1))

    def forward(self, vis_feat: torch.Tensor, mot_feat: torch.Tensor) -> torch.Tensor:
        parts = []
        if self.use_visual:
            parts.append(self.vis(vis_feat))
        if self.use_motion:
            parts.append(self.mot(mot_feat))
        return self.fuse(torch.cat(parts, dim=-1)).squeeze(-1)

    def config(self) -> dict:
        return {"emb_dim": self.emb_dim, "use_visual": self.use_visual, "use_motion": self.use_motion}


@torch.no_grad()
def nsfn_logits(model: NSFN, ec: np.ndarray, eq: np.ndarray, mot: np.ndarray, batch: int = 65536) -> np.ndarray:
    model.eval()
    out = np.empty(len(mot), dtype=np.float32)
    for b in range(0, len(mot), batch):
        v = torch.from_numpy(visual_pair_features(ec[b:b + batch], eq[b:b + batch]))
        m = torch.from_numpy(mot[b:b + batch])
        out[b:b + batch] = model(v, m).numpy()
    return out
