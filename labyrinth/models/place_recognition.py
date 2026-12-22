"""Neural place-recognition models.

VisualEncoder      : small CNN, (B, 3, 28, 28) -> L2-normalised embedding.
TemporalEncoder    : shared CNN + GRU over a causal window of frames plus proprioception
                     (one-hot previous commanded action, moved flag) -> embedding at the last step.
PairScorer         : P(same place | A, B) = sigmoid(s * cos(e_A, e_B) + b), s and b learned.

The pair scorer is a pairwise logistic (sigmoid-contrastive) objective: it yields
(1) metric embeddings usable for nearest-neighbour retrieval and map building and
(2) a calibrated-ish probability for thresholding merges, and it accepts explicitly
mined hard negatives (near / aliased) without needing large in-batch negative sets.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


class VisualEncoder(nn.Module):
    def __init__(self, in_ch: int = 3, width: int = 32, feat_dim: int = 128, emb_dim: int = 64, img: int = 28):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, width, 3, padding=1), nn.ReLU(),
            nn.Conv2d(width, width, 3, stride=2, padding=1), nn.ReLU(),        # 14x14
            nn.Conv2d(width, 2 * width, 3, stride=2, padding=1), nn.ReLU(),    # 7x7
            nn.Conv2d(2 * width, 2 * width, 3, padding=1), nn.ReLU(),
        )
        side = (img + 3) // 4
        self.fc = nn.Sequential(nn.Flatten(), nn.Linear(2 * width * side * side, feat_dim), nn.ReLU())
        self.head = nn.Linear(feat_dim, emb_dim)
        self.feat_dim, self.emb_dim = feat_dim, emb_dim

    def features(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.conv(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.head(self.features(x)), dim=-1)


class TemporalEncoder(nn.Module):
    def __init__(self, width: int = 32, feat_dim: int = 128, emb_dim: int = 64, hidden: int = 128, img: int = 28):
        super().__init__()
        self.visual = VisualEncoder(width=width, feat_dim=feat_dim, emb_dim=emb_dim, img=img)
        self.gru = nn.GRU(feat_dim + 4 + 1, hidden, batch_first=True)
        self.head = nn.Linear(hidden + feat_dim, emb_dim)
        self.emb_dim = emb_dim

    def forward(self, x: torch.Tensor, prev_action: torch.Tensor, moved: torch.Tensor) -> torch.Tensor:
        """x: (B, T, 3, H, W); prev_action: (B, T) long in 0..3; moved: (B, T) float."""
        B, T = x.shape[:2]
        f = self.visual.features(x.flatten(0, 1)).view(B, T, -1)
        return self.forward_from_features(f, prev_action, moved)

    def forward_from_features(self, f: torch.Tensor, prev_action: torch.Tensor, moved: torch.Tensor) -> torch.Tensor:
        """f: (B, T, feat_dim) per-frame CNN features (lets inference reuse per-frame features)."""
        a = F.one_hot(prev_action.long(), 4).float()
        h, _ = self.gru(torch.cat([f, a, moved.float().unsqueeze(-1)], dim=-1))
        # skip connection from the current frame's features keeps single-frame evidence available
        return F.normalize(self.head(torch.cat([h[:, -1], f[:, -1]], dim=-1)), dim=-1)


class PairScorer(nn.Module):
    def __init__(self, init_scale: float = 10.0, init_bias: float = -5.0):
        super().__init__()
        self.log_scale = nn.Parameter(torch.tensor(float(init_scale)).log())
        self.bias = nn.Parameter(torch.tensor(float(init_bias)))

    def forward(self, ea: torch.Tensor, eb: torch.Tensor) -> torch.Tensor:
        return self.log_scale.exp() * (ea * eb).sum(-1) + self.bias


class PlaceModel(nn.Module):
    """Wraps an encoder (``cnn`` or ``gru``) and the pair scorer behind one interface."""

    def __init__(self, kind: str = "cnn", window: int = 1, **enc_kwargs: Any):
        super().__init__()
        if kind not in ("cnn", "gru"):
            raise ValueError(kind)
        self.kind = kind
        self.window = 1 if kind == "cnn" else int(window)
        self.encoder = VisualEncoder(**enc_kwargs) if kind == "cnn" else TemporalEncoder(**enc_kwargs)
        self.scorer = PairScorer()

    def embed(self, x: torch.Tensor, prev_action: torch.Tensor | None = None, moved: torch.Tensor | None = None) -> torch.Tensor:
        """cnn: x (B, 3, H, W). gru: x (B, T, 3, H, W) with proprioception (B, T)."""
        if self.kind == "cnn":
            if x.dim() == 5:
                x = x[:, -1]
            return self.encoder(x)
        assert prev_action is not None and moved is not None
        return self.encoder(x, prev_action, moved)

    def pair_logits(self, ea: torch.Tensor, eb: torch.Tensor) -> torch.Tensor:
        return self.scorer(ea, eb)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
