"""Reliability-Aware Neural Fusion (RANF) heads, Phase III experiment A.

All variants receive the same agent-visible pair inputs:
  vis   : [e_q*e_c, |e_q-e_c|]   from a frozen Phase I encoder
  mot   : the 11 Phase II motion features + log(p_hat + 1e-3), where p_hat is the
          setting's reliability value (estimated online in the primary setting)
  ana   : analytic features: 1(D=0), log1p(m1), log P(no slip)/10, log LR_odo/10
  base  : analytic B6 log-odds = Platt(visual cosine) + log LR_odo(p_hat)

  A1  plain MLP on (vis, mot)                          [Phase II NSFN design + p input]
  A2  plain MLP on (vis, mot, ana)                     [analytic features as inputs]
  A3  base + MLP(vis, mot, ana)                        [residual over the analytic model]
  A4  base + sigmoid(gate(mot, ana)) * B * tanh(MLP)   [bounded, gated residual]

A3/A4 start from (and can stay at) the analytic model: their correction is initialised
near zero. B bounds how far A4 may move the analytic log-odds.
"""

from __future__ import annotations

import torch
import torch.nn as nn

N_MOT = 12   # 11 Phase II motion features + log p_hat
N_ANA = 4
VARIANT_SPECS = {
    "A1": {"use_ana": False, "residual": None},
    "A2": {"use_ana": True, "residual": None},
    "A3": {"use_ana": True, "residual": "free"},
    "A4": {"use_ana": True, "residual": "gated"},
}


class RANF(nn.Module):
    def __init__(self, variant: str, emb_dim: int = 64, bound: float = 4.0):
        super().__init__()
        spec = VARIANT_SPECS[variant]
        self.variant, self.emb_dim, self.bound = variant, emb_dim, bound
        self.use_ana, self.residual = spec["use_ana"], spec["residual"]
        n_m = N_MOT + (N_ANA if self.use_ana else 0)
        self.vis = nn.Sequential(nn.Linear(2 * emb_dim, 32), nn.ReLU())
        self.mot = nn.Sequential(nn.Linear(n_m, 16), nn.ReLU())
        self.fuse = nn.Sequential(nn.Linear(48, 32), nn.ReLU(), nn.Linear(32, 1))
        if self.residual is not None:  # start at the analytic model
            nn.init.zeros_(self.fuse[-1].weight)
            nn.init.zeros_(self.fuse[-1].bias)
        if self.residual == "gated":
            self.gate = nn.Linear(n_m, 1)
            nn.init.zeros_(self.gate.weight)
            nn.init.constant_(self.gate.bias, -2.0)

    def forward(self, vis: torch.Tensor, mot: torch.Tensor, ana: torch.Tensor, base: torch.Tensor) -> torch.Tensor:
        m = torch.cat([mot, ana], dim=-1) if self.use_ana else mot
        h = self.fuse(torch.cat([self.vis(vis), self.mot(m)], dim=-1)).squeeze(-1)
        if self.residual is None:
            return h
        if self.residual == "free":
            return base + h
        g = torch.sigmoid(self.gate(m)).squeeze(-1)
        return base + g * self.bound * torch.tanh(h)

    def config(self) -> dict:
        return {"variant": self.variant, "emb_dim": self.emb_dim, "bound": self.bound}
