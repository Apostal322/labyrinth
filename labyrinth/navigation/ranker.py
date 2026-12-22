"""Neural Spatial Explorer (NSE): a learned frontier-ranking policy (Phase IV).

    candidate features x_i (agent-side only) -> phi -> h_i
    context = [mean_j h_j, max_j h_j] over the valid candidates (permutation invariant)
    score_i = psi([h_i, context]);  invalid slots are masked to -inf

Works with any number of candidates (padded to a batch maximum and masked). The policy picks
argmax score; a BFS planner on the belief map then executes the route to that frontier.

Teachers (training-time only):
  * info-matched: the handcrafted ``Nearest`` policy (imitation sanity check)
  * PRIVILEGED ``ExitAwareTeacher``: knows the true maze and exit, and prefers the frontier with
    the smallest true cost  d(agent, frontier) + d(frontier, exit). The student never sees
    this information; whether the target is learnable from its inputs is measured.
"""

from __future__ import annotations

from collections import deque

import numpy as np
import torch
import torch.nn as nn

from labyrinth.environments.maze import HEADING_DELTAS
from labyrinth.navigation.belief import rot_cw
from labyrinth.navigation.explore import MAX_CANDIDATES, N_FEATS, N_SCALAR, Decision, Policy, candidate_features


class FrontierRanker(nn.Module):
    def __init__(self, n_feats: int = N_FEATS, hidden: int = 64, feature_mask: list[int] | None = None):
        """``feature_mask``: optional list of input feature indices to zero out (ablations)."""
        super().__init__()
        self.n_feats, self.hidden = n_feats, hidden
        keep = torch.ones(n_feats)
        if feature_mask:
            keep[feature_mask] = 0
        self.register_buffer("keep", keep)
        self.phi = nn.Sequential(nn.Linear(n_feats, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.psi = nn.Sequential(nn.Linear(3 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """x (B, K, F), mask (B, K) bool -> scores (B, K) with -inf at invalid slots."""
        h = self.phi(x * self.keep)
        m = mask.unsqueeze(-1)
        mean = (h * m).sum(1) / m.sum(1).clamp(min=1)
        mx = h.masked_fill(~m, -1e9).max(1).values
        ctx = torch.cat([mean, mx], dim=-1).unsqueeze(1).expand(-1, h.shape[1], -1)
        s = self.psi(torch.cat([h, ctx], dim=-1)).squeeze(-1)
        return s.masked_fill(~mask, float("-inf"))

    def config(self) -> dict:
        return {"n_feats": self.n_feats, "hidden": self.hidden,
                "feature_mask": [int(i) for i in torch.nonzero(self.keep == 0).flatten()]}


class NeuralPolicy(Policy):
    def __init__(self, model: FrontierRanker, name: str = "nse"):
        self.model, self.name = model.eval(), name

    @torch.no_grad()
    def scores(self, dec: Decision) -> np.ndarray:
        x = torch.from_numpy(candidate_features(dec))[None]
        return self.model(x, torch.ones(1, x.shape[1], dtype=torch.bool))[0].numpy()

    def select(self, dec, rng):
        return int(np.argmax(self.scores(dec)))


# ----------------------------------------------------------------------------- privileged teacher
def true_distances(maze, src: tuple[int, int]) -> np.ndarray:
    n = maze.size
    dist = np.full((n, n), -1, dtype=np.int32)
    dist[src] = 0
    q = deque([src])
    while q:
        r, c = q.popleft()
        for dr, dc in HEADING_DELTAS:
            nr, nc = r + int(dr), c + int(dc)
            if 0 <= nr < n and 0 <= nc < n and maze.grid[nr, nc] == 0 and dist[nr, nc] < 0:
                dist[nr, nc] = dist[r, c] + 1
                q.append((nr, nc))
    return dist


def teacher_costs(cells: list[tuple[int, int]], env) -> np.ndarray:
    """PRIVILEGED: true cost-to-exit through each candidate. Requires an exact believed pose
    (training rollouts use the oracle pose), so believed cells map exactly onto true cells."""
    pv = env.privileged()
    if not hasattr(env, "_exit_dist"):
        env._exit_dist = true_distances(pv.maze, pv.exit)
    d_agent = true_distances(pv.maze, pv.pos)
    n = pv.maze.size
    out = np.full(len(cells), 1e6)
    for i, cell in enumerate(cells):
        d = rot_cw(cell, pv.start_heading)
        tr, tc = pv.start[0] + d[0], pv.start[1] + d[1]
        if 0 <= tr < n and 0 <= tc < n and d_agent[tr, tc] >= 0:
            out[i] = d_agent[tr, tc] + env._exit_dist[tr, tc]
    return out


def soft_target(costs: np.ndarray, temperature: float = 2.0) -> np.ndarray:
    z = -(costs - costs.min()) / temperature
    p = np.exp(z - z.max())
    return (p / p.sum()).astype(np.float32)


class ExitAwareTeacher(Policy):
    """PRIVILEGED policy (data generation and upper-bound reference only)."""
    name = "teacher(privileged)"

    def __init__(self, env_ref: list):
        self.env_ref = env_ref

    def select(self, dec, rng):
        return int(np.argmin(teacher_costs([c.cell for c in dec.cands], self.env_ref[0])))


# ----------------------------------------------------------------------------- dataset helpers
def pad_batch(feats: list[np.ndarray], targets: list[np.ndarray]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, K = len(feats), MAX_CANDIDATES
    x = np.zeros((B, K, N_FEATS), dtype=np.float32)
    y = np.zeros((B, K), dtype=np.float32)
    m = np.zeros((B, K), dtype=bool)
    for i, (f, t) in enumerate(zip(feats, targets)):
        n = len(f)
        x[i, :n], y[i, :n], m[i, :n] = f, t, True
    return torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(m)


def ranking_loss(scores: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Listwise cross-entropy between the masked softmax of the scores and the target distribution."""
    logp = torch.log_softmax(scores, dim=1)
    logp = torch.where(mask, logp, torch.zeros_like(logp))
    return -(target * logp).sum(1).mean()


SCALAR_IDX = list(range(N_SCALAR))
