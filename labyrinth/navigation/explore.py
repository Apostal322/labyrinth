"""Frontier-selection policies and the candidate features they (and the neural ranker) see.

Every policy receives a ``Decision``: the belief map, the believed pose, the reachable frontier
candidates and BFS data. All of it is agent-side information. Nothing privileged is reachable
from here.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from labyrinth.navigation.belief import DELTAS, UNKNOWN, FREE, BeliefMap, Candidate

N_SCALAR = 20
PATCH = 5
N_FEATS = N_SCALAR + 3 * PATCH * PATCH
MAX_CANDIDATES = 16
# indices of the scalar features that need the persistent map beyond the candidate's surroundings
FEATURE_NAMES = ["cost", "log_cost", "manh_agent", "manh_start", "agent_from_start", "farther_than_agent",
                 "unknown_5x5", "free_5x5", "cluster_size", "age", "ahead", "right", "first_turn", "known_free",
                 "t", "n_cands", "box_r", "box_c", "edge_dist", "cost_rank"]


@dataclass
class Decision:
    belief: BeliefMap
    pose: tuple[int, int, int]
    cands: list[Candidate]
    dist: dict
    parent: dict
    t: int


def first_step_turns(dec: Decision, cell: tuple[int, int]) -> int:
    """Quarter-turns needed before the first move of the path to ``cell`` (0, 1 or 2)."""
    src = dec.pose[:2]
    cur = cell
    if cur == src:
        return 0
    while dec.parent[cur] != src:
        cur = dec.parent[cur]
    d = DELTAS.index((cur[0] - src[0], cur[1] - src[1]))
    diff = (d - dec.pose[2]) % 4
    return {0: 0, 1: 1, 2: 2, 3: 1}[diff]


def candidate_features(dec: Decision) -> np.ndarray:
    """(n_candidates, N_FEATS) float32. Layout: 20 scalars, then a 5x5 one-hot patch around the
    candidate (unknown / free / wall), rotated into the agent's heading frame."""
    b, (r, c, h) = dec.belief, dec.pose
    n = len(dec.cands)
    out = np.zeros((n, N_FEATS), dtype=np.float32)
    r0, r1, c0, c1 = b.box
    agent_from_start = abs(r) + abs(c)
    known_free = b.n_known_free()
    k = PATCH // 2
    fwd, right = DELTAS[h], DELTAS[(h + 1) % 4]
    for i, cand in enumerate(dec.cands):
        fr, fc = cand.cell
        ii, jj = b._ix(fr, fc)
        patch = b.state[ii - k:ii + k + 1, jj - k:jj + k + 1]
        dr, dc = fr - r, fc - c
        from_start = abs(fr) + abs(fc)
        s = out[i]
        s[0] = cand.cost / 20
        s[1] = np.log1p(cand.cost) / 4
        s[2] = (abs(dr) + abs(dc)) / 20
        s[3] = from_start / 20
        s[4] = agent_from_start / 20
        s[5] = (from_start - agent_from_start) / 20
        s[6] = float((patch == UNKNOWN).mean())
        s[7] = float((patch == FREE).mean())
        s[8] = min(cand.size, 20) / 10
        s[9] = min((dec.t - cand.discovered) / 100, 5.0)
        s[10] = (dr * fwd[0] + dc * fwd[1]) / 10
        s[11] = (dr * right[0] + dc * right[1]) / 10
        s[12] = first_step_turns(dec, cand.cell) / 2
        s[13] = known_free / 200
        s[14] = dec.t / 1000
        s[15] = n / MAX_CANDIDATES
        s[16] = (ii - r0) / max(r1 - r0, 1)
        s[17] = (jj - c0) / max(c1 - c0, 1)
        s[18] = min(ii - r0, r1 - ii, jj - c0, c1 - jj) / 10
        s[19] = i / max(n - 1, 1)
        p = np.rot90(patch, k=h)
        s[N_SCALAR:] = (p[..., None] == np.arange(3)).astype(np.float32).reshape(-1)
    return out


# ----------------------------------------------------------------------------- handcrafted policies
class Policy:
    name = "policy"

    def select(self, dec: Decision, rng: np.random.Generator) -> int:
        raise NotImplementedError


class Nearest(Policy):
    """Greedy nearest-frontier: candidates are sorted by path cost."""
    name = "nearest"

    def select(self, dec, rng):
        return 0


class DepthFirst(Policy):
    """Systematic depth-first exploration: always continue with the most recently discovered frontier."""
    name = "dfs"

    def select(self, dec, rng):
        return max(range(len(dec.cands)), key=lambda i: (dec.cands[i].discovered, -dec.cands[i].cost))


class RandomFrontier(Policy):
    name = "random_frontier"

    def select(self, dec, rng):
        return int(rng.integers(len(dec.cands)))


class Utility(Policy):
    """Hand-designed cost-utility rule: score = -cost + w_gain * unknown_5x5 * 25 + w_far * manh_start
    - w_turn * first_turn. Weights are tuned on training mazes by grid search."""

    def __init__(self, w_gain: float = 0.0, w_far: float = 0.0, w_turn: float = 0.0):
        self.w = (w_gain, w_far, w_turn)
        self.name = f"utility(g={w_gain:g},f={w_far:g},t={w_turn:g})"

    def select(self, dec, rng):
        f = candidate_features(dec)
        score = -f[:, 0] * 20 + self.w[0] * f[:, 6] * 25 + self.w[1] * f[:, 3] * 20 - self.w[2] * f[:, 12] * 2
        return int(np.argmax(score))
