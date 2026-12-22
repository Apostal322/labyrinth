"""Online loop-closure relocalization with the Phase III mappers (Phase IV mapping-utility study).

The Phase III scorers (analytic B6, learned A4) decide *place identity* from a frozen visual
encoder, the reported odometry stream and the online reliability estimate. Here they run
step by step inside a navigation episode:

  frame -> frozen CNN(+GRU) embedding -> score against all earlier frames -> OnlineTopoMapper
  (same threshold / margin / degree rules and the frozen Phase III calibration) -> on an accepted
  closure the agent's believed pose is reset to the pose stored with that node's anchor frame;
  the heading is recovered by aligning the current view with the anchor's stored view.

Optional geometric verification (H5): a closure is accepted only if the aligned views agree on
at least ``verify`` of their mutually known cells.

Agent-visible inputs only. ``OraclePlaceScorer`` is the PRIVILEGED ceiling (true cell identity).
"""

from __future__ import annotations

import numpy as np

from labyrinth.environments.simulator import FORWARD, LEFT, NO_ACTION, RIGHT
from labyrinth.navigation.belief import DELTAS, view_agreement, world_aligned


class OnlineTopoMapper:
    """Incremental equivalent of ``models.mapping.build_map`` (confirm=False)."""

    def __init__(self, threshold: float, margin: float = 0.0, max_degree: int | None = 4, max_views: int = 32):
        self.thr, self.margin, self.max_degree, self.max_views = threshold, margin, max_degree, max_views
        self.views: list[list[int]] = [[0]]
        self.nbrs: list[set[int]] = [set()]
        self.frame_node = [0]
        self.cur = 0
        self.conflicts = 0
        self.first_frame = [0]

    def stay(self, t: int) -> int:
        if len(self.views[self.cur]) < self.max_views:
            self.views[self.cur].append(t)
        self.frame_node.append(self.cur)
        return self.cur

    def propose(self, scores: np.ndarray) -> tuple[bool, int, float]:
        """``scores[c]`` for every earlier frame c. Returns (accept, node, best score)."""
        n = len(self.views)
        node_s = np.full(n, -np.inf)
        for k, fr in enumerate(self.views):
            if fr and k != self.cur:
                node_s[k] = scores[fr].max()
        if n < 2:
            return False, -1, -np.inf
        order = np.argsort(-node_s)
        best = float(node_s[order[0]])
        second = float(node_s[order[1]]) if n > 2 else -np.inf
        accept = best >= self.thr and (best - second) >= self.margin
        cand = int(order[0])
        if accept and self.max_degree is not None and cand not in self.nbrs[self.cur] and (
                len(self.nbrs[self.cur]) >= self.max_degree or len(self.nbrs[cand]) >= self.max_degree):
            accept = False
            self.conflicts += 1
        return bool(accept), cand, best

    def commit(self, t: int, accept: bool, node: int) -> int:
        if not accept:
            node = len(self.views)
            self.views.append([])
            self.nbrs.append(set())
            self.first_frame.append(t)
        if len(self.views[node]) < self.max_views:
            self.views[node].append(t)
        if node != self.cur:
            self.nbrs[self.cur].add(node)
            self.nbrs[node].add(self.cur)
        self.cur = node
        self.frame_node.append(node)
        return node


class _Track:
    """Growing reported-odometry track with the attributes FusionData's feature code expects."""

    def __init__(self, cap: int):
        self.dr = np.zeros((cap, 3), dtype=np.int64)
        self.turns_cum = np.zeros(cap, dtype=np.int64)
        self.moves_cum = np.zeros(cap, dtype=np.int64)
        self.actions = np.full(cap, NO_ACTION, dtype=np.int64)
        self.n = 1

    def push(self, action: int, moved: bool) -> None:
        t = self.n
        r, c, h = self.dr[t - 1]
        if action == LEFT:
            h = (h - 1) % 4
        elif action == RIGHT:
            h = (h + 1) % 4
        if action == FORWARD and moved:
            r, c = r + DELTAS[h][0], c + DELTAS[h][1]
        self.dr[t] = (r, c, h)
        self.turns_cum[t] = self.turns_cum[t - 1] + (action in (LEFT, RIGHT))
        self.moves_cum[t] = self.moves_cum[t - 1] + bool(moved)
        self.actions[t] = action
        self.n += 1


class FusionScorer:
    """Scores the newest frame against all earlier ones with a Phase III scorer (B6 or A4)."""

    def __init__(self, name: str, ctx, model=None, device: str = "cpu"):
        from labyrinth.phase3 import P3Scorer

        self.name, self.ctx, self.device = name, ctx, device
        self.scorer = P3Scorer(name, ctx, model)
        if ctx.emb._model is None:  # frozen Phase I encoder, CPU inference
            from labyrinth.training.checkpoints import load_checkpoint

            ctx.emb._model, _ = load_checkpoint(ctx.emb.checkpoint, device)
        self.enc_model = ctx.emb._model
        self.needs_image = True

    def reset(self, cap: int) -> None:
        import torch

        self.track = _Track(cap)
        self.feats, self.E = [], []
        self.moved = [False]
        self.p_hat = [0.0]
        est = self.ctx.est
        self._logpost = np.zeros(len(est.grid))
        self._last_at: dict[int, int] = {}
        with torch.no_grad(), np.errstate(divide="ignore"):
            self._log1mp = np.log1p(-est.grid)
            enc = self.enc_model.encoder
            self._zero_feat = enc.visual.features(torch.zeros(1, 3, 28, 28)) if self.enc_model.kind == "gru" else None

    def _embed(self, image: np.ndarray) -> np.ndarray:
        import torch

        m = self.enc_model
        with torch.no_grad():
            x = torch.from_numpy(image[None])
            if m.kind == "cnn":
                return m.embed(x)[0].numpy()
            enc = m.encoder
            self.feats.append(enc.visual.features(x))
            W = m.window
            t = len(self.feats) - 1
            idx = list(range(t - W + 1, t + 1))
            f = torch.cat([self.feats[i] if i >= 0 else self._zero_feat for i in idx])[None]
            a = torch.tensor([[int(self.track.actions[i]) if i >= 0 else NO_ACTION for i in idx]])
            mv = torch.tensor([[float(self.moved[i]) if i >= 0 else 0.0 for i in idx]])
            return enc.forward_from_features(f, a, mv)[0].numpy()

    def _update_reliability(self, t: int, arrival: bool) -> None:
        """Incremental copy of ReliabilityEstimator.estimate (tested equal to the batch version)."""
        est, tr = self.ctx.est, self.track
        key = int((tr.dr[t, 0] + (1 << 14)) * (1 << 15) + (tr.dr[t, 1] + (1 << 14)))
        if arrival:
            c = self._last_at.get(key)
            if c is not None:
                n = tr.turns_cum[t] - tr.turns_cum[c]
                if n >= 1:
                    lr = float(np.exp(np.clip(est.log_lr_vis(float(self.E[c] @ self.E[t])), -30, 30)))
                    q0 = np.exp(n * self._log1mp)
                    self._logpost = est.decay * self._logpost + np.log(q0 * lr + (1 - q0))
        self._last_at[key] = t
        lp = self._logpost + est.log_prior
        w = np.exp(lp - lp.max())
        w /= w.sum()
        self.p_hat.append(float(w @ est.grid))

    def start(self, obs: dict) -> None:
        self.E.append(self._embed(obs["image"]))
        self._last_at[int((1 << 14) * (1 << 15) + (1 << 14))] = 0

    def observe(self, obs: dict, action: int) -> None:
        self.track.push(action, obs["moved"])
        self.moved.append(bool(obs["moved"]))
        self.E.append(self._embed(obs["image"]))
        self._update_reliability(self.track.n - 1, bool(obs["moved"]))

    def score_row(self) -> np.ndarray:
        """Scores of the newest frame q against frames 0..q-1 (agent-visible inputs only)."""
        from labyrinth.datasets.revisit_sampling import FusionData
        from labyrinth.models.motion_prior import log_lr_odo, one_slip_counts
        from labyrinth.models.neural_fusion import visual_pair_features
        from labyrinth.phase3 import EPS, EPS0

        tr, q = self.track, self.track.n - 1
        c = np.arange(q)
        qq = np.full(q, q)
        E = np.stack(self.E)
        cos = (E[c] * E[qq]).sum(1)
        p = np.full(q, self.p_hat[q])
        mot = np.column_stack([FusionData.motion_features(tr, c, qq), np.log(p + 1e-3)]).astype(np.float32)
        l1, n = FusionData.odometry_terms(tr, c, qq)
        dz = l1 == 0
        m1 = one_slip_counts(tr.dr[:q + 1, :2], tr.actions[:q + 1], np.arange(q + 1) > 0, q)
        llr = np.clip(log_lr_odo(dz, m1, n, p, EPS, eps0=EPS0), -30, 30)
        with np.errstate(divide="ignore"):
            lp0 = np.clip(n * np.log1p(-p), -30, 0)
        x = {"vis": visual_pair_features(E[c], E[qq]), "mot": mot,
             "ana": np.column_stack([dz, np.log1p(m1), lp0 / 10, llr / 10]).astype(np.float32),
             "base": np.clip(self.ctx.a * cos + self.ctx.b + llr, -40, 40).astype(np.float32),
             "cos": cos, "dz": dz, "n": n, "p": p}
        return self.scorer.score(x)


class OraclePlaceScorer:
    """PRIVILEGED ceiling: score = +10 if the earlier frame was at the same true cell, else -inf."""
    needs_image = False
    name = "oracle_place"

    def __init__(self, env_ref: list):
        self.env_ref = env_ref  # single-element list holding the current NavEnv

    def reset(self, cap: int) -> None:
        self.cells = []

    def start(self, obs: dict) -> None:
        self.cells.append(self.env_ref[0].pos)

    def observe(self, obs: dict, action: int) -> None:
        self.cells.append(self.env_ref[0].pos)

    def score_row(self) -> np.ndarray:
        cur = self.cells[-1]
        return np.array([10.0 if c == cur else -np.inf for c in self.cells[:-1]])


class LoopClosureRelocalizer:
    def __init__(self, scorer, threshold: float, margin: float = 0.0, verify: float | None = None, cap: int = 12000):
        self.scorer, self.thr, self.margin, self.verify, self.cap = scorer, threshold, margin, verify, cap
        self.needs_image = scorer.needs_image

    def reset(self, obs: dict, pose: tuple[int, int, int]) -> None:
        self.scorer.reset(self.cap)
        self.scorer.start(obs)
        self.mapper = OnlineTopoMapper(self.thr, self.margin)
        self.poses = [pose]
        self.wviews = [world_aligned(obs["view"], pose[2]).copy()]
        self.closures = self.rejected = self.pose_changes = 0

    def update(self, obs: dict, pose: tuple[int, int, int], action: int, t: int) -> tuple[int, int, int]:
        self.scorer.observe(obs, action)
        if not obs["moved"]:
            self.mapper.stay(t)
        else:
            accept, node, _ = self.mapper.propose(self.scorer.score_row())
            new_pose = pose
            if accept:
                a = self.mapper.first_frame[node]
                ar, ac, _ = self.poses[a]
                agree = [view_agreement(world_aligned(obs["view"], h), self.wviews[a]) for h in range(4)]
                best = max(range(4), key=lambda h: (agree[h][0], h == pose[2]))
                if self.verify is not None and (agree[best][0] < self.verify or agree[best][1] < 6):
                    accept = False
                    self.rejected += 1
                else:
                    new_pose = (ar, ac, best)
            self.mapper.commit(t, accept, node)
            if accept:
                self.closures += 1
                self.pose_changes += new_pose != pose
                pose = new_pose
        self.poses.append(pose)
        self.wviews.append(world_aligned(obs["view"], pose[2]).copy())
        return pose
