"""Topological mapping from learned place embeddings + movement bookkeeping.

Online, causal, one trajectory at a time. Inputs per frame: an embedding of the
(agent-visible) observation and the agent-visible ``moved`` flag. No coordinates.

Rules
-----
* t = 0 creates node 0.
* ``moved == False`` (a turn or a blocked forward step): the agent is in the same place
  by proprioception -> the frame is attached to the current node (adds a new viewpoint).
* ``moved == True``: candidate place. Score every existing node (except the current one)
  as the max cosine similarity between the query and the node's stored frames.
  - MERGE (loop closure) into the best node only if ``best >= threshold`` AND
    ``best - second_best >= margin`` (rejects ambiguous matches: two different nodes
    looking equally similar is the signature of perceptual aliasing).
  - Otherwise create a new node. If ``best >= defer_threshold`` the event is recorded as a
    deferred loop-closure *hypothesis* (kept separate, never merged automatically).
  - An edge (previous node -> new current node) is added for every movement event.

The learned component decides place identity; graph bookkeeping is deterministic.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np


@dataclass
class MapResult:
    frame_node: np.ndarray                  # node id per frame
    event_frames: np.ndarray                # frames where a place decision was made (t=0 + moves)
    event_decision: np.ndarray              # 0 = new node, 1 = merge (loop closure), 2 = initial
    event_conf: np.ndarray                  # best similarity score at decision time
    edges: set[tuple[int, int]] = field(default_factory=set)
    hypotheses: list[tuple[int, int, float]] = field(default_factory=list)  # (frame, node, score)
    n_nodes: int = 0
    n_conflicts: int = 0                    # merges rejected by the degree (spatial-consistency) check


def build_map(sim: np.ndarray, moved: np.ndarray, threshold: float, margin: float = 0.0,
              defer_threshold: float | None = None, max_views_per_node: int = 32,
              max_degree: int | None = None, confirm: bool = False) -> MapResult:
    """sim: (T, T) similarity matrix between frames of ONE trajectory (only causal entries used).

    ``max_degree`` (Phase II spatial-consistency check): a merge that would give either endpoint
    more than ``max_degree`` distinct neighbours is rejected (a new node is created instead) and
    counted as a conflict. A grid cell has at most 4 neighbours. ``None`` = Phase I behaviour.

    ``confirm`` (Phase III, risk-aware loop closure): an accepted closure into node n is held
    provisionally (the event gets a tentative node) until the next arrival. If that arrival
    confidently (>= threshold) matches a node that is neither n nor a map neighbour of n, the
    closure is contradicted and rejected (counted in ``n_conflicts``); otherwise it is committed
    retroactively. Default False = Phase II behaviour.
    """
    T = len(moved)
    frame_node = -np.ones(T, dtype=np.int64)
    views: list[list[int]] = [[0]]
    frame_node[0] = 0
    cur = 0
    ev_f, ev_d, ev_c = [0], [2], [np.nan]
    edges: set[tuple[int, int]] = set()
    hyps: list[tuple[int, int, float]] = []
    view_frames = np.zeros(T, dtype=np.int64)   # flat list of stored view frames
    view_owner = np.zeros(T, dtype=np.int64)
    n_views = 1
    nbrs: list[set[int]] = [set()]
    conflicts = 0
    pending: tuple[int, int, int] | None = None   # (event index, target node, tentative node)

    def node_scores(t: int, exclude: int) -> np.ndarray:
        sc = np.full(len(views), -np.inf)
        np.maximum.at(sc, view_owner[:n_views], sim[t, view_frames[:n_views]])
        sc[exclude] = -np.inf
        return sc

    def commit(ev_idx: int, target: int, tent: int) -> None:
        nonlocal cur
        frame_node[frame_node == tent] = target
        vo = view_owner[:n_views]
        vo[vo == tent] = target
        views[target].extend(views[tent])
        views[tent] = []
        for x in list(nbrs[tent]):
            nbrs[x].discard(tent)
            if x != target:
                nbrs[x].add(target)
                nbrs[target].add(x)
        nbrs[tent] = set()
        for e in [e for e in edges if tent in e]:
            edges.discard(e)
            a, b = (target if v == tent else v for v in e)
            if a != b:
                edges.add((min(a, b), max(a, b)))
        ev_d[ev_idx] = 1
        if cur == tent:
            cur = target

    for t in range(1, T):
        if confirm and pending is not None and moved[t]:
            ev_idx, target, tent = pending
            pending = None
            sc2 = node_scores(t, cur)
            b2 = int(np.argmax(sc2)) if len(sc2) else -1
            if b2 >= 0 and sc2[b2] >= threshold and b2 != target and b2 not in nbrs[target] and b2 != tent:
                conflicts += 1     # contradicted: keep the tentative node, reject the closure
            else:
                commit(ev_idx, target, tent)
        if not moved[t]:
            frame_node[t] = cur
            if len(views[cur]) < max_views_per_node:
                views[cur].append(t)
                view_frames[n_views], view_owner[n_views] = t, cur
                n_views += 1
            continue
        n_nodes = len(views)
        scores = np.full(n_nodes, -np.inf)
        np.maximum.at(scores, view_owner[:n_views], sim[t, view_frames[:n_views]])
        scores[cur] = -np.inf
        order = np.argsort(-scores)
        best = scores[order[0]] if n_nodes > 1 else -np.inf
        second = scores[order[1]] if n_nodes > 2 else -np.inf
        accept = best >= threshold and (best - second) >= margin
        if accept and max_degree is not None:
            cand = int(order[0])
            if cand not in nbrs[cur] and (len(nbrs[cur]) >= max_degree or len(nbrs[cand]) >= max_degree):
                accept = False
                conflicts += 1
        if accept and confirm:   # provisional: tentative node now, commit/reject at the next arrival
            node = n_nodes
            views.append([])
            nbrs.append(set())
            ev_d.append(0)
            pending = (len(ev_d) - 1, int(order[0]), node)
        elif accept:
            node = int(order[0])
            ev_d.append(1)
        else:
            node = n_nodes
            views.append([])
            nbrs.append(set())
            ev_d.append(0)
            if defer_threshold is not None and best >= defer_threshold and n_nodes > 1:
                hyps.append((t, int(order[0]), float(best)))
        ev_f.append(t)
        ev_c.append(float(best))
        frame_node[t] = node
        if len(views[node]) < max_views_per_node:
            views[node].append(t)
            view_frames[n_views], view_owner[n_views] = t, node
            n_views += 1
        edges.add((min(cur, node), max(cur, node)))
        if node != cur:
            nbrs[cur].add(node)
            nbrs[node].add(cur)
        cur = node
    if pending is not None:
        commit(*pending)
    return MapResult(frame_node, np.array(ev_f), np.array(ev_d), np.array(ev_c), edges, hyps, len(views), conflicts)


def dead_reckoning_map(prev_action: np.ndarray, moved: np.ndarray, start_heading: int = 0) -> MapResult:
    """Category-B baseline: integrate *reported* proprioception into a relative pose; one node per pose.

    Exact when odometry is exact; drifts when turns slip silently.
    """
    T = len(moved)
    deltas = ((-1, 0), (0, 1), (1, 0), (0, -1))
    h, r, c = start_heading, 0, 0
    ids: dict[tuple[int, int], int] = {(0, 0): 0}
    frame_node = np.zeros(T, dtype=np.int64)
    ev_f, ev_d = [0], [2]
    edges: set[tuple[int, int]] = set()
    cur = 0
    for t in range(1, T):
        a = int(prev_action[t])
        if a == 1:
            h = (h - 1) % 4
        elif a == 2:
            h = (h + 1) % 4
        if moved[t]:
            r, c = r + deltas[h][0], c + deltas[h][1]
            existed = (r, c) in ids
            node = ids.setdefault((r, c), len(ids))
            ev_f.append(t)
            ev_d.append(1 if existed else 0)
            edges.add((min(cur, node), max(cur, node)))
            cur = node
        frame_node[t] = cur
    return MapResult(frame_node, np.array(ev_f), np.array(ev_d), np.full(len(ev_f), np.nan), edges, [], len(ids))


def oracle_map(cells: np.ndarray, moved: np.ndarray) -> MapResult:
    """Category-C PRIVILEGED upper bound: node = ground-truth cell."""
    keys = cells[:, 0] * 1000 + cells[:, 1]
    _, node = np.unique(keys, return_inverse=True)
    ev = np.flatnonzero(np.r_[True, moved[1:]])
    seen: set[int] = set()
    dec = []
    for f in ev:
        dec.append(1 if node[f] in seen else (2 if f == 0 else 0))
        seen.add(int(node[f]))
    edges = {(min(node[f - 1], node[f]), max(node[f - 1], node[f])) for f in ev if f > 0}
    return MapResult(node.astype(np.int64), ev, np.array(dec), np.full(len(ev), np.nan), edges, [], int(node.max()) + 1)


# ----------------------------------------------------------------------------- evaluation

def _pairs_count(x: np.ndarray) -> float:
    return float((x * (x - 1) / 2).sum())


def evaluate_map(res: MapResult, cells: np.ndarray, path_metrics: bool = True) -> dict[str, float]:
    """Compare a predicted map with ground truth without comparing node IDs directly.

    * Pairwise place consistency over movement events: two events are "same place" in the
      prediction if they share a node, in truth if they share a cell -> precision/recall/F1.
    * Loop closures: a GT revisit is an event whose cell appeared in an earlier event. A
      predicted merge is correct iff the GT cell is the (possibly tied) majority cell of the
      chosen node's earlier events, i.e. the node represents that place. Incorrect merges and
      missed revisits (GT revisits without a correct merge) are counted explicitly.
    * Graph: each node is labelled by the majority GT cell of its events; an edge is correct
      iff its endpoint labels are 4-adjacent cells. Edge recall = traversed GT adjacencies
      recovered. Path distortion compares predicted-graph hop distance with GT hop distance
      (GT distance measured on the graph of traversed cells) over sampled event pairs.
    """
    ev = res.event_frames
    g = cells[ev, 0] * 1000 + cells[ev, 1]
    n = res.frame_node[ev]
    # pairwise
    _, gi = np.unique(g, return_inverse=True)
    _, ni = np.unique(n, return_inverse=True)
    joint = np.unique(gi * (ni.max() + 1) + ni, return_counts=True)[1]
    tp = _pairs_count(joint)
    pred_pos = _pairs_count(np.bincount(ni))
    true_pos = _pairs_count(np.bincount(gi))
    prec = tp / pred_pos if pred_pos else float("nan")
    rec = tp / true_pos if true_pos else float("nan")
    if not true_pos:
        f1 = float("nan")            # no revisits: same-place F1 undefined
    elif not pred_pos or tp == 0:
        f1 = 0.0                     # revisits exist but none recovered
    else:
        f1 = 2 * prec * rec / (prec + rec)
    # loop closures
    seen_cells: set[int] = set()
    node_cells: dict[int, Counter] = {}
    gt_rev = pred_merge = correct = 0
    for k in range(len(ev)):
        cell, node, dec = int(g[k]), int(n[k]), int(res.event_decision[k])
        is_rev = cell in seen_cells
        gt_rev += is_rev
        if dec == 1:
            pred_merge += 1
            # correct only if the chosen node currently *represents* this cell (majority of its
            # earlier events); merely containing it would reward collapsing the map into few nodes
            counts = node_cells.get(node)
            if counts and counts[cell] == max(counts.values()):
                correct += 1
        seen_cells.add(cell)
        node_cells.setdefault(node, Counter())[cell] += 1
    # graph labelling
    labels = {}
    purity_num = 0
    for node in np.unique(n):
        cs, cnt = np.unique(g[n == node], return_counts=True)
        labels[int(node)] = int(cs[np.argmax(cnt)])
        purity_num += int(cnt.max())
    def adjacent(a: int, b: int) -> bool:
        return abs(a // 1000 - b // 1000) + abs(a % 1000 - b % 1000) == 1
    pe = [(labels[a], labels[b]) for a, b in res.edges if a in labels and b in labels and a != b]
    edge_ok = sum(adjacent(a, b) for a, b in pe)
    gt_edges = {(min(g[k - 1], g[k]), max(g[k - 1], g[k])) for k in range(1, len(ev)) if g[k - 1] != g[k]}
    rec_edges = {(min(a, b), max(a, b)) for a, b in pe if adjacent(a, b)}
    out = {
        "n_events": int(len(ev)),
        "n_gt_places": int(len(np.unique(g))),
        "n_pred_nodes": int(len(np.unique(n))),
        "node_ratio": float(len(np.unique(n)) / len(np.unique(g))),
        "node_purity": purity_num / len(ev),
        "pair_precision": prec, "pair_recall": rec, "pair_f1": f1,
        "gt_revisits": gt_rev, "pred_closures": pred_merge, "correct_closures": correct,
        "incorrect_merges": pred_merge - correct, "missed_revisits": gt_rev - correct,
        "closure_precision": correct / pred_merge if pred_merge else float("nan"),
        "closure_recall": correct / gt_rev if gt_rev else float("nan"),
        "edge_precision": edge_ok / len(pe) if pe else float("nan"),
        "edge_recall": len(rec_edges & gt_edges) / len(gt_edges) if gt_edges else float("nan"),
        "n_hypotheses": len(res.hypotheses),
        "n_conflicts": int(getattr(res, "n_conflicts", 0)),
        # fraction of true places whose events are spread over more than one node
        "fragmentation": float(np.mean([len(np.unique(n[g == cell])) > 1 for cell in np.unique(g)])),
        # collapse: the map no longer separates places (most nodes impure or far too few nodes)
        "collapsed": bool(purity_num / len(ev) < 0.5 or len(np.unique(n)) / len(np.unique(g)) < 0.5),
    }
    if path_metrics:
        out.update(_path_distortion(res, n, g, gt_edges))
    else:
        out.update({"path_ratio_median": float("nan"), "path_abs_err_mean": float("nan")})
    return out


def _path_distortion(res: MapResult, n: np.ndarray, g: np.ndarray, gt_edges, n_pairs: int = 200, seed: int = 0):
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import shortest_path

    def hop(edges, nodes):
        idx = {v: i for i, v in enumerate(nodes)}
        if not edges:
            return idx, None
        r = [idx[a] for a, b in edges] + [idx[b] for a, b in edges]
        c = [idx[b] for a, b in edges] + [idx[a] for a, b in edges]
        m = csr_matrix((np.ones(len(r)), (r, c)), shape=(len(nodes), len(nodes)))
        return idx, shortest_path(m, unweighted=True, directed=False)
    pn = sorted({int(v) for v in n})
    gn = sorted({int(v) for v in g})
    pidx, pd_ = hop([(a, b) for a, b in res.edges if a != b and a in set(pn) and b in set(pn)], pn)
    gidx, gd = hop(list(gt_edges), gn)
    if pd_ is None or gd is None:
        return {"path_ratio_median": float("nan"), "path_abs_err_mean": float("nan")}
    rng = np.random.default_rng(seed)
    a = rng.integers(len(n), size=n_pairs)
    b = rng.integers(len(n), size=n_pairs)
    ratios, errs = [], []
    for x, y in zip(a, b):
        dg = gd[gidx[int(g[x])], gidx[int(g[y])]]
        if dg == 0 or not np.isfinite(dg):
            continue
        dp = pd_[pidx[int(n[x])], pidx[int(n[y])]]
        if not np.isfinite(dp):
            continue
        ratios.append(dp / dg)
        errs.append(abs(dp - dg))
    return {"path_ratio_median": float(np.median(ratios)) if ratios else float("nan"),
            "path_abs_err_mean": float(np.mean(errs)) if errs else float("nan")}
