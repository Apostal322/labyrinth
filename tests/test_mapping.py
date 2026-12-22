import numpy as np

from labyrinth.models.mapping import build_map, dead_reckoning_map, evaluate_map, oracle_map


def _cells(seq):
    return np.array(seq, dtype=np.int64)


def _oracle_sim(cells):
    keys = cells[:, 0] * 1000 + cells[:, 1]
    return (keys[:, None] == keys[None, :]).astype(float)


# A 1x3 corridor walked A -> B -> C -> B -> A, with a turn at C.
CELLS = _cells([(1, 1), (1, 2), (1, 3), (1, 3), (1, 2), (1, 1)])
MOVED = np.array([False, True, True, False, True, True])


def test_perfect_similarity_gives_perfect_map():
    res = build_map(_oracle_sim(CELLS), MOVED, threshold=0.5)
    m = evaluate_map(res, CELLS)
    assert res.n_nodes == 3 and m["n_pred_nodes"] == 3
    assert m["gt_revisits"] == 2 and m["correct_closures"] == 2 and m["incorrect_merges"] == 0
    assert m["pair_precision"] == 1.0 and m["pair_recall"] == 1.0
    assert res.edges == {(0, 1), (1, 2)} and m["edge_precision"] == 1.0 and m["edge_recall"] == 1.0
    assert res.frame_node[3] == res.frame_node[2]  # turn in place keeps the node


def test_no_forced_merge_when_evidence_is_weak():
    sim = np.full((6, 6), 0.3)
    res = build_map(sim, MOVED, threshold=0.9)
    m = evaluate_map(res, CELLS)
    assert m["pred_closures"] == 0 and m["missed_revisits"] == 2 and res.n_nodes == 5
    assert m["pair_precision"] != m["pair_precision"] or m["pair_precision"] == 1.0  # nan or 1


def test_margin_rejects_ambiguous_matches():
    cells = _cells([(1, 1), (1, 2), (1, 3), (1, 4)])
    moved = np.array([False, True, True, True])
    sim = np.eye(4)
    sim[3, 0] = sim[3, 1] = 0.95  # frame 3 matches two different nodes equally
    res = build_map(sim, moved, threshold=0.9, margin=0.05, defer_threshold=0.8)
    assert res.event_decision[-1] == 0 and len(res.hypotheses) == 1
    res2 = build_map(sim, moved, threshold=0.9, margin=0.0)
    m = evaluate_map(res2, cells)
    assert m["incorrect_merges"] == 1 and m["closure_precision"] == 0.0


def test_wrong_merge_counted():
    sim = np.eye(6)
    sim[4, 0] = 0.99  # B-revisit wrongly matched to A
    res = build_map(sim, MOVED, threshold=0.9)
    m = evaluate_map(res, CELLS)
    assert m["incorrect_merges"] >= 1 and m["node_purity"] < 1.0


def test_oracle_and_dead_reckoning():
    o = evaluate_map(oracle_map(CELLS, MOVED), CELLS)
    assert o["pair_f1"] == 1.0 and o["incorrect_merges"] == 0
    # proprioception for the walk: start facing east, forward, forward, turn 180 (2 rights), forward, forward
    prev_action = np.array([3, 0, 0, 2, 2, 0, 0])
    moved = np.array([False, True, True, False, False, True, True])
    cells = _cells([(1, 1), (1, 2), (1, 3), (1, 3), (1, 3), (1, 2), (1, 1)])
    dr = evaluate_map(dead_reckoning_map(prev_action, moved, start_heading=1), cells)
    assert dr["pair_f1"] == 1.0 and dr["incorrect_merges"] == 0


def test_collapsed_map_is_not_rewarded():
    """Merging everything must not look precise: merges count only if the node represents the cell."""
    cells = _cells([(1, c) for c in range(1, 9)] + [(1, c) for c in range(8, 0, -1)])
    moved = np.r_[False, np.ones(15, dtype=bool)]
    moved[8] = False  # turn around at the end of the corridor
    res = build_map(np.ones((16, 16)), moved, threshold=0.5)
    m = evaluate_map(res, cells)
    assert m["n_pred_nodes"] <= 2
    assert m["closure_precision"] < 0.5 and m["incorrect_merges"] > m["correct_closures"]
    assert m["pair_precision"] < 0.3
