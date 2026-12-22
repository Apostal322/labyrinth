"""Phase IV navigation environment, belief map, planner and classical agents (no torch needed)."""

import numpy as np
import pytest

from labyrinth.environments.generator import generate_maze
from labyrinth.environments.maze import Maze, bfs_distances
from labyrinth.environments.simulator import FORWARD, LEFT, RIGHT
from labyrinth.navigation.agent import NavAgent, turn_slipped
from labyrinth.navigation.belief import FREE, UNKNOWN, WALL, BeliefMap, rot_cw, world_aligned
from labyrinth.navigation.env import NavEnv, optimal_actions
from labyrinth.navigation.explore import (DepthFirst, Decision, N_FEATS, Nearest, RandomFrontier, Utility,
                                           candidate_features)


def corridor(n=11, goal_col=9):
    g = np.ones((n, n), dtype=np.uint8)
    g[5, 1:n - 1] = 0
    return Maze(g, (5, 1), (5, goal_col), np.zeros_like(g), "manual", 0)


# ------------------------------------------------------------------ environment
def test_observation_keys_hold_no_privileged_fields():
    env = NavEnv(generate_maze(15, "dfs", 1), seed=0, render_images=True)
    obs = env.reset()
    assert set(obs) == {"view", "exit_mask", "prev_action", "moved", "image"}
    assert obs["view"].shape == (7, 7) and obs["image"].shape == (3, 28, 28)
    obs2, reward, term, trunc, info = env.step(LEFT)
    assert set(info) == {"t"} and reward == 0.0


def test_exit_visible_only_within_line_of_sight():
    m = corridor(13, goal_col=11)            # exit 10 cells east of the start, far outside the 7x7 window
    env = NavEnv(m, seed=0, dropout=0.0)
    obs = env.reset()
    assert not obs["exit_mask"].any()
    env.heading = 1                           # (test-only) face east
    seen_at = None
    for step in range(12):
        obs, _, term, _, _ = env.step(FORWARD)
        d = m.goal[1] - env.pos[1]
        if obs["exit_mask"].any():
            seen_at = seen_at or d
            assert d <= 3 and obs["view"][obs["exit_mask"]][0] == 1   # inside the window and on a visible floor cell
        else:
            assert d > 3 or term
        if term:
            break
    assert seen_at == 3 and term
    # a wall between agent and exit hides it even inside the window
    g = m.grid.copy()
    g[5, 9] = 1
    g[4, 8] = g[4, 9] = g[3, 9] = g[3, 10] = g[3, 11] = g[4, 11] = 0   # detour so the maze stays solvable
    env = NavEnv(Maze(g, (5, 1), (5, 11), m.decor, "manual", 0), seed=0, dropout=0.0)
    env.reset()
    env.pos, env.heading = (5, 8), 1
    assert not env._obs(3, False)["exit_mask"].any()


def test_dropout_hides_exit_with_its_cell():
    m = corridor(9, goal_col=3)
    env = NavEnv(m, seed=0, dropout=1.0)   # every cell except the agent's own is dropped
    assert not env.reset()["exit_mask"].any()


def test_termination_truncation_and_invalid_action():
    m = corridor(9, goal_col=3)
    env = NavEnv(m, seed=0, budget_factor=1.0)
    env.reset()
    with pytest.raises(ValueError):
        env.step(7)
    env.heading = 3                          # face west: forward bumps into the wall forever
    term = trunc = False
    n = 0
    while not (term or trunc):
        obs, _, term, trunc, _ = env.step(FORWARD)
        n += 1
        assert not obs["moved"]
    assert trunc and not term and n == env.max_steps == env.n_free
    env.reset()
    env.heading = 1
    env.step(FORWARD)
    _, reward, term, trunc, _ = env.step(FORWARD)
    assert term and not trunc and reward == 1.0


def test_env_is_deterministic_and_slips_are_silent():
    m = generate_maze(15, "loopy", 3)
    acts = np.random.default_rng(0).integers(0, 3, 200)
    runs = []
    for _ in range(2):
        env = NavEnv(m, turn_slip=0.3, seed=5)
        env.reset()
        trace = []
        for a in acts:
            obs, _, term, trunc, _ = env.step(int(a))
            trace.append((env.pos, env.heading, obs["view"].tobytes(), env.privileged().slipped))
            if term or trunc:
                break
        runs.append(trace)
    assert runs[0] == runs[1] and any(s for *_, s in runs[0])
    env = NavEnv(m, turn_slip=1.0, seed=5)
    env.reset()
    h = env.heading
    obs, *_ = env.step(LEFT)
    assert env.heading == h and obs["prev_action"] == LEFT and "slipped" not in obs


def test_optimal_actions_counts_moves_and_turns():
    m = corridor(9, goal_col=4)
    assert optimal_actions(m, (5, 1), 1, (5, 4)) == 3          # facing the exit: 3 moves
    assert optimal_actions(m, (5, 1), 0, (5, 4)) == 4          # one turn first
    assert optimal_actions(m, (5, 1), 3, (5, 4)) == 5          # two turns first


# ------------------------------------------------------------------ belief map / frontiers / planner
def test_belief_frame_rotation_is_consistent():
    """Integrating views along a walk reproduces the true maze up to the initial rotation."""
    m = generate_maze(15, "prim", 2)
    env = NavEnv(m, seed=1, dropout=0.0)
    res = NavAgent(Nearest(), pose="dr", seed=0).run(env)
    assert res["success"] and res["map_acc"] == 1.0 and res["max_pos_err"] == 0
    assert rot_cw((-1, 0), 1) == (0, 1) and rot_cw(rot_cw((2, -3), 3), 1) == (2, -3)
    v = np.arange(49).reshape(7, 7)
    assert np.array_equal(world_aligned(np.rot90(v, k=2), 2), v)


def test_frontier_generation_and_reachability():
    b = BeliefMap()
    view = np.zeros((7, 7), dtype=np.uint8)
    view[3, 0:7] = 1                         # an east-west corridor through the agent, walls above and below
    view[2, :] = view[4, :] = 2
    b.integrate(view, np.zeros((7, 7), bool), (0, 0, 0), 0)
    dist, parent = b.bfs((0, 0))
    cands = b.candidates((0, 0), dist)
    assert {c.cell for c in cands} == {(0, -3), (0, 3)}      # both corridor ends border unknown space
    assert all(c.cost == 3 and c.cell in dist for c in cands)
    assert b.path(parent, (0, 0), (0, 3)) == [(0, 0), (0, 1), (0, 2), (0, 3)]
    # an isolated free cell behind unknown space is a frontier cell but not a reachable candidate
    b.state[b._ix(0, 6)] = FREE
    assert (0, 6) not in {c.cell for c in b.candidates((0, 0), b.bfs((0, 0))[0])}
    # visited cells are never frontiers
    b.visited[b._ix(0, 3)] = 1
    assert (0, 3) not in {c.cell for c in b.candidates((0, 0), b.bfs((0, 0))[0])}


def test_bump_contradiction_and_memory_window():
    b = BeliefMap()
    b.state[b._ix(0, 1)] = FREE
    assert b.mark_wall(0, 1) and b.get(0, 1) == WALL and not b.mark_wall(0, 1)
    m = BeliefMap(memory=5)
    view = np.ones((7, 7), dtype=np.uint8)
    m.integrate(view, np.zeros((7, 7), bool), (0, 0, 0), 0)
    m.integrate(view, np.zeros((7, 7), bool), (0, 20, 0), 3)
    assert m.get(0, 0) == FREE
    m.integrate(view, np.zeros((7, 7), bool), (0, 20, 0), 10)   # the first observation is now older than 5 steps
    assert m.get(0, 0) == UNKNOWN and m.get(0, 20) == FREE and m.visited[m._ix(0, 0)] == 0


def test_candidate_features_shape_and_content():
    m = generate_maze(15, "dfs", 4)
    env = NavEnv(m, seed=0)
    rec = []
    NavAgent(Nearest(), pose="oracle", recorder=rec).run(env)
    assert rec and all(r["feats"].shape == (len(r["cells"]), N_FEATS) for r in rec)
    f = rec[0]["feats"]
    assert np.all(np.isfinite(f)) and np.all(np.diff(f[:, 0]) >= 0)          # sorted by path cost
    assert np.allclose(f[:, 20:].reshape(len(f), 25, 3).sum(-1), 1.0)       # one-hot patch
    assert all(r["choice"] == 0 for r in rec)                               # Nearest picks the first


# ------------------------------------------------------------------ agents
def test_turn_slip_check_uses_only_views():
    m = generate_maze(15, "loopy", 6)
    env = NavEnv(m, turn_slip=0.5, seed=3, dropout=0.05)
    obs = env.reset()
    agree = n = 0
    rng = np.random.default_rng(0)
    for _ in range(300):
        a = int(rng.integers(0, 3))
        prev = obs["view"]
        obs, _, term, trunc, _ = env.step(a)
        if a != FORWARD:
            agree += turn_slipped(prev, obs["view"], a) == env.privileged().slipped
            n += 1
        if term or trunc:
            break
    assert n > 50 and agree / n > 0.97


@pytest.mark.parametrize("policy", [Nearest(), DepthFirst(), Utility(0.5, 0.5, 1.0), RandomFrontier()])
def test_map_based_explorers_solve_mazes_with_exact_odometry(policy):
    for seed, gen in enumerate(["dfs", "prim", "loopy", "rooms"]):
        env = NavEnv(generate_maze(15, gen, 50 + seed), seed=seed)
        r = NavAgent(policy, pose="dr", seed=0).run(env)
        assert r["loc_fail"] is False and r["map_acc"] == 1.0
        assert 0 < r["coverage"] <= 1.0 and 0 <= r["revisit_rate"] < 1.0
        if policy.name != "random_frontier":     # a random frontier choice may legitimately time out
            assert r["success"] and 0 < r["path_eff"] <= 1.0 and r["steps"] >= r["opt_actions"]


def test_dead_reckoning_degrades_and_view_check_recovers():
    out = {"dr": [], "vo": []}
    for seed in range(8):
        m = generate_maze(15, ["dfs", "prim"][seed % 2], 70 + seed)
        for pose in out:
            out[pose].append(NavAgent(Nearest(), pose=pose, seed=0).run(NavEnv(m, turn_slip=0.1, seed=seed)))
    assert np.mean([r["loc_fail"] for r in out["dr"]]) > 0.5
    assert np.mean([r["loc_fail"] for r in out["vo"]]) < 0.2
    assert np.mean([r["steps_norm"] for r in out["vo"]]) < np.mean([r["steps_norm"] for r in out["dr"]])


def test_memory_helps_and_rollouts_are_deterministic():
    res = {}
    for mem in (None, 0):
        res[mem] = [NavAgent(Nearest(), pose="oracle", memory=mem, seed=0).run(
            NavEnv(generate_maze(15, "dfs", 90 + s), seed=s)) for s in range(6)]
    assert np.mean([r["steps_norm"] for r in res[None]]) < np.mean([r["steps_norm"] for r in res[0]])
    env = NavEnv(generate_maze(15, "loopy", 99), turn_slip=0.05, seed=4)
    a = NavAgent(DepthFirst(), pose="vo", seed=1).run(env)
    b = NavAgent(DepthFirst(), pose="vo", seed=1).run(env)
    keys = ("success", "steps", "coverage", "revisit_rate", "max_pos_err", "n_decisions", "map_acc")
    assert all(a[k] == b[k] for k in keys)


def test_random_walk_baseline_runs_and_can_time_out():
    env = NavEnv(generate_maze(21, "dfs", 5), seed=0, budget_factor=0.5)
    r = NavAgent(None, seed=0).run(env)
    assert r["steps"] <= env.max_steps and (r["success"] or r["steps"] == env.max_steps)
    assert r["path_eff"] == 0.0 or r["success"]


def test_belief_recentres_when_the_believed_position_leaves_the_buffer():
    """Regression for the frozen-test crash on 51x51 mazes (protocol amendment A2): a dead-reckoned
    position that drifts out of the belief buffer starts a fresh map centred on it instead of indexing
    outside the array. Inside the buffer nothing changes (origin stays (0, 0))."""
    view = np.ones((7, 7), dtype=np.uint8)            # all floor
    mask = np.zeros((7, 7), dtype=bool)
    b = BeliefMap(radius=12)
    b.integrate(view, mask, (0, 0, 0), 0)
    b.integrate(view, mask, (0, 4, 0), 1)             # still inside: no reset, no shift
    assert b.origin == (0, 0) and b.resets == 0 and b.get(0, 0) == FREE and b.get(0, 7) == FREE
    b.integrate(view, mask, (0, 30, 1), 2)            # far outside the 25x25 buffer
    assert b.resets == 1 and b.origin == (0, 30)
    assert b.get(0, 30) == FREE and b.get(0, 0) == UNKNOWN and b.get(500, -500) == UNKNOWN
    dist, _ = b.bfs((0, 30))
    assert (0, 33) in dist and (3, 27) in dist and len(dist) == 49
    cands = b.candidates((0, 30), dist)
    assert cands and all(abs(k.cell[0]) <= 3 and abs(k.cell[1] - 30) <= 3 for k in cands)
    b.integrate(view, mask, (-40, 30, 2), 3)          # and again, in another direction
    assert b.resets == 2 and b.origin == (-40, 30) and b.get(-40, 30) == FREE
