import numpy as np
import pytest

from labyrinth.environments.difficulty import analyze_maze
from labyrinth.environments.generator import GENERATORS, generate_maze
from labyrinth.environments.maze import FREE, WALL, HEADING_DELTAS, Maze, MazeValidationError, bfs_distances, validate_maze
from labyrinth.environments.observations import (
    FLOOR, PLAIN_WALL, UNKNOWN, NoiseConfig, canonical_signature, local_codes, render_batch, world_view,
)
from labyrinth.environments.simulator import FORWARD, LEFT, RIGHT, LabyrinthEnv, MazeSimulator

SIZES = (9, 15, 21, 31)


# ------------------------------------------------------------------ generation
@pytest.mark.parametrize("gen", GENERATORS)
def test_same_seed_same_maze(gen):
    a = generate_maze(15, gen, 123, landmark_density=0.1)
    b = generate_maze(15, gen, 123, landmark_density=0.1)
    assert np.array_equal(a.grid, b.grid) and np.array_equal(a.decor, b.decor)
    assert a.start == b.start and a.goal == b.goal


@pytest.mark.parametrize("gen", GENERATORS)
def test_different_seeds_differ(gen):
    grids = {generate_maze(15, gen, s).grid.tobytes() for s in range(10)}
    assert len(grids) > 1


@pytest.mark.parametrize("gen", GENERATORS)
@pytest.mark.parametrize("size", SIZES)
def test_many_mazes_valid(gen, size):
    for seed in range(25):
        m = generate_maze(size, gen, seed, landmark_density=0.05)
        validate_maze(m)  # independent graph-search check
        assert m.grid.shape == (size, size)
        dist = bfs_distances(m.grid, m.start)
        assert dist[m.goal] > 0
        assert (dist[m.grid == FREE] >= 0).all()


def test_landmark_density_does_not_change_topology():
    a = generate_maze(15, "dfs", 5, landmark_density=0.0)
    b = generate_maze(15, "dfs", 5, landmark_density=0.2)
    assert np.array_equal(a.grid, b.grid) and b.decor.any() and not a.decor.any()


def test_perfect_vs_loopy_cycle_rank():
    for s in range(10):
        assert analyze_maze(generate_maze(15, "dfs", s))["cycle_rank"] == 0
        assert analyze_maze(generate_maze(15, "prim", s))["cycle_rank"] == 0
        assert analyze_maze(generate_maze(15, "loopy", s, loop_fraction=0.2))["cycle_rank"] > 0


def test_validation_rejects_bad_mazes():
    m = generate_maze(9, "dfs", 0)
    bad = Maze(m.grid.copy(), m.start, m.start, m.decor, "dfs", 0)
    with pytest.raises(MazeValidationError):
        validate_maze(bad)
    g = m.grid.copy()
    g[0, 1] = FREE
    with pytest.raises(MazeValidationError):
        validate_maze(Maze(g, m.start, m.goal, m.decor, "dfs", 0))
    g = np.ones_like(m.grid)
    g[1, 1] = g[1, 3] = FREE  # two disconnected cells
    with pytest.raises(MazeValidationError):
        validate_maze(Maze(g, (1, 1), (1, 3), np.zeros_like(g), "dfs", 0))


def test_difficulty_metrics_on_known_maze():
    g = np.ones((7, 7), dtype=np.uint8)
    g[1, 1:6] = FREE          # corridor of 5 cells
    m = Maze(g, (1, 1), (1, 5), np.zeros_like(g), "manual", 0)
    d = analyze_maze(m)
    assert d["n_free"] == 5 and d["shortest_path"] == 4 and d["dead_ends"] == 2
    assert d["junctions"] == 0 and d["cycle_rank"] == 0 and d["diameter"] == 4
    assert d["corridor_max"] == 4


# ------------------------------------------------------------------ observations
def _corridor_maze():
    g = np.ones((9, 9), dtype=np.uint8)
    g[4, 1:8] = FREE
    g[1:8, 4] = FREE
    return Maze(g, (4, 1), (1, 4), np.zeros_like(g), "manual", 0)


def test_egocentric_forward_is_up():
    m = generate_maze(15, "loopy", 3)
    cells = m.free_cells()
    for r, c in cells[:40]:
        for h in range(4):
            codes = local_codes(m, int(r), int(c), h)
            assert codes.shape == (7, 7) and codes[3, 3] == FLOOR
            dr, dc = HEADING_DELTAS[h]
            ahead = m.grid[r + dr, c + dc]
            assert codes[2, 3] == (FLOOR if ahead == FREE else PLAIN_WALL)
            # turning right means the old right side is now ahead
            dr2, dc2 = HEADING_DELTAS[(h + 1) % 4]
            right = m.grid[r + dr2, c + dc2]
            assert codes[3, 4] == (FLOOR if right == FREE else PLAIN_WALL)


def test_views_at_one_cell_are_rotations():
    m = generate_maze(15, "prim", 1)
    r, c = map(int, m.free_cells()[7])
    sigs = {canonical_signature(local_codes(m, r, c, h)) for h in range(4)}
    assert len(sigs) == 1


def test_walls_occlude():
    m = _corridor_maze()
    v = world_view(m, 4, 4)  # junction centre
    # cells behind the wall at (3,3)/(5,5) diagonals beyond are hidden
    assert v[0, 0] == UNKNOWN and v[6, 6] == UNKNOWN
    # straight corridor cells are visible
    assert v[3, 0] == FLOOR and v[0, 3] == FLOOR


def test_observation_has_no_hidden_information():
    """The observation must be a function of the local visible window only."""
    m = generate_maze(21, "dfs", 2)
    r, c = map(int, m.free_cells()[10])
    base = local_codes(m, r, c, 0)
    g = m.grid.copy()
    # modify the maze far outside the 7x7 window; observation must not change
    far = [(i, j) for i in range(1, 20) for j in range(1, 20) if abs(i - r) > 4 or abs(j - c) > 4]
    for i, j in far:
        g[i, j] = 1 - g[i, j] if (i, j) != m.goal else g[i, j]
    m2 = Maze(g, m.start, m.goal, m.decor, "x", 0)
    assert np.array_equal(base, local_codes(m2, r, c, 0))
    # occluded cells inside the window do not leak either
    v = world_view(m, r, c)
    hidden = v == UNKNOWN
    if hidden.any():
        g3 = m.grid.copy()
        hr, hc = np.argwhere(hidden)[0]
        g3[r - 3 + hr, c - 3 + hc] = 1 - g3[r - 3 + hr, c - 3 + hc]
        assert np.array_equal(v, world_view(Maze(g3, m.start, m.goal, m.decor, "x", 0), r, c))


def test_goal_and_coordinates_not_in_observation():
    env = LabyrinthEnv(size=9)
    obs, info = env.reset(seed=0)
    assert set(obs) == {"image", "prev_action", "moved"}
    assert set(info) == {"t"}


def test_render_shapes_and_noise_determinism():
    m = generate_maze(9, "dfs", 0)
    codes = np.stack([local_codes(m, *m.start, h) for h in range(4)])
    a = render_batch(codes, np.zeros(4, int), NoiseConfig(), np.random.default_rng(1))
    b = render_batch(codes, np.zeros(4, int), NoiseConfig(), np.random.default_rng(1))
    clean = render_batch(codes, np.zeros(4, int), NoiseConfig(), None)
    assert a.shape == (4, 3, 28, 28) and np.array_equal(a, b) and not np.array_equal(a, clean)
    assert 0 <= a.min() and a.max() <= 1


# ------------------------------------------------------------------ simulator / env
def test_movement_and_walls():
    m = _corridor_maze()
    sim = MazeSimulator(m, start_heading=1)  # facing east at (4,1)
    sim.step(FORWARD)
    assert sim.pos == (4, 2)
    sim.step(LEFT)  # facing north; (3,2) is wall
    res = sim.step(FORWARD)
    assert sim.pos == (4, 2) and not res.moved
    sim.step(RIGHT)
    for _ in range(10):  # cannot leave the map: corridor ends at a wall
        sim.step(FORWARD)
    assert sim.pos == (4, 7)


def test_turn_slip_is_unreported():
    m = _corridor_maze()
    sim = MazeSimulator(m, turn_slip_prob=1.0, start_heading=0)
    res = sim.step(LEFT)
    assert res.prev_action == LEFT and sim.heading == 0 and res.true_action_effect == 3


def test_env_api_and_termination():
    from gymnasium.utils.env_checker import check_env

    env = LabyrinthEnv(size=9, max_steps=50)
    check_env(env, skip_render_check=True)
    m = _corridor_maze()
    env = LabyrinthEnv(size=9, max_steps=5)
    env.reset(seed=0, options={"maze": m})
    env.sim.heading = 1
    terminated = truncated = False
    n = 0
    while not (terminated or truncated):
        _, r, terminated, truncated, _ = env.step(FORWARD)
        n += 1
    assert truncated and not terminated and n == 5
    env.reset(seed=0, options={"maze": Maze(m.grid, (4, 1), (4, 3), m.decor, "m", 0)})
    env.sim.heading = 1
    env.step(FORWARD)
    _, r, terminated, truncated, _ = env.step(FORWARD)
    assert terminated and not truncated and r == 1.0


def test_env_reset_reproducible():
    e1, e2 = LabyrinthEnv(size=15), LabyrinthEnv(size=15)
    o1, _ = e1.reset(seed=7)
    o2, _ = e2.reset(seed=7)
    assert np.array_equal(o1["image"], o2["image"])
    assert np.array_equal(e1.sim.maze.grid, e2.sim.maze.grid)
