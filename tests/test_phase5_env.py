"""Labyrinth-POMDP environment: observation contract, field of view, noise models, generators (NumPy only)."""

import subprocess
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from labyrinth.environments.maze import Maze, bfs_distances
from labyrinth.environments.observations import canonical_signature, local_codes
from labyrinth.environments.simulator import FORWARD, LEFT, RIGHT
from labyrinth.navigation.env import NavEnv
from labyrinth.pomdp.env import OBS_KEYS, PomdpEnv, make_gym_env
from labyrinth.pomdp.generators import exit_candidates, make_maze, place_exit, tiled_maze
from labyrinth.pomdp.model import (RAD, VIEW, MotionConfig, SensorConfig, clean_view, emission, forward_outcomes,
                                   fov_mask, report_prob, sample_view, true_window, turn_outcomes)

CLEAN = SensorConfig(fov_deg=90, range=3, dropout=0.0, flip_near=0.0, flip_far=0.0, landmark_miss=0.0, blackout=0.0)
EXACT = MotionConfig(turn_under=0.0, turn_over=0.0, fwd_fail=0.0, fwd_over=0.0, report_flip=0.0)


def corridor(n: int = 11) -> Maze:
    """A single east-west corridor: start at its west end, exit at its east end."""
    grid = np.ones((n, n), dtype=np.uint8)
    grid[n // 2, 1:n - 1] = 0
    return Maze(grid=grid, start=(n // 2, 1), goal=(n // 2, n - 2), decor=np.zeros_like(grid), generator="test", seed=0)


def facing(env: PomdpEnv, pos, heading) -> PomdpEnv:
    env.pos, env.heading = tuple(pos), int(heading)
    return env


# ----------------------------------------------------------------------------- field of view
@pytest.mark.parametrize("fov,cells", [(60, 8), (90, 16), (120, 18), (360, 49)])
def test_field_of_view_cell_counts(fov, cells):
    m = fov_mask(fov, 3)
    assert m.sum() == cells and m[RAD, RAD]
    if fov < 360:
        assert not m[RAD:, :].sum() > 1          # nothing beside or behind the agent except its own cell


def test_range_limits_the_view():
    assert fov_mask(90, 2).sum() == 1 + 3 + 5 and not fov_mask(90, 2)[0].any()


def test_clean_view_is_the_legacy_view_inside_the_cone_and_nothing_outside():
    maze = make_maze("loopy", 15, 5, 0.15)
    for r, c in np.argwhere(maze.grid == 0)[::7]:
        for h in range(4):
            legacy = local_codes(maze, int(r), int(c), h, VIEW)
            v = clean_view(maze, int(r), int(c), h, CLEAN)
            m = fov_mask(90, 3)
            assert (v[m] == legacy[m]).all() and (v[~m] == 0).all()
            assert (clean_view(maze, int(r), int(c), h, replace(CLEAN, fov_deg=360)) == legacy).all()


def test_walls_occlude_what_lies_behind_them():
    maze = corridor()
    grid = maze.grid.copy()
    grid[5, 4] = 1                                   # block the corridor two cells ahead of (5, 2)
    grid[5, 5] = 0
    v = clean_view(replace(maze, grid=grid), 5, 2, 1, CLEAN)   # heading east
    assert v[RAD - 1, RAD] == 1 and v[RAD - 2, RAD] == 2 and v[RAD - 3, RAD] == 0


def test_flank_rule_shows_corridor_walls_and_doorways_but_nothing_behind_them():
    maze = corridor()
    grid = maze.grid.copy()
    grid[4, 4], grid[3, 4] = 0, 0                       # a side passage north of (5, 4), two cells deep
    m2 = replace(maze, grid=grid)
    flank = replace(CLEAN, flanks=True)
    plain, seen = clean_view(m2, 5, 2, 1, CLEAN), clean_view(m2, 5, 2, 1, flank)      # at (5, 2), heading east
    assert (plain != 0).sum() == 4                      # own cell and three cells straight ahead: a range finder
    # heading east: row index = 3 - cells ahead, column 2 = one cell to the left (north), column 4 = right (south)
    assert seen[RAD - 1, RAD - 1] == 2 and seen[RAD - 1, RAD + 1] == 2      # walls beside the next cell
    assert seen[RAD - 2, RAD - 1] == 1                  # the doorway beside the cell two ahead is seen as floor
    assert seen[RAD - 2, RAD - 2] == 0                  # ... but not the passage behind it
    assert ((plain != 0) <= (seen != 0)).all() and (seen[~fov_mask(90, 3)] == 0).all()
    assert (seen[seen != 0] == true_window(m2, 5, 2, 1)[seen != 0]).all()


def test_legacy_environment_is_unchanged_and_is_the_360_degree_special_case():
    maze = make_maze("dfs", 9, 3, 0.05)
    legacy = NavEnv(maze, turn_slip=0.0, seed=4, dropout=0.0)
    view = legacy.reset()["view"]
    assert (view == local_codes(maze, *legacy.pos, legacy.heading, VIEW)).all()       # omnidirectional, as before
    new = facing(PomdpEnv(maze, replace(CLEAN, fov_deg=360), EXACT, seed=4), legacy.pos, legacy.heading)
    assert (new._obs(3, False)["view"] == view).all()


# ----------------------------------------------------------------------------- observation contract / leakage
def test_observation_contains_only_the_declared_fields():
    env = PomdpEnv(make_maze("prim", 9, 1, 0.1), seed=3)
    obs = env.reset()
    for _ in range(30):
        assert tuple(obs) == OBS_KEYS
        assert obs["view"].shape == (VIEW, VIEW) and obs["view"].dtype == np.uint8
        assert obs["exit_mask"].shape == (VIEW, VIEW) and obs["exit_mask"].dtype == bool
        assert isinstance(obs["prev_action"], int) and isinstance(obs["moved"], bool)
        assert (obs["view"][~fov_mask(env.sensor.fov_deg, env.sensor.range)] == 0).all()
        obs, _, term, trunc, info = env.step(int(np.random.default_rng(0).integers(3)))
        assert set(info) == {"t"}
        if term or trunc:
            break


def test_observations_do_not_depend_on_hidden_state_outside_the_sensed_cells():
    maze = corridor(13)
    far = maze.grid.copy()
    far[2, 2:6] = 0                                  # a second corridor the agent can never see from row 6
    moved_exit = replace(maze, goal=(6, 9))
    for other in (replace(maze, grid=far), moved_exit):
        a, b = PomdpEnv(maze, seed=8), PomdpEnv(other, seed=8)
        oa, ob = a.reset(), b.reset()
        for act in (LEFT, RIGHT, FORWARD, FORWARD, LEFT, FORWARD):
            assert (oa["view"] == ob["view"]).all() and oa["moved"] == ob["moved"]
            oa, ob = a.step(act)[0], b.step(act)[0]


def test_exit_is_visible_only_inside_the_field_of_view():
    maze = corridor()
    env = facing(PomdpEnv(maze, CLEAN, EXACT, seed=0), (5, 7), 1)           # two cells west of the exit, facing it
    obs = env._obs(3, False)
    assert obs["exit_mask"].sum() == 1 and obs["exit_mask"][RAD - 2, RAD]
    assert not facing(env, (5, 7), 3)._obs(3, False)["exit_mask"].any()       # facing away: not seen
    assert not facing(env, (5, 2), 1)._obs(3, False)["exit_mask"].any()       # out of range
    blind = facing(PomdpEnv(maze, replace(CLEAN, dropout=1.0), EXACT, seed=0), (5, 7), 1)
    assert not blind._obs(3, False)["exit_mask"].any()                        # cell not sensed -> exit not sensed


def test_episode_terminates_on_the_exit_and_truncates_at_the_budget():
    maze = corridor()
    env = facing(PomdpEnv(maze, CLEAN, EXACT, seed=0), (5, 8), 1)
    _, reward, term, trunc, _ = env.step(FORWARD)
    assert term and not trunc and reward == 1.0
    env = PomdpEnv(maze, CLEAN, EXACT, seed=0, max_steps=3)
    out = [env.step(LEFT) for _ in range(3)]
    assert out[-1][3] and not out[-1][2] and not out[0][3]


# ----------------------------------------------------------------------------- noise models
def test_trajectories_are_reproducible_and_seed_dependent():
    maze = make_maze("loopy", 15, 2, 0.1)
    acts = np.random.default_rng(1).choice(3, size=200, p=[0.6, 0.2, 0.2])

    def run(seed):
        env = PomdpEnv(maze, seed=seed, terminate_on_exit=False, max_steps=10**6)
        out = [env.reset()["view"].tobytes()]
        for a in acts:
            o = env.step(int(a))[0]
            pv = env.privileged()
            out.append((o["view"].tobytes(), o["moved"], pv.pos, pv.heading, pv.outcome))
        return out

    assert run(7) == run(7) and run(7) != run(8)


def test_sensor_noise_matches_the_documented_emission_model():
    sensor = SensorConfig(fov_deg=360, range=3, dropout=0.1, flip_near=0.05, flip_far=0.15, landmark_miss=0.3, blackout=0.0)
    E = emission(sensor, 3)
    assert np.allclose(E.sum(axis=2), 1.0)
    clean = np.zeros((VIEW, VIEW), dtype=np.uint8)
    clean[RAD, RAD] = 1
    clean[RAD - 1, RAD], clean[RAD - 2, RAD], clean[RAD - 3, RAD] = 1, 2, 4      # floor d=1, wall d=2, landmark d=3
    rng = np.random.default_rng(0)
    n = 8000
    obs = np.stack([sample_view(clean, sensor, rng) for _ in range(n)])
    for (i, d, t) in ((RAD - 1, 1, 1), (RAD - 2, 2, 2), (RAD - 3, 3, 4)):
        freq = np.bincount(obs[:, i, RAD], minlength=6) / n
        assert np.abs(freq - E[d, t]).max() < 0.02, (d, t, freq, E[d, t])
    assert (obs[:, RAD, RAD] == 1).all() and (obs[:, RAD + 1:, :] == 0).all()   # unseen cells stay unseen
    blank = sample_view(clean, replace(sensor, blackout=1.0), rng)
    assert (blank != 0).sum() == 1


def test_motion_outcomes_follow_the_documented_distribution():
    motion = MotionConfig(turn_under=0.1, turn_over=0.06, fwd_fail=0.08, fwd_over=0.05, report_flip=0.1)
    assert abs(sum(p for _, p in turn_outcomes(motion)) - 1) < 1e-12
    for free1, free2 in ((True, True), (True, False), (False, False)):
        assert abs(sum(p for _, p in forward_outcomes(motion, free1, free2)) - 1) < 1e-12
    assert forward_outcomes(motion, False, True)[0] == (0, 1.0)
    assert forward_outcomes(motion, True, False)[2] == (2, 0.0)
    env = PomdpEnv(corridor(13), CLEAN, motion, seed=5, terminate_on_exit=False, max_steps=10**7)
    n = 8000
    turns = np.zeros(3)
    for _ in range(n):
        h = env.heading
        env.step(RIGHT)
        turns[(env.heading - h) % 4] += 1
    assert np.abs(turns / n - [p for _, p in turn_outcomes(motion)]).max() < 0.015
    moves, wrong = np.zeros(3), 0
    for _ in range(n):
        facing(env, (6, 3), 1)
        obs = env.step(FORWARD)[0]
        k = env.pos[1] - 3
        moves[k] += 1
        wrong += obs["moved"] != (k >= 1)
    assert np.abs(moves / n - [p for _, p in forward_outcomes(motion, True, True)]).max() < 0.015
    assert abs(wrong / n - motion.report_flip) < 0.015
    assert report_prob(motion, 0, False) == 0.9 and report_prob(motion, 2, False) == 0.1


def test_forced_motion_errors_stay_geometrically_consistent():
    maze = corridor()
    over = facing(PomdpEnv(maze, CLEAN, replace(EXACT, fwd_over=1.0), seed=0, terminate_on_exit=False), (5, 7), 1)
    over.step(FORWARD)
    assert over.pos == (5, 9) and over.privileged().outcome == 2 and over.privileged().slipped
    over.step(FORWARD)                                         # wall ahead: nothing moves
    assert over.pos == (5, 9) and over.privileged().outcome == 0 and not over.privileged().slipped
    facing(over, (5, 8), 1).step(FORWARD)                      # second cell is a wall: one cell only
    assert over.pos == (5, 9) and over.privileged().outcome == 1 and not over.privileged().slipped
    stuck = facing(PomdpEnv(maze, CLEAN, replace(EXACT, fwd_fail=1.0), seed=0), (5, 3), 1)
    assert not stuck.step(FORWARD)[0]["moved"] and stuck.pos == (5, 3) and stuck.privileged().slipped
    spin = facing(PomdpEnv(maze, CLEAN, replace(EXACT, turn_over=1.0), seed=0), (5, 3), 1)
    spin.step(LEFT)
    assert spin.heading == 3 and spin.privileged().outcome == 2


def test_the_report_is_separate_from_what_really_happened():
    env = facing(PomdpEnv(corridor(), CLEAN, replace(EXACT, report_flip=1.0), seed=0), (5, 3), 1)
    obs = env.step(FORWARD)[0]
    assert env.pos == (5, 4) and obs["moved"] is False          # moved, reported as not moved
    assert "outcome" not in obs and "slipped" not in obs
    assert env.step(LEFT)[0]["moved"] is False                  # turns carry no movement report


# ----------------------------------------------------------------------------- generators and exit placement
def test_tiled_maze_is_valid_deterministic_and_repeats_views():
    a, b = tiled_maze(19, 4, landmark_density=0.0), tiled_maze(19, 4, landmark_density=0.0)
    assert (a.grid == b.grid).all() and a.start == b.start and (tiled_maze(19, 5).grid != a.grid).any()
    assert (bfs_distances(a.grid, a.start)[a.grid == 0] >= 0).all()

    def unique_fraction(maze):
        sigs = {canonical_signature(local_codes(maze, int(r), int(c), 0, VIEW)) for r, c in np.argwhere(maze.grid == 0)}
        return len(sigs) / int((maze.grid == 0).sum())

    assert unique_fraction(a) < 0.75 * unique_fraction(make_maze("dfs", 19, 4, 0.0))
    for size in (13, 15, 21, 31):
        tiled_maze(size, size)                                   # sizes that do not divide into whole blocks still validate


def test_uniform_exit_placement_is_uniform_and_independent_of_the_generator():
    maze = make_maze("prim", 9, 11, 0.0)
    cands = exit_candidates(maze)
    assert tuple(maze.start) not in cands and all(maze.grid[p] == 0 and p[0] % 2 == 1 and p[1] % 2 == 1 for p in cands)
    assert len(cands) == int((maze.grid[1::2, 1::2] == 0).sum()) - 1
    goals = [place_exit(maze, s).goal for s in range(3000)]
    counts = np.array([goals.count(p) for p in cands])
    expected = 3000 / len(cands)
    assert ((counts - expected) ** 2 / expected).sum() < 2.0 * len(cands)      # loose chi-square bound
    assert place_exit(maze, 5).goal == place_exit(maze, 5).goal and maze.goal == make_maze("prim", 9, 11, 0.0).goal
    dist = bfs_distances(maze.grid, maze.start)
    near = [place_exit(maze, s, "distance_band", (0.0, 0.3)).goal for s in range(50)]
    assert all(dist[g] / dist.max() <= 0.3 for g in near)


def test_gym_wrapper_follows_the_gymnasium_api():
    env = make_gym_env(family="tiled", size=13)
    obs, info = env.reset(seed=3)
    assert env.observation_space.contains(obs) and info == {"t": 0}
    for _ in range(20):
        obs, reward, term, trunc, info = env.step(env.action_space.sample())
        assert env.observation_space.contains(obs) and isinstance(reward, float)
    obs2, _ = make_gym_env(family="tiled", size=13).reset(seed=3)
    assert (obs2["view"] == env.reset(seed=3)[0]["view"]).all()


# ----------------------------------------------------------------------------- byte-exact frozen files
def test_hash_checked_files_are_stored_without_line_ending_conversion():
    attrs = Path(".gitattributes").read_text(encoding="utf-8")
    pinned = [ln.split()[0] for ln in attrs.splitlines() if ln.strip() and not ln.startswith("#") and "-text" in ln]
    assert "configs/phase5_pomdp.yaml" in pinned and "configs/phase4_navigation.yaml" in pinned
    assert b"\r" not in Path("configs/phase5_pomdp.yaml").read_bytes()
    for path in pinned:
        assert Path(path).exists(), path
        try:
            eol = subprocess.run(["git", "ls-files", "--eol", path], capture_output=True, text=True, timeout=20).stdout
        except (OSError, subprocess.SubprocessError):
            pytest.skip("git not available")
        if eol.strip():                                          # tracked: index and working tree must agree, attribute -text
            index, work, attr = eol.split()[:3]
            assert index.split("/")[1] == work.split("/")[1] and attr == "attr/-text", eol
