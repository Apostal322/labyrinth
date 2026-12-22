# Labyrinth-POMDP — environment specification (Phase V)

Code: `labyrinth/pomdp/` (`model.py` sensor and motion models, `env.py` simulator and
Gymnasium wrapper, `generators.py` mazes and exit placement). Constants and candidate
configurations: `configs/phase5_pomdp.yaml`.

The Phase I–IV environments (`MazeSimulator`, `LabyrinthEnv`, `NavEnv`) are unchanged and
remain the legacy benchmark. Labyrinth-POMDP is a separate class.

## 1. What Phase IV leaked

Phase IV's two-frame check recovered every silent turn slip. Four properties made that
possible, and each has a counterpart here:

| Phase IV property | consequence | Labyrinth-POMDP |
|---|---|---|
| the sensor saw 360° around the agent | a turn re-observed the same 49 cells | forward field of view (60°, 90° or 120°) |
| visible cells were reported without error | the correct hypothesis agreed on every shared cell | wall/floor confusion, landmark misses, blank frames |
| a turn either happened or did not | one binary test per turn | a turn can also become a half turn |
| forward moves were exact and reported truthfully | position error could only come from heading error | a move can fail or cover two cells; the report can be wrong |

## 2. Hidden state

The maze (wall grid and landmark types on walls), the agent's cell and heading (four
headings), the exit cell, and the step counter. All of it is hidden from the agent.

## 3. Observation contract

At every step the agent receives exactly these four fields (five with images):

| field | type | content |
|---|---|---|
| `view` | 7×7 `uint8` | egocentric cell codes; the agent is at the centre and faces row 0 |
| `exit_mask` | 7×7 `bool` | true at the exit cell, only in frames where the sensor returned a reading for that cell |
| `prev_action` | `int` | the commanded action that led to this frame (3 at reset) |
| `moved` | `bool` | the *reported* movement flag of a forward command; always false after a turn |
| `image` (optional) | 3×28×28 `float32` | rendering of `view` with a visual theme and pixel noise |

Codes: 0 not sensed, 1 floor, 2 plain wall, 2+k wall with landmark type k (k = 1..3).
Landmark types are shared between many walls; no cell has a unique identity.

Never in an observation: coordinates, heading, the executed motion, slip indicators, the
maze, the exit position before it is sensed, distances, seeds. `privileged()` returns
these to labelling and scoring code.

## 4. Sensor model

1. **Geometry.** A cell can be sensed if it lies within `range` cells (Chebyshev, at most
   3), within `fov_deg`/2 of the heading, and in line of sight. Line of sight uses the
   Phase I table: a ray is blocked by any wall cell it crosses, and a ray through a corner
   is blocked if either adjacent cell is a wall. The agent's own cell is always sensed.

   | field of view | cells that can be sensed (with the agent's own cell) |
   |---|---|
   | 60° | 8 |
   | 90° | 16 |
   | 120° | 18 |
   | 360° (legacy) | 49 |

   On a 7×7 grid the 90° and 120° cones differ by two cells. After a quarter turn the 90°
   cone shares only its diagonal edge with the old one; the 60° cone shares nothing.

   **Flank rule** (`flanks: true`, added by protocol amendment A1). Line of sight alone
   turns the cone into a range finder: a ray that touches a wall corner is blocked, so in
   a one-cell-wide corridor only the cells straight ahead are sensed. Measured on the
   development mazes, a forward view then holds 2.0–2.6 cells besides the agent's own, no
   off-axis cell at all in 56–85% of poses, and the 90° and 120° cones sense exactly the
   same cells. With the flank rule a cell inside the cone and range is also sensed if it
   is 4-adjacent to a floor cell that is sensed by line of sight. The agent sees the walls
   and doorways beside the corridor ahead of it. The rule does not chain, so nothing
   behind a flank cell is revealed, and no cell outside the cone is ever sensed.

2. **Noise**, drawn independently per frame and per cell, in this order:
   * `blackout`: the whole frame is missing (only the agent's own cell is reported);
   * `dropout`: a sensed cell is missing (code 0);
   * wall/floor confusion: the cell's class is swapped with probability
     `flip_near` at distance 1, rising linearly to `flip_far` at distance 3 (a landmark
     wall that is confused is reported as floor);
   * `landmark_miss`: a landmark wall is reported as a plain wall.

   A plain wall is never reported as a landmark. The agent's own cell is never altered.
   Which cells *can* be sensed depends on the true geometry only; noise never reveals a
   cell behind a wall.

3. **Emission probabilities.** For a truly visible cell of class t at distance d, with
   dropout δ, confusion f(d) and landmark miss m:

   | true class | reported 0 | floor | plain wall | same landmark |
   |---|---|---|---|---|
   | floor | δ | (1−δ)(1−f) | (1−δ)f | — |
   | plain wall | δ | (1−δ)f | (1−δ)(1−f) | — |
   | landmark k | δ | (1−δ)f | (1−δ)(1−f)m | (1−δ)(1−f)(1−m) |

   `model.emission` returns this table; a test checks it against 8,000 sampled frames.

## 5. Motion model

| command | executed | probability |
|---|---|---|
| turn left / right | no turn | `turn_under` |
| | quarter turn | 1 − `turn_under` − `turn_over` |
| | half turn | `turn_over` |
| forward, cell ahead is a wall | no move | 1 |
| forward, cell ahead free | no move | `fwd_fail` |
| | two cells (only if the second cell is free) | `fwd_over` |
| | one cell | the rest |

* An overshoot against a wall stops after one cell and is then not an error.
* **Report.** After a forward command the agent receives `moved` = (at least one cell
  moved), inverted with probability `report_flip`. Turns carry no report.
* The executed outcome never appears in an observation. `model.turn_outcomes` and
  `model.forward_outcomes` give the distribution to estimators that are allowed to know
  the motion model; a test checks them against 8,000 sampled steps each.
* Every outcome is a legal pose: the agent never enters a wall and headings stay on the
  four axes.

Motion noise, sensor noise and the report use separate random streams derived from the
episode seed. An episode is reproducible from (maze, configuration, seed).

## 6. Mazes

* Legacy families, unchanged: `dfs`, `prim`, `loopy`, `rooms` (identical pillared rooms).
* New family `tiled`: one random 3×3 block of corridors repeated over the grid, with
  doors between blocks at the same relative position; a random spanning tree of doors
  plus 15% extra. Most local views therefore occur many times. In a 19×19 example its
  fraction of distinct 360° views is below 75% of a `dfs` maze's (tested).
* Landmark density per maze is drawn from {0, 5%, 15%} of the walls that border free space.

## 7. Exit placement

* **Uniform (primary).** The exit is drawn uniformly from the free lattice cells other
  than the start, with its own random stream. It does not depend on the order in which a
  generator creates cells or on distance from the start.
* **Distance band.** The exit is drawn uniformly from cells whose path distance from the
  start, as a fraction of the maximum, lies in a given band. Used for separate
  difficulty-controlled experiments.

The legacy rule (exit in the far half) is not used in Phase V.

## 8. Episodes

Terminated when the agent stands on the exit; truncated after ⌈8 · n_free⌉ actions
(configurable). The localization audits switch termination off and run a fixed number of steps.

## 9. Gymnasium interface

`labyrinth.pomdp.env.make_gym_env(family=..., size=...)` returns a `gymnasium.Env` with
a `Dict` observation space of the four fields above and three discrete actions.
`reset(seed=..., options={"maze": maze})` accepts a prepared maze; otherwise a maze with
a uniformly placed exit is generated. `info` contains only the step counter.

## 10. Default configuration

**C5**, chosen by the gate procedure of the protocol (see
[PHASE_V_RESULTS.md](PHASE_V_RESULTS.md) and `docs/phase5_benchmark_gates.json`):

| | value |
|---|---|
| field of view | 90° forward, flank rule on, range 3 |
| sensor noise | dropout 10%; wall/floor confusion 2% at distance 1 to 6% at distance 3; landmark missed 20%; blank frame 2% |
| turns | not executed 5%; half turn 3% |
| forward moves | fail 5%; two cells 3% |
| movement report | wrong 5% |
| exit | uniform over free lattice cells other than the start |
