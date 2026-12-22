# LABYRINTH Phase IV — design

Protocol and decision rules: [PHASE_IV_PROTOCOL.md](PHASE_IV_PROTOCOL.md).
Constants: `configs/phase4_navigation.yaml`. Code: `labyrinth/navigation/`, `labyrinth/phase4.py`.

This document describes how the navigation system is built. It contains no results.

## 1. System overview

```text
egocentric 7x7 view, exit mask, previous action, moved flag   (all the agent receives)
        |
        v
pose tracking ........ dr | vo | dr + loop-closure relocalization (B6 or A4, optional verification)
        |
        v
belief map ........... metric grid in the agent's own frame: unknown / free / wall, visit and age stamps
        |
        v
frontier candidates .. reachable, unvisited free cells next to unknown space (clustered, at most 16)
        |
        v
frontier selection ... handcrafted rule  or  Neural Spatial Explorer (learned ranker)
        |
        v
BFS planner .......... route through believed-free cells to the chosen frontier, or to the exit once seen
        |
        v
action ............... forward / turn left / turn right
```

Only two boxes are ever learned: the place-recognition/fusion model inside relocalization
(Phases I–III, frozen) and the frontier ranker (Phase IV). Planning stays classical on
purpose: the question is which unexplored region to visit, not how to walk there.

## 2. Environment (`navigation/env.py`)

`NavEnv` wraps the existing maze, observation and motion-noise code.

* `reset()` / `step(action)` return an observation dictionary: `view` (7×7 cell codes with
  occlusion and dropout), `exit_mask` (true only on a visible exit cell), `prev_action`,
  `moved`, and optionally `image`.
* The exit is not encoded in `view`. An agent learns where it is only through `exit_mask`.
* Silent turn slips reuse the Phase II noise model. The reported action is the commanded one.
* `terminated` when the agent stands on the exit; `truncated` at ⌈8 · n_free⌉ actions.
* `privileged()` returns true position, heading, start, exit and slip indicators. It is
  called only by scoring code, by label generation and by `(priv)` reference agents.
* Episodes are deterministic given the maze specification and `env_seed`.

## 3. Belief map (`navigation/belief.py`)

* A grid in the agent's own frame. The agent starts at believed pose (0, 0, heading 0).
* Each observation is rotated by the believed heading and written at the believed position.
  A pose error therefore corrupts the map exactly as it would for a real agent.
* A forward move reported as blocked marks the cell ahead as a wall. If the map said it was
  free, that is counted as a contradiction.
* Memory window `K`: with `memory=K`, cells not observed for K steps revert to unknown;
  `K = 0` keeps only the current view. `None` is a persistent map.
* Frontier: free, never visited, with at least one unknown 4-neighbour. Adjacent frontier
  cells are clustered; the nearest cell of each cluster is the candidate. At most 16
  candidates, ordered by path cost.
* If a persistent map runs out of candidates for 8 consecutive decisions without having
  seen the exit, the map must be wrong: it is cleared and rebuilt from the current view.
  This is the only recovery rule in the agent, and it uses no privileged signal.
* The map is a 321×321 buffer. If the believed position drifts out of it, a fresh map is
  started and the buffer is re-centred on the believed position (added by protocol
  amendment A2 after the frozen test crashed on a 51×51 maze; cells outside the buffer
  read as unknown).

## 4. Pose tracking

| variant | mechanism | cost |
|---|---|---|
| `dr` | integrate reported actions and `moved` | none |
| `vo` | after a commanded turn, compare the new view with the old view and with the old view rotated; if "unchanged" matches more cells than "rotated", the turn is treated as not executed | one 7×7 comparison per turn |
| `dr+B6`, `dr+A4` | `dr`, plus the Phase III mapper run online: each arrival is scored against all earlier frames; an accepted loop closure resets the believed position to the matched node's anchor and the heading to the best of the four view alignments | frozen encoder forward per step, O(t) scoring per arrival |
| `+verify` | a closure is used only if the aligned views agree on ≥ 90% of at least 6 mutually known cells | negligible |

The online mapper (`navigation/online_mapping.py`) reproduces Phase III's offline
`build_map` decisions frame by frame (tested for equality), and the online reliability
estimate equals the batch estimator (tested to 1e-9). Thresholds are Phase III's frozen
calibration; nothing is re-tuned for navigation.

**Known weakness, found while testing.** Verification compares 7×7 views, and most maze
cells are perceptually aliased. Against a scorer that proposes a closure at every step,
verification rejects most proposals and the agent still reaches the exit, but a few
aliased closures pass and displace the believed pose by tens of cells. Verification is a
filter, not a guarantee.

## 5. Exploration policies (`navigation/explore.py`)

Every policy receives the same `Decision` object: belief map, believed pose, candidates and
BFS distances. No privileged quantity is reachable from it.

* `nearest`, `dfs`, `random_frontier`, `utility(w_gain, w_far, w_turn)` are stateless
  functions of the decision.
* `random_walk` uses no map: forward with probability 0.75 when the cell ahead is free,
  otherwise a random turn.

## 6. Neural Spatial Explorer (`navigation/ranker.py`)

**Inputs: 95 features per candidate.**
* 20 scalars: path cost (raw and log), Manhattan distance to the agent, distance of the
  candidate and of the agent from the start (indices 3–5), unknown and free fraction of the
  surrounding 5×5 patch, cluster size, age since discovery, offset ahead/right of the agent,
  turns before the first move, known free cells, step count, number of candidates, position
  within the explored bounding box, cost rank.
* 75 values: the 5×5 patch around the candidate as one-hot unknown/free/wall, rotated into
  the agent's heading.

**Model.** `phi` (95→64→64) encodes each candidate; mean and max over valid candidates give
a set context; `psi` (192→64→1) scores each candidate given its encoding and the context.
Invalid slots receive −∞. 22,721 parameters. The score is invariant to candidate order
except through the explicit cost-rank feature.

**Training targets.**
* *Privileged teacher* (`nse`, memory and feature ablations): for each candidate f, the
  true cost d(agent, f) + d(f, exit) through the real maze. The target distribution is
  softmax(−(cost − min cost) / 2). Costs are labels only; they never enter the input.
* *Information-matched expert* (`nse_im`): one-hot on the choice the strongest handcrafted
  policy makes in the same decision state.

**Procedure.** Round 0 is behaviour cloning on states visited by the teacher/expert.
Each DAgger round rolls out the current student on all training mazes, labels every state
it reaches, appends the data and refits from scratch. Loss: listwise cross-entropy over
valid candidates. Decisions with a single candidate are skipped. Early stopping on
validation loss; the round is selected by closed-loop validation actions per free cell.

**What the student can and cannot learn from the privileged teacher.** It cannot learn the
exit position. It can learn regularities that correlate with the teacher's choice: the
exit lies in the far half of the maze, long unexplored corridors are more promising than
pockets, and detours near the start rarely pay. Held-out top-1 agreement with the teacher,
against what `nearest` would score, measures how much of the target is learnable.

## 7. Memory ablation and its limits

| level in the brief | implemented as | information available |
|---|---|---|
| M0 reactive | `memory = 0` | current 7×7 view only |
| M1 short-term | `memory = 30` | everything observed in the last 30 steps |
| M2 recurrent | not implemented | — |
| M3 explicit spatial memory | persistent belief map | everything observed so far |
| M4 learned spatial memory | persistent map + A4 loop-closure relocalization | M3 plus learned place recognition |

The window changes the map for the planner as well as for the policy. A reactive agent
cannot plan a route back to a remembered frontier. The same windows are therefore also
applied to the handcrafted policies, so that "the system needs a map" can be separated from
"the learned policy uses memory better than a hand rule".

## 8. Evaluation plumbing (`labyrinth/phase4.py`)

* `manifest` builds and hashes the maze sets. `maze_set()` refuses test sets unless
  `LABYRINTH_NAV_TEST=1`.
* `mapping` (Gate A), `baselines`, `train`, `freeze` use training and validation mazes only.
* `test` checks the manifest and config hashes against `frozen.json`, writes each
  (set, noise, method, seed) group only when complete, refuses to run twice, and can
  `--resume` after an interruption without repeating finished groups.
* `report` applies the registered decision rules and writes `analysis.json`, tables and a figure.
* `run` evaluates any policy/mapping pair on any open set and writes a per-episode CSV.
* `scripts/phase4_posthoc.py` holds every post-hoc diagnostic. It refuses to run with
  `LABYRINTH_NAV_TEST=1` and writes only below `experiments/phase4/posthoc/`.
* `replay` renders episodes with four panels: true maze (privileged), current view, belief
  map with frontiers, scores and route, and the decision state. Several agents can be
  shown on the same maze.

Rollouts always run to the full budget of 8 actions per free cell; success at tighter
budgets is read from the recorded action count, so every budget uses the same episodes.

## 9. Tests (`tests/test_phase4_nav.py`, `tests/test_phase4_ml.py`)

Environment and agent (NumPy only): exit visibility and absence of the exit from view
codes, termination and truncation, seed reproducibility, valid actions, coverage and
revisit accounting, frontier definition and reachability, planner behaviour on blocked
routes, contradiction handling, baseline correctness, memory windows, deterministic rollouts.

Learned components: candidate masking and padding invariance, gradients and feature
masking, checkpoint round-trip and evaluation-mode determinism, teacher costs, matched-expert
labels, packed versus padded batches, dataset integrity, test-set guard, manifest
disjointness, online versus offline mapper equality, incremental versus batch reliability,
relocalization with perfect and with adversarial place recognition, and the complete
pipeline on a tiny manifest (Gate A → baselines → BC + DAgger → freeze → single resumable
test → report).

## 10. Design limits known before any result

* The benchmark's exit-placement rule gives every policy a usable prior. A policy that
  wins here has not been shown to win when exits are placed uniformly.
* Label collection uses the true pose. If the Gate A mapping variant localizes poorly, the
  student is trained on cleaner maps than it sees at test time.
* Candidate features describe a 5×5 neighbourhood plus global scalars. The ranker does not
  see the whole map, so it cannot reason about global topology.
* The agent has no notion of pose uncertainty. Uncertainty-aware frontier scoring, the third
  arm of the brief's uncertainty study, is not implemented.
* One episode per maze. Slip realizations are fixed by `env_seed`, so methods are paired on
  the maze and on the noise stream only until their actions diverge.
