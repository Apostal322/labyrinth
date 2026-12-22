# LABYRINTH Phase V — design

Protocol: [PHASE_V_PROTOCOL.md](PHASE_V_PROTOCOL.md). Environment:
[PHASE_V_ENVIRONMENT.md](PHASE_V_ENVIRONMENT.md). This document describes what is built.
It contains no results, and it covers only what exists: the benchmark-validation stage,
the benchmark suite and datasets, and the first model's code. No model has been trained.

## 1. Stage structure

```text
V.0 audit                -> done
V.1 benchmark spec       -> PHASE_V_ENVIRONMENT.md, protocol part 1 (gates fixed before measurement)
V.2 environment          -> labyrinth/pomdp/{model,env,generators}.py
V.3 benchmark validation -> labyrinth/pomdp/estimators.py, labyrinth/phase5.py (audit, gates)
V.4 data                 -> labyrinth/pomdp/data.py (manifest, guard, datasets); protocol part 2
V.6 first model          -> labyrinth/pomdp/nbn.py (code and profiling only; training needs approval)
V.7 and later            -> not started
```

## 2. Estimators (`labyrinth/pomdp/estimators.py`)

All estimators implement `reset(obs)` and `step(action, obs)`. Those that do not know the
map track a pose in the agent's own frame (start at the origin, heading 0); scoring code
converts with the true start pose.

### 2.1 `DeadReckoning` (B1)
Applies every commanded turn as a quarter turn and every reported move as one cell.

### 2.2 `LegacyViewCheck`
Phase IV's check, unchanged: after a turn, count the cells (hidden ones included) on
which the new view equals the old view and the old view rotated; more "equal" than
"rotated" means the turn did not happen. It assumes an omnidirectional view. With a
forward cone, two views of different directions share all their blind cells, so it
classifies real turns as slips. It is kept as a historical reference, not as a baseline.

### 2.3 `TwoFrame` (B2)
The principled version of the same idea: the maximum-a-posteriori outcome of the last
command given the previous view, the current view, the command and the report.
* For each possible outcome (turn: 0, 1 or 2 quarter turns; forward: 0, 1 or 2 cells) the
  previous view is re-indexed into the current egocentric frame.
* Each cell observed in both frames contributes log P(a, b) / (P(a) P(b)), where the true
  class of the cell is summed out under the known emission model and a class prior.
  Matching codes raise an outcome's score, mismatches lower it, and mismatching landmark
  types almost exclude it.
* The motion prior and the report likelihood are added. For forward commands the prior
  uses the previous view's reading of the two cells ahead.
* Outcomes whose frames share no observed cell get no visual evidence. This is the
  estimator's real limit, not a handicap: two frames from a forward sensor contain
  nothing about the difference between a quarter turn and a half turn.

### 2.4 `BeamSlam` (B3)
Multi-hypothesis tracking without the true map. It knows the sensor and motion
parameters, as `TwoFrame` does.
* A hypothesis is a pose plus its own map: a wall log-odds grid and a landmark grid, built
  from the views that hypothesis has explained.
* Each step every hypothesis branches into the three outcomes. A branch's weight is the
  parent's weight × motion prior (using the parent's map for "is the cell ahead free") ×
  report likelihood × the probability of the new view under the parent's map at the
  branch's pose.
* Unknown map cells predict wall or floor with probability ½, so a view of unexplored
  space is uninformative, and a view of explored space discriminates between branches.
  This is how memory resolves a quarter turn from a half turn.
* The best 48 distinct poses survive; survivors write the new view into their maps.
* Output: the best hypothesis's pose, and its normalised weight as an uncalibrated confidence.
* Limits: it does not model which cells should be visible (occlusion under an uncertain
  map); hypotheses with the same pose are merged by keeping the heavier; the map is a
  fixed 81×81 buffer.

### 2.5 `MapFilter` (references)
An exact discrete Bayes filter over (cell, heading) on the **true** maze, started at the
true start pose, with the exact transition and emission models, including the fact that
a cell hidden from a hypothesised pose must be reported as not sensed.
* `map_filter`: uses the views. It is the best possible use of the observation history
  when the map is known, and therefore an upper bound for any estimator without the map.
* `motion_filter`: the same without views (transition model and reports only). It
  measures how far motion information alone goes.
* Neither can run in an unseen maze. They classify trajectories as recoverable or not.

## 3. Audit (`labyrinth/phase5.py`)

* `audit --config Ck` runs every estimator online on the same development trajectories
  (privileged shortest-path walks with look-around turns) and writes per-trajectory and
  per-error-event tables.
* `gates` applies the thresholds (as amended by A1; the gates as first registered are
  reported next to them) and selects the default configuration.
* Place consistency (`pair_consistency`): over all pairs of steps at least 10 apart, same
  true cell against same estimated cell. It scores the internal consistency of an
  estimate in whatever frame the estimator uses, which is what a map-less agent can offer.
* JSON written for the repository uses LF line endings on every platform, and the
  configuration file is pinned in `.gitattributes`, so recorded hashes survive a checkout.

## 4. Tests

`tests/test_phase5_env.py`: field-of-view geometry, occlusion, observation contract,
independence from unseen state and from the exit position, exit visibility, termination,
reproducibility, emission and transition statistics, forced motion errors, report
separation, the tiled generator, uniform exit placement, the Gymnasium wrapper, and
byte-exact storage of hash-checked files.

`tests/test_phase5_estimators.py`: exactness without noise, filter normalisation and
stability, the true state is never excluded, reproduction of the Phase IV shortcut under
the legacy sensor, the two-frame limit under a forward view, frame conversion, audit
bookkeeping, development-maze seeds, validity of the candidate configurations, and the
frame-independence of the place-consistency measure. The flank rule has its own test in
the environment file (walls and doorways beside the corridor are sensed, nothing behind them).

## 5. LABYRINTH-Bench v2 (`labyrinth/pomdp/data.py`)

* `configs/phase5_benchmark.yaml` names the sets, their seed streams, families, sizes,
  trajectory lengths and conditions. `phase5 manifest` turns it into
  `docs/phase5_manifest.json`: every maze (family, size, seed, landmark density,
  fingerprint, exit seed) and every trajectory (environment seed, look-around rate).
* **Fingerprint.** SHA-1 of the smallest byte string among the eight rotations and
  reflections of the wall grid. A candidate maze whose fingerprint has been seen is
  skipped and the next seed is tried. "Seen" covers all Phase V sets, the development
  audit mazes, the Phase IV manifest, the Phase III protected manifest and the Phase I–III
  datasets on disk.
* **Guard.** `maze_set(name)` refuses protected sets unless `LABYRINTH_V5_PROTECTED=1`.
  `build_set` refuses them always: protected trajectories are generated only inside the
  final evaluation, so no file with protected observations exists before it.
* **Conditions.** A set's sensor and motion parameters are C5 plus the overrides of its
  condition (`nominal`, `motion_heavy`, `sense_heavy`).
* **Dataset layout.** `obs.npz` holds what an agent sees (`view`, `prev_action`, `moved`,
  `exit_seen`, plus trajectory and step indices). `labels.npz` holds the privileged
  targets (`outcome`, `nominal`, `pos`, `heading`). A model input pipeline can load the
  first file alone (`load_set(..., labels=False)`). `dataset.json` records the config,
  manifest and git hashes.
* **Byte stability.** The benchmark config and the manifest are written with LF and
  pinned `-text` in `.gitattributes`; a test checks both.

## 6. Neural Belief Navigator, localization form (`labyrinth/pomdp/nbn.py`)

The name is a project identifier. The model is a small recurrent classifier.

```text
view codes (7x7, one-hot, 6 channels) -> conv 3x3 (32) -> conv 3x3 (32) -> linear (64)
commanded action -> embedding (8)        reported movement flag -> embedding (4)
                        concatenate (76)
                              |
                 GRU (128) over the episode            [mode "gru"]
        or  MLP on frames t-1 and t                    [mode "two_frame"]
                              |
        3 logits: what the last command actually did (0, 1 or 2 quarter turns / cells)
```

* **Target.** The executed motion of the command that produced each frame, from the
  simulator. Cross-entropy; the reset frame is ignored.
* **Why this target.** It is the quantity the classical two-frame estimator computes and
  half of whose errors need longer history. It yields a pose track by integration
  (`nbn_track`) and a motion posterior that a multi-hypothesis mapper can use in place of
  its motion prior (`nbn_beam`).
* **History variants.** `forward_window(k)` restarts the GRU on the last k frames for
  every step, so the same weights can be evaluated or trained with bounded history. With
  k at least the episode length it equals the plain GRU (tested).
* **What it does not have.** No explicit map, no pose output, no loss on revisits. Whether
  a GRU state can stand in for a map is the question, not an assumption.
* Tests: output shapes, finite non-zero gradients, the reset frame is excluded from the
  loss, each mode depends on exactly the frames it is meant to see, checkpoint round trip,
  and a decreasing loss on real trajectories.
