# LABYRINTH Phase V — protocol

Part 1 (this file, sections 1–6) registers the **benchmark-validation stage**. It was
written on 2026-11-11 on branch `phase5-pomdp`, before the new environment existed and
before any measurement in it. Part 2 (hypotheses H1–H6, protected manifests, sample size)
is registered in section 7 after the benchmark has passed its gates and before any neural
model is trained. Changes after registration go to the amendment log at the end.

Environment specification: [PHASE_V_ENVIRONMENT.md](PHASE_V_ENVIRONMENT.md).
Constants: `configs/phase5_pomdp.yaml`.

## 1. Question for this stage

Phase IV found that comparing two consecutive views recovers every silent turn slip, so
learned localization had nothing to add. Before any model is trained, this stage must
show that a new environment, Labyrinth-POMDP, is

* not solvable by short-term view matching,
* not hopeless either: longer observation histories carry usable information,
* served by a competent classical estimator that a learned model can be compared with.

No neural network is trained in this stage.

## 2. Data

Development mazes only (`dev` in the config): five generator families (`dfs`, `prim`,
`loopy`, `rooms`, and the new repeated-block family `tiled`), 12 mazes each, new seed
stream (offset 50). One 300-step trajectory per maze from a fixed privileged behaviour
policy (shortest-path walks between random cells with occasional look-around turns), so
every estimator is scored on the same trajectories. Exit placement plays no role here.

No Phase III or Phase IV protected or test maze is used. No protected Phase V set exists yet.

## 3. Estimators and their information

| name | knows | does not know |
|---|---|---|
| `dead_reckoning` (B1) | commanded actions, movement reports | everything else |
| `two_frame` (B2) | + the previous and the current view; sensor and motion parameters | the map, older views |
| `legacy_view_check` | Phase IV's count-based turn check, unchanged (turns only) | — |
| `beam_slam` (B3) | + all earlier views, through its own map hypotheses; sensor and motion parameters | the true map, sampled errors |
| `motion_filter` (Oracle B) | the true map and the transition model; reports; no views | sampled errors |
| `map_filter` (Oracle B+C) | the true map, transition and observation models; all views | sampled errors |
| `true_pose` (Oracle A) | the hidden state | — |

`two_frame` is a maximum-a-posteriori estimate of the last motion outcome from two views
under the known sensor model. It is not weakened in any way; where two views share no
cells it falls back on the motion prior. `map_filter` is an exact discrete Bayes filter.
Both filters with the true map are references for what the observations contain. They
are not baselines for an agent in an unseen maze.

## 4. Measures

Per step, in the true frame: exact pose (cell and heading), position error. Per
trajectory: fraction of steps with the exact pose; **lost** = position error ≥ 2 cells at
any time. Per motion-error event (the executed motion differed from the commanded one):
* *detected by two frames*: `two_frame`'s outcome estimate at that step is the true outcome;
* *recovered with history*: not detected, and `beam_slam` has the exact pose at some step
  within the next 20;
* *recoverable in principle*: not detected, and `map_filter` has the exact pose at some
  step within the next 20;
* *unresolved*: none of the above.

Comparisons are paired by maze; intervals are 95% maze bootstraps (2000 resamples).

## 5. Candidate configurations

Fixed list, evaluated in this order. `C0` is a control that reproduces the Phase IV
sensor and noise and is expected to fail gate B. The benchmark default is the **first of
C1–C4 that passes gates B, C, D and E**. If none passes, the stage stops with a diagnosis.

| id | field of view | motion noise | sensor noise |
|---|---|---|---|
| C0 (control) | 360° | turn not executed 5% | dropout 5% |
| C1 | 120° | turn: not executed 5%, double 3%; forward: fails 5%, two cells 3%; report flipped 5% | dropout 10%, wall/floor flip 2% near to 6% far, landmark missed 20%, blank frame 2% |
| C2 | 90° | as C1 | as C1 |
| C3 | 90° | turn 8% / 5%; forward 8% / 5%; report flipped 10% | dropout 10%, flip 3% to 10%, landmark missed 20%, blank frame 2% |
| C4 | 60° | as C1 | as C1 |

## 6. Gates (thresholds fixed now)

| gate | passes if |
|---|---|
| A — observation validity | automated tests show that observations contain only the declared fields, depend only on cells inside the field of view and line of sight, and never on coordinates, heading, exit position or sampled errors |
| B — no trivial shortcut | `two_frame` identifies at most 80% of motion-error events overall and at most 90% in every maze family, **and** tracking with it is lost in at least 30% of trajectories |
| C — history is informative | `map_filter` − `motion_filter` in exact-pose steps ≥ +0.15 with the interval above 0, **and** the better of `beam_slam` and `map_filter` exceeds `two_frame` by ≥ +0.10 with the interval above 0 |
| D — classical baseline is competent | `beam_slam` beats both `dead_reckoning` and `two_frame` in exact-pose steps with intervals above 0, and is lost less often than `two_frame` |
| D′ — headroom (reported, decides whether a learned model is worth training) | `map_filter` − `beam_slam` in exact-pose steps ≥ 0.05, or `beam_slam` is lost in ≥ 10% of trajectories |
| E — recoverable, not trivial | `map_filter` has the exact pose in 70%–98% of steps; at least 60% of error events are detected or recoverable in principle; each of the classes *detected*, *recoverable in principle but not detected*, and *unresolved* holds at least 5% of error events |
| F — feasible | simulator ≥ 2,000 steps/s; `beam_slam` ≥ 100 steps/s; one configuration audited in under 2 minutes and under 1 GB of memory |

Consequences fixed in advance:
* C0 passing gate B would mean the gate has no teeth; the gate would be redesigned before use.
* If D′ fails for the chosen default (the classical estimator is already at the ceiling),
  that is reported as a finding and the next candidate is examined before any training.
* Thresholds are not changed after the first measurement. A gate that turns out to be
  badly posed is reported as such in the results and amended in the log below.

## 7. Part 2 — hypotheses and confirmation plan

Registered 2026-11-11, after the user accepted amendment A1 and configuration C5, and
before any manifest, dataset or neural model existed. Constants:
`configs/phase5_benchmark.yaml`. Training hyper-parameters and the compute budget are
registered separately (section 7.8) after a profiling run and before the first training run.

### 7.1 Question

In C5, half of all motion errors cannot be identified from two frames, and a map-less
classical estimator (`beam_slam`) recovers part of the rest. Can a trained recurrent model
do better than that estimator from the same observations?

### 7.2 Data

| set | mazes | trajectories | steps | families and sizes | condition | role |
|---|---|---|---|---|---|---|
| `train` | 1,200 | 2 per maze | 300 | dfs, prim, loopy; 15, 21 | C5 | training |
| `val` | 150 | 2 per maze | 300 | same | C5 | every selection |
| `val_long` | 30 | 1 | 1,500 | same | C5 | long-horizon selection and checks |
| `pt_id` | 600 | 1 | 300 | same | C5 | protected, primary |
| `pt_struct` | 200 | 1 | 300 | rooms 15, 21; tiled 13, 19 | C5 | protected, unseen structure |
| `pt_large` | 200 | 1 | 600 | dfs, prim, loopy; 31 | C5 | protected, unseen size |
| `pt_long` | 200 | 1 | 1,500 | dfs, prim, loopy; 15, 21 | C5 | protected, five times the training length |
| `pt_motion` | 200 | 1 | 300 | dfs, prim, loopy; 15, 21 | heavier motion noise | protected, unseen motion noise |
| `pt_sense` | 200 | 1 | 300 | dfs, prim, loopy; 15, 21 | heavier sensor noise | protected, unseen sensing conditions |

* Splits are by maze. Every maze has a fingerprint that is invariant under the eight grid
  symmetries; no fingerprint occurs twice across the Phase V sets, the development audit
  mazes and the mazes of Phases I–IV.
* Each set has its own seed stream (offsets 51–53 and 60–65; the audit used 50).
* Trajectories come from the privileged behaviour policy of part 1, with a look-around
  rate of 5%, 15% or 30% drawn per trajectory. Exits are placed uniformly.
* `docs/phase5_manifest.json` lists every maze and trajectory seed and is hashed.
  Protected sets can be loaded only with `LABYRINTH_V5_PROTECTED=1`. Their trajectories
  are generated for the first time by the final evaluation.
* Phase III and Phase IV test sets are not used.

**Sample size.** From the development audit (60 mazes, C5) the per-maze standard
deviation of a paired difference in place-consistency F1 is 0.22–0.27 (`beam_slam` against
`two_frame`, `map_filter` and `dead_reckoning`). Planning value: 0.30.

| mazes | 95% half-width | difference detectable with 80% power |
|---|---|---|
| 200 | 0.042 | 0.059 |
| 600 | 0.024 | 0.034 |

For a later navigation comparison, Phase IV's per-maze standard deviation of a paired
success difference was about 0.39, which gives a half-width of 0.031 at 600 mazes.
`pt_id` therefore has 600 mazes and the other protected sets 200. These sizes are frozen
in the config and are not reduced after results are seen. The unit of analysis is the
maze; steps and pairs within a trajectory are never treated as independent.

### 7.3 Systems

| name | what it is | knows |
|---|---|---|
| `dead_reckoning`, `two_frame`, `beam_slam` | as in part 1 | C5's sensor and motion parameters (the last two) |
| `nbn_2f` | learned two-frame model: a network that sees the previous and the current frame, the command and the report, and classifies the executed motion | what it learned from `train` |
| `nbn` | Neural Belief Navigator, localization form: the same encoder followed by a GRU over the whole episode; classifies the executed motion of every step | what it learned from `train` |
| `nbn_k8`, `nbn_k30` | the GRU restricted to the last 8 or 30 frames | — |
| `nbn_track` | dead reckoning with `nbn`'s most probable motion at every step | — |
| `nbn_beam` | `beam_slam` whose motion prior is replaced by `nbn`'s motion posterior, raised to a power α ∈ {0.5, 1} chosen on `val`; map hypotheses, view likelihood and beam are unchanged | C5's sensor parameters, as `beam_slam` |
| `map_filter` | exact filter on the true map | reference only |

* Inputs of every learned model: the 7×7 view codes, the commanded action and the reported
  movement flag. Nothing else. Labels (the executed motion) come from the simulator and
  are used as training targets only.
* Input form: one-hot cell codes, not rendered images. The image is a rendering of the
  same codes, and this machine cannot hold or render a million frames quickly. Texture
  and colour shift are therefore **not** tested in this round; "visual OOD" is tested as
  a shift in sensing conditions (`pt_sense`).
* Under `pt_motion` and `pt_sense` the classical estimators keep C5's parameters, as the
  learned models keep C5's training distribution. Results with the true parameters are
  reported next to them as a reference.

### 7.4 Measures

* **Primary: place-consistency F1** per trajectory (part 1, amendment A1).
* Identification of the executed motion: accuracy on motion-error events and false-alarm
  rate on error-free steps; the same restricted to events that `two_frame` misses.
* Catastrophic trajectories: place-consistency F1 below 0.30.
* Calibration of the motion posterior: expected calibration error (15 bins) and
  reliability table.
* Cost: parameters, frames of history available, steps per second.

All comparisons are paired by maze, learned models averaged over 3 seeds per maze, 95%
bootstrap over mazes (2000 resamples).

### 7.5 Hypotheses

**H1 (primary). A trained neural belief-state model localizes better than the strongest
information-matched classical estimator.**
* System: the *final neural system*, which is `nbn_track` or `nbn_beam`, whichever has the
  higher mean place-consistency F1 on `val`.
* Baseline: `beam_slam`. Set: `pt_id`. Measure: place-consistency F1.
* Supported if the interval of (final − `beam_slam`) lies above 0. Negative if it lies
  below 0. Otherwise inconclusive.
* Safety clause: the share of catastrophic trajectories must not be higher by more than
  0.02; otherwise the verdict is "trade-off", not "supported".
* The navigation half of the brief's H1 is registered as H1-nav in 7.6.

| | claim | comparison | set | supported if |
|---|---|---|---|---|
| H2 | long-term recurrent memory improves localization | `nbn_track` − tracking with `nbn_2f`, place-consistency F1 | `pt_id` and `pt_long` | both intervals above 0 |
| H3 | a learned component improves map reconstruction under uncertain motion | `nbn_beam` − `beam_slam`, place-consistency F1 | `pt_id` | interval above 0 (identical to H1 if `nbn_beam` is the final system) |
| H4 | keeping uncertainty avoids catastrophic failures | `nbn_beam` − `nbn_track`: share of catastrophic trajectories | `pt_id` and `pt_long` | interval below 0 on both, and place-consistency F1 not lower on either |
| H5 | training on varied structures generalizes better to unseen structures | `nbn_track` trained on `mix800` − trained on `dfs800` (equal numbers of trajectories), place-consistency F1 | `pt_struct` | interval above 0 |
| H6 | the learned system scales better than Phase IV's NSE to larger mazes | see 7.6 | — | not testable in this round |

Registered secondary analyses, reported with intervals and labelled secondary:
* the history ladder `nbn_2f`, `nbn_k8`, `nbn_k30`, `nbn` on motion identification and on
  tracking, with the cost of each;
* history controls for `nbn` on `val_long`: frames before the previous one shuffled in
  time, and history cut at a random earlier point; a model that uses long-term memory
  must lose accuracy on events that need it;
* `nbn_2f` against the classical `two_frame` (is the learned two-frame model at least as
  good as the hand-derived one?);
* H1 on `pt_struct`, `pt_large`, `pt_long`, `pt_motion`, `pt_sense`;
* calibration of `nbn` and of `beam_slam`'s confidence;
* the gap of every system to `map_filter`.

### 7.6 Registered but not executable yet

* **H1-nav.** With the same nearest-frontier exploration policy, localization by the final
  neural system finds the exit within a fixed budget more often than localization by
  `beam_slam`. This needs a navigation agent that maps from noisy views and a budget
  chosen on validation. Neither exists. Their definitions will be registered by amendment
  before any navigation run; no protected navigation episode is run before that.
* **H6** needs H1-nav's agent and a compatibility setting for the Phase IV policy.

### 7.7 Selection rules (training and validation data only)

1. Checkpoint per run: lowest validation loss.
2. α for `nbn_beam`: higher mean place-consistency F1 on `val` (model seed 0).
3. Final neural system: `nbn_track` or `nbn_beam`, higher mean place-consistency F1 on
   `val`, averaged over seeds.
4. Freeze: checkpoints, α, final system, config and manifest hashes, git revision in
   `experiments/phase5/frozen.json`. Then one protected evaluation, resumable, never repeated.

### 7.8 Training budget

Registered 2026-11-11 after the profiling run and before any training run.
Hyper-parameters: `configs/phase5_training.yaml` (hashed into the freeze file).

Profiling (five optimisation steps per variant on training batches; no weights kept; no
validation data touched): the recurrent model has 190,955 parameters and needs 8.4 s per
epoch on the GTX 1050 Ti (66 s on the CPU); the two-frame model 131,435 parameters and
7.0 s; the 30-frame window model 20.5 s. Peak memory: 2.1 GB process RAM, 0.9 GB VRAM.

| run | model | data | seeds | worst case at 60 epochs |
|---|---|---|---|---|
| `nbn` | GRU, whole history | `train` | 0, 1, 2 | 33 min |
| `nbn_2f` | two frames | `train` | 0, 1, 2 | 27 min |
| `nbn_mix800` | GRU | 800 trajectories, three families | 0, 1, 2 | 15 min |
| `nbn_dfs800` | GRU | 800 trajectories, dfs only | 0, 1, 2 | 15 min |
| `nbn_k30` | GRU, last 30 frames | `train` | 0 | 24 min |
| `nbn_k8` | GRU, last 8 frames | `train` | 0 | 12 min |

* Adam, learning rate 0.001 halved after 3 epochs without validation improvement, early
  stopping after 8, at most 60 epochs, batches of 16 trajectories, gradient clipping at 1.
* Runs execute in this order under one wall-clock limit of **120 minutes**. The worst case
  without early stopping is 126 minutes. A run that the limit interrupts can be resumed
  only through a logged amendment; otherwise it and all later runs are reported as unexecuted.
* The window models have one seed each. The history ladder is therefore descriptive
  between rungs, and H2 rests on `nbn` and `nbn_2f` (three seeds each) as registered.
* GPU training is not bit-reproducible across runs; CPU training is (tested, including resume).

### 7.9 Disclosures

* The benchmark passed its gates only after amendment A1, whose thresholds I chose after
  the first audit.
* `beam_slam` is the strongest map-less classical estimator implemented here. It ignores
  occlusion and keeps 48 hypotheses. A neural win over it is not a win over every
  possible classical method.
* All trajectories come from a privileged walking policy. A navigating agent will visit
  different states.
* `nbn_beam` uses a learned component inside a classical estimator. If it is the final
  system, H1 shows that learning helps the classical method, not that it replaces it.

## Amendment log

### A1 — first audit failed gates D and E; metric and sensor corrected (2026-11-11)

**Registered result** (kept in `docs/phase5_benchmark_gates_registered.json`): no default
configuration. The control C0 failed gate B as intended (two frames identify 99.0% of
errors). C1–C4 passed B, C, D′ and F and failed D and E.

**Diagnosis**, from the first audit and one geometry count, before anything below was measured:

1. *Gate D measured the wrong thing.* "Lost" and "exact pose" are defined in the true
   frame. With translation noise a map-less estimator cannot recover that frame: a failed
   step in a corridor seen for the first time produces a map that is one cell shorter and
   entirely self-consistent. `beam_slam` beat `dead_reckoning` and `two_frame` in exact
   pose (+0.11, intervals above 0) but, like them, was "lost" in every trajectory, so the
   clause "lost less often" could not be met by any map-less method.
2. *One clause of gate E was badly posed.* It required at least 5% of error events to stay
   unresolved by the true-map filter. That share is 0.1–0.2%: with the map known, almost
   every error is resolved within 20 steps. Ambiguity in this benchmark comes from not
   knowing the map, which that clause cannot see.
3. *The forward sensor is nearly one-dimensional.* C1 (120°), C2 (90°) and C4 (60°) gave
   almost identical numbers. The line-of-sight rule blocks any ray that touches a wall
   corner, so in one-cell-wide corridors the agent sees only the cells straight ahead: on
   average 2.2 cells per frame, and no off-axis cell at all in 65–70% of frames (90° and
   120° sense exactly the same cells in every development maze). The agent cannot even
   see the walls of the corridor it looks along, or a doorway beside the next cell. That
   is a range finder, not the limited-view camera the specification describes.

**Changes**, fixed now, before any place-consistency number and before any measurement
with the corrected sensor:

* **Measure for map-less estimators: place consistency (pair F1).** For all pairs of
  steps at least 10 apart in a trajectory: truth = the agent was in the same cell at both
  steps; prediction = the estimator placed it in the same cell at both steps. F1 per
  trajectory, averaged over mazes. This is the map measure of Phases I–III; it does not
  depend on the frame, and it charges a consistent but shifted map only for the moment of
  the shift. Exact pose remains the measure for the true-map filters and is still reported
  for everything.
* **Sensor: flank rule** (`flanks: true`). A cell inside the cone and range is also sensed
  if it is 4-adjacent to a floor cell that is sensed by line of sight. The agent then sees
  the walls and doorways flanking the corridor ahead, and nothing behind them. C0–C4 are
  unchanged (`flanks: false`).
* **New candidates**, appended to the fixed order after C4:

  | id | field of view | flank rule | noise |
  |---|---|---|---|
  | C5 | 90° | yes | as C1 |
  | C6 | 60° | yes | as C1 |
  | C7 | 90° | yes | as C3 |

* **Gate D (amended):** `beam_slam`'s pair F1 exceeds both `dead_reckoning`'s and
  `two_frame`'s with intervals above 0, **and** its mean pair F1 is at least 0.50.
* **Gate D′ (amended):** `map_filter` − `beam_slam` in pair F1 is at least 0.05.
* **Gate E (amended):** the clause "each class ≥ 5%" is replaced by "at least 20% of error
  events are missed by two frames and recoverable in principle". The other two clauses
  stay. This clause is evaluated partly on numbers already seen for C1–C4 (61–66%); for
  those it is a correction, not a prediction.
* Gates A, B, C and F are unchanged. The selection rule is unchanged: the first of C1–C7
  that passes B, C, D and E.
* If none passes, the stage stops and the user decides how to proceed.

What had been seen when this was written: the first audit's exact-pose, lost and event
tables for C0–C4, and the sensed-cell counts. Not seen: any pair F1, any result with the
flank rule.
