# LABYRINTH Phase V — results

Status: **benchmark validated (milestone 1); confirmation plan, protected manifests,
datasets and the first model's code in place (milestone 2). No neural model has been
trained.** Sections 1–8 report milestone 1, measured on 60 development mazes. Section 10
reports milestone 2.

Protocol and amendment A1: [PHASE_V_PROTOCOL.md](PHASE_V_PROTOCOL.md). Environment:
[PHASE_V_ENVIRONMENT.md](PHASE_V_ENVIRONMENT.md). Estimators: [PHASE_V_DESIGN.md](PHASE_V_DESIGN.md).
Machine-readable: `docs/phase5_benchmark_gates.json` (amended gates, all eight
configurations) and `docs/phase5_benchmark_gates_registered.json` (the first audit, as registered).

## 1. Outcome

* The Phase IV two-frame shortcut is eliminated in the new environment and reproduced in
  the control that keeps the Phase IV sensor.
* The first registered audit selected **no** configuration: gates D and E failed for
  every candidate. Two of the failures were faults in how I had posed the gates, and one
  exposed a fault in the sensor. They are diagnosed and corrected in amendment A1.
* Under the amended gates the first passing configuration is **C5**, which becomes the
  benchmark default: 90° forward view with the flank rule, turn and forward-move errors,
  noisy movement reports, noisy sensing.
* In C5 a map-less classical estimator builds maps with a place-consistency F1 of 0.754.
  The two-frame estimator reaches 0.165 and dead reckoning 0.102. The exact filter that
  knows the true map reaches 0.982. That gap of 0.23 is the room a learned model could
  use; whether one can is not yet tested.

## 2. Data and method

* 60 development mazes: 12 each of `dfs`, `prim`, `loopy`, `rooms` and the new
  repeated-block family `tiled`; sizes 13–21; landmark density 0, 5% or 15%.
* One 300-step trajectory per maze from a privileged behaviour policy (shortest-path walks
  between random cells, 8% random look-around turns). All estimators run on the same
  trajectories.
* Intervals: 95% paired bootstrap over mazes (2000 resamples).
* Measures: *place consistency* (pair F1 over all pairs of steps at least 10 apart: same
  true cell against same estimated cell) for every estimator; *exact pose* in the true
  frame, meaningful for the true-map filters; per motion-error event, whether two frames
  identify the executed motion.

## 3. First audit, as registered

| configuration | two frames identify | gate B | gate C | gate D | gate E |
|---|---|---|---|---|---|
| C0 control: Phase IV sensor, turn slips only | 99.0% of errors | fail (intended) | fail | fail | fail |
| C1: 120° view, full noise | 38.9% | pass | pass | fail | fail |
| C2: 90° view, full noise | 38.9% | pass | pass | fail | fail |
| C3: 90° view, heavier noise | 33.5% | pass | pass | fail | fail |
| C4: 60° view, full noise | 39.2% | pass | pass | fail | fail |

* In C0 the two-frame estimator has the exact pose in 97.6% of steps and is lost in 3% of
  trajectories. This is the Phase IV shortcut, reproduced, and the gate rejects it.
* In C1–C4 it identifies 2–4% of turn errors and 54–62% of forward errors.
* Result: no default configuration. The stage was not passed as registered.

## 4. Diagnosis (amendment A1)

1. **Gate D asked for something no map-less method can do.** It compared how often
   estimators were "lost" in the true frame. A failed step in a corridor that is being
   seen for the first time yields a map one cell shorter and fully self-consistent; the
   true frame is not recoverable from it. All map-less estimators were lost in 100% of
   trajectories, including the multi-hypothesis estimator that clearly beat the others
   (+0.11 exact-pose steps, interval above 0).
2. **One clause of gate E looked for ambiguity in the wrong place.** It required 5% of
   error events to remain unresolved by the true-map filter. The measured share is
   0.1–0.2%. With the map known almost every error is resolved within 20 steps. The
   ambiguity in this benchmark comes from not knowing the map.
3. **The forward sensor was a range finder.** C1, C2 and C4 gave nearly identical numbers
   although their fields of view are 120°, 90° and 60°. The inherited line-of-sight rule
   blocks every ray that touches a wall corner, so in one-cell-wide corridors only the
   cells straight ahead are sensed:

   | | 60° | 90° | 120° | 360° (legacy) |
   |---|---|---|---|---|
   | cells sensed per pose, besides the agent's own | 2.0–2.3 | 2.2–2.6 | 2.2–2.6 | 8.4–9.8 |
   | poses with no off-axis cell | 78–85% | 56–70% | 56–70% | 0% |

   The agent could not see the walls of the corridor it faced, or a doorway next to the
   cell ahead. With that sensor the map-less estimator's place-consistency F1 is 0.15–0.32.

Corrections, logged before they were measured: place consistency as the measure for
map-less estimators; a **flank rule** in the sensor (cells beside a floor cell in line of
sight are sensed, nothing behind them); three flank-rule candidates C5–C7; amended gates D,
D′ and E. Caveat: the replaced clause of gate E was evaluated partly on numbers already
seen for C1–C4. For those it is a correction and not a prediction.

## 5. Audit under the amended gates

All eight configurations were re-run. The first audit's numbers for C0–C4 reproduce exactly.

Place-consistency F1 (mean over 60 mazes):

| configuration | dead reckoning | two frames | multi-hypothesis, no map | true-map filter | amended gates B / C / D / E |
|---|---|---|---|---|---|
| C0 control | 0.361 | 0.992 | 0.998 | 1.000 | fail / fail / fail / fail |
| C1: 120° | 0.103 | 0.113 | 0.317 | 0.974 | pass / pass / **fail** / pass |
| C2: 90° | 0.103 | 0.113 | 0.317 | 0.974 | pass / pass / **fail** / pass |
| C3: 90°, heavier noise | 0.050 | 0.062 | 0.154 | 0.949 | pass / pass / **fail** / pass |
| C4: 60° | 0.103 | 0.112 | 0.308 | 0.947 | pass / pass / **fail** / pass |
| **C5: 90° + flank rule** | 0.103 | 0.165 | **0.754** | 0.982 | pass / pass / pass / pass |
| C6: 60° + flank rule | 0.103 | 0.138 | 0.695 | 0.974 | pass / pass / pass / pass |
| C7: 90° + flank rule, heavier noise | 0.050 | 0.081 | 0.662 | 0.961 | pass / pass / pass / pass |

**Default: C5**, the first candidate in the fixed order that passes B, C, D and E.

## 6. The default configuration in detail (C5)

Motion: a turn is not executed with probability 5% and becomes a half turn with 3%; a
forward move fails with 5% and covers two cells with 3%; the movement report is wrong with 5%.
Sensor: 90° forward cone with the flank rule, range 3, 10% cell dropout, 2–6% wall/floor
confusion rising with distance, 20% missed landmarks, 2% blank frames.

| gate | measured | threshold | result |
|---|---|---|---|
| B: two frames identify | 49.8% of 1,313 error events (turns 15.7%, forward 70.7%); highest family 53.7% | ≤ 80% overall, ≤ 90% per family | pass |
| C: true-map filter − motion-only filter, exact pose | +0.431 [0.396, 0.470] | ≥ +0.15 | pass |
| C: history − two frames, exact pose | +0.912 [0.893, 0.929] | ≥ +0.10 | pass |
| D: multi-hypothesis − dead reckoning, pair F1 | +0.651 [0.594, 0.706] | interval above 0 | pass |
| D: multi-hypothesis − two frames, pair F1 | +0.589 [0.519, 0.652] | interval above 0 | pass |
| D: multi-hypothesis pair F1 | 0.754 | ≥ 0.50 | pass |
| D′: true-map filter − multi-hypothesis, pair F1 | +0.227 [0.171, 0.288] | ≥ 0.05 | pass (headroom exists) |
| E: true-map filter, exact pose | 97.9% of steps | 70%–98% | pass (0.1 points below the ceiling) |
| E: errors detected or recoverable in principle | 99.8% | ≥ 60% | pass |
| E: errors missed by two frames, recoverable in principle | 50.0% | ≥ 20% | pass |
| F: simulator / multi-hypothesis estimator | 2,116 / 679 steps per second; 61 s; 0.08 GB | ≥ 2,000 / ≥ 100; < 120 s; < 1 GB | pass |

What happens to a motion error in C5:
* 49.8% are identified from two frames;
* a further 31.1% are missed by two frames, and the map-less estimator has the exact pose
  again within 20 steps;
* 50.0% are missed by two frames and resolved by the true-map filter within 20 steps
  (this class and the previous one overlap);
* 0.2% are unresolved even with the true map.

So short-term matching settles half of the errors, long-term evidence is needed for the
other half, and a map-less classical method currently recovers about three fifths of that half.

Place-consistency F1 by maze family (C5):

| family | dead reckoning | two frames | multi-hypothesis | true-map filter |
|---|---|---|---|---|
| dfs | 0.075 | 0.155 | 0.600 | 0.969 |
| loopy | 0.105 | 0.172 | 0.810 | 0.976 |
| prim | 0.119 | 0.184 | 0.815 | 0.988 |
| rooms | 0.094 | 0.176 | 0.706 | 0.988 |
| tiled (repeated blocks) | 0.120 | 0.138 | 0.840 | 0.987 |

Long `dfs` corridors are the hardest case for the map-less estimator, as expected when
forward moves can fail unnoticed.

Gate A (observation validity) is covered by tests: the observation has exactly four
fields; views are zero outside the cone; views do not change when unseen parts of the maze
or the exit position change; the exit appears only where the sensor returned a reading;
the executed motion is absent from observations.

## 7. Answers available now (of the fifteen final questions)

| | question | status |
|---|---|---|
| 1 | Was the two-frame shortcut eliminated? | Yes on the development mazes: 49.8% of errors identified in C5 against 99.0% in the Phase IV control; map consistency 0.165 against 0.992. |
| 2 | Is the environment genuinely partially observable? | Yes: a forward view of a few cells; the motion-only filter with the true map has the exact pose in 54.8% of steps. |
| 3 | Can classical methods solve the localization problem? | Partly. With the true map: 97.9% exact pose. Without it: pair F1 0.754, with every trajectory off the true frame at some point. |
| 4–15 | learnability, neural against classical, memory, mapping, navigation, long trajectories, size, appearance and motion shift, component contributions, statistical reliability | **Not executed.** |

## 8. Classification

**Verified engineering results**
* Labyrinth-POMDP with a documented transition and emission model, checked against
  sampled frequencies; Gymnasium wrapper; uniform and distance-band exit placement; a
  repeated-block maze family. Legacy environments unchanged.
* Four classical estimators and two true-map references on a common interface; an audit
  that scores them on identical trajectories and applies registered gates.
* 39 new tests; the full suite passes (173 passed, 2 deselected by marker).
* Config pinned byte-exactly; result JSON written with LF on every platform.

**Confirmed (development data, classical methods only)**
* The Phase IV shortcut depends on the 360° noise-free sensor; it disappears in C5.
* Keeping its own map hypotheses lets a classical estimator use long-term evidence:
  +0.589 pair F1 over two frames.

**Negative**
* The benchmark did not pass its gates as first registered.
* A forward cone with the inherited line-of-sight rule is not a usable limited-view
  sensor in corridor mazes (C1–C4 fail the amended gate D).
* Phase IV's count-based view check is invalid under a forward view (it classifies real
  turns as slips; pair F1 0.01).

**Inconclusive / limits of this milestone**
* 60 mazes, one trajectory each, one behaviour policy that does not explore the way a
  navigating agent would. Detection and consistency rates depend on that policy.
* The amended thresholds (0.50, 0.05, 20%) were chosen after the first audit, by me.
* The simulator speed gate passes at 2,116 steps/s against 2,000, measured while another
  project's job was running.
* The map-less estimator ignores occlusion under an uncertain map and keeps 48 hypotheses.
  A stronger classical estimator may exist. A learned model that beats this one has not
  thereby beaten the best classical method.

**Unexecuted**
* Everything from stage V.4 on: dataset generation, protected manifests, the power
  pilot, part 2 of the protocol (H1–H6), every neural model, memory ablation, mapping and
  navigation evaluation, generalization suites, belief visualization.
* Navigation in the new environment, including with the classical estimators.
* Image observations in the audit (the estimators use cell codes).
* The distance-band exit experiments.

## 9. Decisions taken after milestone 1

The user accepted amendment A1 and C5 as the default on 2026-11-11 and approved part 2 of
the protocol, dataset generation and a profiling run.

## 10. Milestone 2: confirmation plan, data, first model (no training)

**Registered** (protocol section 7): H1–H5 with baselines, measures, sets and decision
rules; H1's navigation half and H6 as pending, because no navigation agent for the new
sensor exists; selection rules; the training budget.

**Sample size** (development pilot, `docs/phase5_pilot.json`): the per-maze standard
deviation of a paired difference in place-consistency F1 is 0.22–0.27. With a planning
value of 0.30, the 600-maze primary set gives a 95% half-width of 0.024 and 80% power for
a difference of 0.034; the 200-maze sets give 0.042 and 0.059.

**Manifest** (`docs/phase5_manifest.json`, SHA-256 `8a6b9562…`): 2,980 mazes in nine sets
with separate seed streams. No fingerprint is shared between sets or with 1,511 earlier
mazes (Phases I–IV and the development audit). Six sets with 1,600 mazes are protected.
Their trajectories have not been generated.

**Datasets** (`data/labyrinth_v5`, 6 min 55 s to build):

| set | trajectories | frames | motion-error rate |
|---|---|---|---|
| `train` | 2,400 | 722,400 | 7.66% |
| `val` | 300 | 90,300 | 7.67% |
| `val_long` | 30 | 45,030 | 7.70% |

* 45.8% of commands are turns (not executed 5.0%, half turn 3.0%) and 54.2% forward moves
  (failed 5.0%, two cells 2.3%; an overshoot needs a free second cell).
* A frame holds 5.3 sensed cells on average besides the agent's own; 4.5% of frames show
  nothing but that cell.
* The datasets were built from the working tree that this milestone's commit records;
  generation is deterministic (tested).

**First model** (`labyrinth/pomdp/nbn.py`, `train.py`): CNN + GRU motion classifier with
190,955 parameters, a two-frame variant with 131,435, bounded-history windows, and a
resumable trainer. Measured speed on the GTX 1050 Ti: 8.4 s per epoch for the recurrent
model, 7.0 s for the two-frame model, 20.5 s for the 30-frame window model; 0.9 GB VRAM,
2.1 GB process RAM (`docs/phase5_profile.json`). The profiling run took five optimisation
steps per variant and kept nothing.

**Scope decision to confirm.** The model reads one-hot cell codes, not rendered images.
Texture and colour shift are therefore not tested in this round.

**Tests.** 17 further tests: manifest against config and hashes, disjoint fingerprints and
seed streams, the protected-set guard, byte-exact frozen files, dataset determinism and
label separation, model gradients and masking, the history each variant can see, checkpoint
round trip, exact resume, and scoring metrics.

**Unexecuted:** every training run, every evaluation of a learned model, the protected
evaluation, navigation.

## 11. Next step

Training of the registered runs under the 120-minute limit, which needs approval.
