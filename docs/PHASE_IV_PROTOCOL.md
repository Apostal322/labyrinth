# LABYRINTH Phase IV — pre-registered protocol

Branch `phase4-navigation`, based on `0137168` (Phase III closed).

Registered on 2026-11-10, **before** the maze manifest was built, before any baseline was
tuned and before any navigation model was trained. Constants live in
`configs/phase4_navigation.yaml`; its SHA-256 is stored in the manifest and in the freeze
file. Later changes are logged in the amendment log at the end.

## 1. Question

Can learned spatial representations and a learned exploration policy find an unknown exit
in previously unseen, partially observable labyrinths more efficiently than strong
classical exploration, under the same information?

Two separate contributions are tested and never mixed in one comparison:
* **mapping** (how the agent estimates where it is), with the exploration policy held fixed;
* **exploration policy** (which frontier to explore next), with the mapping held fixed.

## 2. Task

* **World.** Procedural mazes from the existing generators (dfs, prim, loopy, rooms).
* **Observation at each step** (all the agent ever receives):
  * the egocentric 7×7 view with line-of-sight occlusion and 5% cell dropout;
  * an exit mask that is true only on the exit cell, and only while that cell is visible;
  * its own previous action and the reported `moved` flag;
  * optionally the rendered 28×28 image of the same view (for learned visual encoders).
* **Actions.** Forward, turn left, turn right (unchanged from Phases I–III).
* **Motion noise.** Silent turn slips with probability p: the turn is not executed and
  nothing reports it. Primary condition p = 5%.
* **Exit.** Unknown at the start. The simulator places it at a cell whose distance from the
  start is at least half the maximum (unchanged generator rule).
* **Episode end.** Success when the agent stands on the exit. Truncation after
  ⌈8 · n_free⌉ actions, where n_free is the number of free cells. Truncation is failure.
* **Never available to a deployed agent:** the maze, true position or heading, slip
  indicators, the exit location before it is seen, any distance-to-exit signal.

Privileged state is used only for dataset labels (declared in §5), for scoring, and for
reference agents whose names end in `(priv)`.

## 3. Maze sets

All sets use new seeds and are deduplicated, up to the 8 grid symmetries, against each
other and against every Phase I–III maze. `docs/phase4_nav_manifest.json` lists every maze.

| set | mazes | generators | sizes | role |
|---|---|---|---|---|
| `train` | 300 | dfs, prim, loopy | 9, 15, 21 | imitation data; tuning of the handcrafted utility rule (first 150) |
| `val` | 60 | dfs, prim, loopy | 9, 15, 21 | every selection in §7 |
| `dev_struct` | 20 | rooms | 15, 21 | development stress test, never used for selection |
| `dev_large` | 12 | dfs, prim, loopy | 31 | development stress test, cost profiling |
| `test_id` | 90 | dfs, prim, loopy | 9, 15, 21 | frozen in-distribution test |
| `test_struct` | 45 | rooms | 15, 21 | frozen structural OOD test (family never trained on) |
| `test_large` | 30 | dfs, prim, loopy | 31 | frozen size OOD test |
| `test_xl` | 12 | dfs, prim, loopy | 51 | frozen extreme-size test (descriptive: low power) |

Test sets can be opened only with `LABYRINTH_NAV_TEST=1`. That variable is set once, for
the final evaluation, after `experiments/phase4/frozen.json` exists.

Phase III's protected sets are spent and are not used.

## 4. Metrics

Unit of analysis: the maze (one episode per maze, method and model seed).

* **Primary: success rate within a normalized budget β\*** — the exit is reached in at most
  β\* · n_free actions. β\* is fixed on validation (§7).
* **Actions per free cell** (`steps_norm`): actions used divided by n_free. A failed episode
  counts with the full budget, 8. This is the main efficiency measure and never excludes failures.
* **Path efficiency:** optimal full-information action count (turns included) divided by
  actions used; 0 for a failure. The optimum is a privileged reference, not a competitor.
* **Exploration efficiency:** fraction of free cells visited when the exit is first seen.
* **Revisit rate:** fraction of forward moves that enter an already visited cell.
* **Localization failure:** the believed position is ≥ 2 cells from the true one at any time.
  **Recovery:** after a failure, 10 consecutive steps with zero position error.
* **Map accuracy:** fraction of believed-known cells whose state matches the true maze.
* Success is also reported at every budget in {0.5, 0.75, 1, 1.25, 1.5, 2, 4, 8}.
* Cost: decisions per episode, wall-clock seconds per episode.

## 5. Methods and their information budgets

Every map-based agent keeps a metric belief map in its own dead-reckoned frame, plans with
breadth-first search on that map, and heads for the exit once the exit has been seen.
A frontier is a known free, unvisited cell with an unknown neighbour.

**Mapping variants** (how the pose is tracked):

| name | inputs beyond the view codes | role in the brief |
|---|---|---|
| `dr` | reported actions and `moved` | B3 dead reckoning |
| `vo` | + comparison of consecutive views to detect a turn that did not happen | classical check (added: see §9) |
| `dr+B6`, `dr+B6+verify` | + images, frozen Phase I encoder, Phase III analytic fusion; loop closures correct the pose | B4 classical fusion |
| `dr+A4`, `dr+A4+verify` | + the Phase III learned fusion head | B5 learned mapping |
| `true_pose(priv)` | true pose | privileged reference |
| `dr+oracle_closure(priv)` | perfect place recognition | privileged reference |

`+verify` accepts a loop closure only if the current view, aligned to the stored view,
agrees on ≥ 90% of mutually known cells (fixed a priori, not tuned).

**Exploration policies:**

| name | rule | memory |
|---|---|---|
| `random_walk` (B0) | random actions, no map | none |
| `dfs` (B1) | most recently discovered frontier | persistent map |
| `nearest` (B2) | cheapest frontier by path cost | persistent map |
| `utility_tuned` (B2) | path cost − w_gain · unknown area − w_far · distance from start + w_turn · first turn; weights by grid search on training mazes | persistent map |
| `random_frontier` | uniformly random frontier | persistent map |
| `teacher(priv)` (B6-type) | frontier minimising true cost to the exit | privileged upper reference |
| **NSE** | learned frontier ranker (below) | as configured |

**Neural Spatial Explorer (NSE).** A permutation-invariant ranker over up to 16 candidate
frontiers. Each candidate has 95 features computed from the belief map only: path cost,
distances to the start and to the agent, unknown area around it, first-turn cost, local
5×5 map patch, and so on. Invalid slots are masked. Roughly 20k parameters. It never
receives a privileged input.

| model | teacher | memory | purpose |
|---|---|---|---|
| `nse_im` | **information-matched**: the strongest handcrafted policy's choice in the same state | persistent | primary expert of the brief; can a network reproduce a strong fair policy in closed loop? |
| `nse` | **privileged**: soft target from the true cost-to-exit of each candidate (training-time labels only) | persistent | can a student learn, from permitted inputs, regularities that a hand rule misses? |
| `nse_m30` | privileged | cells unseen for 30 steps are forgotten | memory ablation (short-term) |
| `nse_m0` | privileged | current view only | memory ablation (reactive) |
| `nse_nostart` | privileged | persistent, distance-from-start features hidden | how much of the gain is the exit-placement prior |

* Round 0 is behaviour cloning on expert-driven states. Later rounds are DAgger: the
  student drives, the teacher labels the states the student reaches, data are aggregated,
  the model is refit. `nse`: 4 rounds; ablations: 3; `nse_im`: 2 (its expert is a
  deterministic function of the decision state, so it can label student-driven states
  without any privileged quantity).
* Label collection runs with the true pose so that labels refer to an exact map. Closed-loop
  validation and all tests run with the Gate A mapping variant.
* 3 model seeds each. Listwise cross-entropy, Adam, early stopping on validation loss.

**Why a privileged teacher at all.** A student of an information-matched expert can at
best equal it, so H2 could not be tested with `nse_im` alone. The brief allows privileged
training targets if they are declared and their learnability is measured. Learnability is
reported as held-out top-1 agreement with the teacher against the agreement a
nearest-frontier rule would obtain, and as closed-loop performance.

## 6. Hypotheses and decision rules (fixed now)

All tests are on frozen test sets, paired by maze, with 2000-sample maze bootstraps and 95%
CIs. Learned methods are averaged over their 3 seeds per maze before pairing.

**Primary comparison (H2).** Final NSE candidate vs the strongest handcrafted policy, same
mapping variant (Gate A), `test_id`, p = 5%.
* **Supported** only if all hold: (1) the CI of the difference in success rate at β\* lies
  above 0; (2) mean actions per free cell is not higher; (3) success at the full budget is
  not lower by more than 0.02.
* CI includes 0 → inconclusive. CI below 0 → negative.

| | claim | test | supported if |
|---|---|---|---|
| H1 | learned mapping helps navigation over noisy dead reckoning | `test_id`, p = 5%, `nearest` policy for all; L = the better of `dr+A4` / `dr+A4+verify` on validation; L vs `dr` | CI of actions per free cell (L − `dr`) below 0 and full-budget success not lower |
| H2 | learned exploration beats the strongest handcrafted policy | primary comparison above | as above |
| H3 | persistent spatial memory improves navigation | `test_id`, p = 5%: `nse` vs `nse_m30` and vs `nse_m0`, actions per free cell | both CIs below 0 (full memory better) |
| H4 | learned exploration transfers to unseen sizes and structures | final NSE vs strongest handcrafted on `test_struct`, `test_large`, `test_xl` | on no set is the success-at-β\* CI below 0, and full-budget success is never lower by more than 0.05 |
| H5 | evidence-based verification reduces failures from wrong localization | `test_id`, p = 5% and 10%, `nearest` policy: `dr+A4+verify` vs `dr+A4` | CI of localization-failure rate below 0 at both noise levels and full-budget success not lower by more than 0.02 |

Registered secondary comparisons (reported with CIs, labelled secondary):
* H1 context: L vs the better `dr+B6` variant (learned vs classical fusion) and L vs `vo`.
  Learned mapping is called *useful for navigation in this benchmark* only if it is also
  not worse than `vo`.
* H4: an *advantage* is claimed only on sets where the CI lies above 0.
* H3 context: the same memory windows applied to the strongest handcrafted policy, to
  separate "the planner needs the map" from "the learned policy uses memory better".
* DAgger: `nse` and `nse_im` at their selected rounds vs the same models at round 0 (pure
  behaviour cloning).
* `nse_nostart` vs `nse`.
* Full learned system: L mapping + final NSE vs Gate A mapping + final NSE.
* Robustness of the primary comparison at p = 0 and 10%.

## 7. Selection rules (training and validation data only)

Applied in this order.
1. **Gate A, mapping variant for the policy study.** On `val`, p = 5%, `nearest` policy,
   encoder seed 0: among non-privileged variants, take the one with the lowest mean actions
   per free cell; then choose the *simplest* variant whose paired difference to it has a CI
   including 0 (order of simplicity: `dr`, `vo`, `dr+B6`, `dr+B6+verify`, `dr+A4`,
   `dr+A4+verify`).
2. **Handcrafted utility weights:** grid in the config, lowest mean actions per free cell
   on the first 150 training mazes.
3. **Strongest handcrafted policy:** lowest mean actions per free cell on `val` among
   `nearest`, `dfs`, `utility_tuned`.
4. **Primary budget β\*:** the value in {0.5, 0.75, 1, 1.25, 1.5, 2} at which the strongest
   handcrafted policy's validation success rate is closest to 0.6 (away from floor and ceiling).
5. **DAgger round** per model seed: lowest closed-loop validation actions per free cell
   among rounds ≥ 1.
6. **Final NSE candidate:** of `nse` and `nse_im`, the one with the lower seed-mean
   validation actions per free cell.
7. **Freeze** everything in `experiments/phase4/frozen.json` with the manifest and config
   hashes. Then run the test evaluation once.

`dev_struct` and `dev_large` are for stress-testing code and cost only.

## 8. Compute limits

* CPU only for navigation training and evaluation; the ranker is tiny. One Python ML
  process at a time.
* NSE training, all five models × 3 seeds: at most 2 h wall-clock and 2 GB RAM in total.
  A short profiling run precedes the request for approval.
* No reinforcement-learning fine-tuning, no recurrent policy (M2) and no curriculum
  comparison are planned within this budget. They are listed as unexecuted in the results
  unless added through a logged amendment.

## 9. Disclosures made before any registered run

* **Prior scratch observation.** While building the environment I ran 12 unregistered
  15×15 mazes. With nearest-frontier exploration at 5% slips, dead reckoning lost
  localization in 83% of episodes, while comparing consecutive views (`vo`) matched the
  true pose. `vo` is therefore included as a classical baseline, although the brief does
  not list it. Without it, any mapper would only be compared with a strawman.
* **Exit-placement prior.** Exits are always in the far half of the maze by path distance
  from the start. This is a property of the benchmark that both the handcrafted utility
  rule (`w_far`) and the NSE can exploit. `nse_nostart` measures how much of any NSE
  advantage comes from it.
* **Deviation from the brief: privileged teacher.** Declared in §5. The
  information-matched expert model (`nse_im`) is trained as well and competes for the
  final-candidate slot on validation.
* **H5 has two arms, not three.** "Uncertainty-aware frontier scoring" is not implemented.
* **Phase III outcome.** The learned fusion head (A4) passed its primary comparison by
  +0.011 map F1 but failed the exact-odometry bound and lost to dead reckoning on long
  trajectories. Phase IV does not assume that it helps navigation; H1 tests it.
* **Power.** `test_xl` has 12 mazes; results there are descriptive.

## Amendment log

### A1 — training stopped at the registered compute limit (2026-11-10, before freeze, before any test-set access)

The training run for all five models was started once with a hard 2 h limit (§8) and was
cut off by it. State at the cut-off:

| model | seeds with all registered rounds | note |
|---|---|---|
| `nse` | 0, 1, 2 | complete |
| `nse_im` | 0, 1, 2 | complete |
| `nse_m30` | 0, 1, 2 | complete |
| `nse_m0` | 0, 1 | seed 2 stopped after round 1 of 3 |
| `nse_nostart` | none | not started |

The reactive model was the expensive one: its DAgger datasets are three to four times
larger than the others' (about 230k labelled decisions), and its two complete seeds used
49 of the 120 minutes. The process was started 05:44:06 and killed 07:49:16 (the kill
timer had five minutes of slack). The last complete run finished at 07:37:17, inside the
2 h limit; nothing produced after 07:44:06 is used.

Consequences, fixed here before the selections are frozen:

1. The limit is kept. No further training is run for this protocol.
2. Only runs that completed all registered rounds are evaluated. `nse_m0` enters H3 with
   seeds 0 and 1; its truncated seed 2 is not evaluated at any round. The H3 decision rule
   is unchanged.
3. `nse_nostart` vs `nse` (secondary comparison, §6) is **unexecuted**. The question it
   was meant to answer — how much of any NSE advantage is the exit-placement prior — stays
   open in this phase.
4. H1, H2, H4 and H5, the selection rules and the test procedure are unaffected.
5. Code change: `freeze` records the incomplete runs under
   `runs_not_completed_within_compute_limit` and `test` skips them. The config file and
   the manifest are unchanged (same hashes).

Validation numbers seen when this amendment was written: the closed-loop validation
results in the training log (all models), Gate A and the baseline selection. No test maze
had been generated into an episode.

### A2 — crash fix during the frozen test, evaluation resumed (2026-11-10)

The frozen test was started once (13:23) and stopped with an exception after 85 complete
(set, noise, method, seed) groups: every policy-study group on `test_id` (three noise
levels), `test_struct` and `test_large`. The first group on `test_xl` (51×51 mazes),
the no-map random walk, raised an index error in the belief map.

*Cause.* The belief map is a 321×321 buffer centred on the start. The random walk uses
dead reckoning; over a budget of about 10,000 actions with 5% silent turn slips its
believed position drifted more than 155 cells from the start. The existing rule for this
case ("start a fresh map") cleared the map but did not move the buffer, so the next
write fell outside the array.

*Fix.* When the believed position leaves the buffer, the fresh map is now centred on the
current believed position (`BeliefMap.origin`), and lookups outside the buffer return
"unknown". The agent's pose estimate, the policies, the metrics and every constant are
unchanged. A regression test was added.

*Why completed results are unaffected.* The changed code path runs only when the
believed position leaves the buffer. In the 5,865 completed test episodes this never
happened: the random walk has zero map resets in every completed episode, and for all
other methods maze size plus maximum position error is at most 83 cells. As a direct
check, `nearest`, `utility_tuned` and `random_walk` were re-run on the 60 validation mazes
after the fix and reproduce the pre-fix validation episodes exactly (steps, success,
coverage, revisits, localization, map accuracy, resets, decisions).

*Procedure.* The 85 completed groups are kept as written
(`experiments/phase4/test/policy_before_resume_A2.csv` is a copy taken before resuming).
The evaluation continues with `test --resume`, which runs only the missing groups. No
selection, threshold, manifest or config value changed; the hashes in `frozen.json` are
the ones checked at resume. Results seen before this amendment: the per-group means
printed in the test log for the 85 completed groups.

### Post-hoc analyses (not amendments; run after the frozen test was complete, 2026-11-10)

None of these was registered, none used a test maze for a new episode, and none changed a
frozen choice. They are reported in `PHASE_IV_RESULTS.md` under the label post-hoc.

* Paired episode-level statistics on the stored test results (`phase4_posthoc.py paired`).
* `nse_nostart` trained as registered but evaluated on validation only, hard cap 20 minutes
  (19 min 22 s used; round 3 completed for seed 0 only).
* Per-episode validation results of the registered models; exit relocation on validation
  mazes; analysis of the teacher's labels; accuracy of the two-frame turn check, including
  conditions outside the registered range (20% slips, 20–60% dropout); the same check on
  Phase III development trajectories (`dev_p05`, `dev_p10`). Phase III protected splits
  were not touched.
