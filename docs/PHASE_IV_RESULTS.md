# LABYRINTH Phase IV — results

Protocol and decision rules: [PHASE_IV_PROTOCOL.md](PHASE_IV_PROTOCOL.md) (registered before
any run; amendments A1 and A2 at its end). Design: [PHASE_IV_DESIGN.md](PHASE_IV_DESIGN.md).

Every number in sections 2–7 comes from the frozen test sets, which were evaluated once.
Sections marked **post-hoc** were not registered. They use validation mazes and Phase III
development trajectories only, and nothing in them changed a frozen choice.

Unless stated otherwise: 5% silent turn slips, "actions" means actions per free cell
(a failed episode counts as 8), lower is better, intervals are 95% paired maze bootstraps
with model seeds averaged per maze.

## 1. Outcome

| | registered claim | verdict | key number |
|---|---|---|---|
| H1 | learned mapping helps navigation over dead reckoning | **not supported; reversed** | `dr+A4` − `dr`: +0.516 actions [+0.133, +0.882] |
| H2 (primary) | learned exploration beats the strongest handcrafted policy | **inconclusive** | success within budget +0.004 [−0.078, +0.085] |
| H3 | persistent spatial memory improves navigation | **supported** | full − 30-step window: −0.986 [−1.338, −0.668] |
| H4 | learned exploration transfers to unseen sizes and structures | **not supported** | 31×31: success within budget −0.178 [−0.289, −0.067] |
| H5 | view-based verification reduces localization failures | **not supported** | failure rate 0.667 with and without it |

What Phase IV demonstrates, in one paragraph. A frontier-based agent with a belief map
reaches an unknown exit in every in-distribution test maze. A small neural ranker trained
by imitation matches the handcrafted frontier rules in distribution and does not beat
them. It is worse on larger mazes. The mapping models of Phases I–III make navigation
worse than plain dead reckoning. A two-frame comparison of consecutive views removes the
odometry noise almost completely, which means the noise model of Phases II–IV never
required learned mapping. The one learned capability that is established is modest: a
22,721-parameter set ranker can reproduce a hand rule in closed loop.

## 2. Evaluation record

* Frozen choices (`docs/phase4_frozen.json`): mapping variant `vo`, strongest handcrafted
  policy `utility_tuned` (w_gain 0.5, w_far 0.5, w_turn 1), budget β\* = 1.25 actions per
  free cell, final learned policy `nse`, DAgger rounds 4 / 3 / 1 for seeds 0 / 1 / 2.
* 11,739 test episodes: 6,069 policy study, 810 ablation, 4,320 mapping study, 540 full
  system. No duplicated or missing (set, noise, method, seed, maze) cell.
* **Amendment A1.** Training was cut off by the registered 2 h limit. `nse`, `nse_im` and
  `nse_m30` have three seeds. `nse_m0` has two. `nse_nostart` was not trained, so its
  registered comparison is unexecuted (a post-hoc validation-only version is in §8).
* **Amendment A2.** The test run stopped with an exception after 85 of 165 groups: the
  random walk's dead-reckoned position left the belief buffer on the first 51×51 maze.
  The buffer now re-centres. No completed episode had left the buffer, the fix reproduces
  180 pre-fix validation episodes exactly, and the run continued with `--resume`. The 85
  kept groups differ from the pre-resume copy only by float round-trip noise in the CSV
  (≤ 4.4e-16 in 60 `steps_norm` values); no episode changes side at any budget threshold.
* Reproducibility checks run at the close:
  * re-running `phase4 report` reproduces `phase4_test_analysis.json` and the tables byte for byte;
  * re-running all 24 `nse` and `nse_im` checkpoints on validation reproduces the training
    log's closed-loop values to 2.2e-16;
  * the config and manifest hashes still match `frozen.json`;
  * the test-set guard and the post-hoc guard both refuse when used the wrong way round;
  * the full test suite passes: 134 tests, 2 deselected (`gpu`/`slow`), of which 33 are
    Phase IV tests.
* The strongest handcrafted policy was chosen on 60 validation mazes. On `test_id` the
  nearest-frontier rule is at least as good (1.114 against 1.146 for `utility_tuned`;
  difference +0.032 [−0.066, +0.136]). The registered comparator stays `utility_tuned`;
  comparisons with `nearest` are reported next to it.

## 3. Mapping for navigation (H1, H5, Gate A)

`test_id`, nearest-frontier policy for every variant, three encoder seeds for learned variants.

| variant | actions, p = 5% | success at full budget | localization failure | actions, p = 10% |
|---|---|---|---|---|
| `true_pose(priv)` | 1.114 | 1.000 | 0.000 | 1.084 |
| `vo` (two-frame turn check) | 1.114 | 1.000 | 0.011 | 1.084 |
| `dr+oracle_closure(priv)` | 1.791 | 0.944 | 0.311 | 2.138 |
| `dr` (dead reckoning) | 2.001 | 0.967 | 0.678 | 2.786 |
| `dr+B6` (analytic fusion) | 2.384 | 0.941 | 0.667 | 3.065 |
| `dr+B6+verify` | 2.429 | 0.911 | 0.667 | 3.060 |
| `dr+A4+verify` | 2.462 | 0.926 | 0.667 | 3.176 |
| `dr+A4` (learned fusion) | 2.517 | 0.915 | 0.667 | 3.232 |

* **H1.** `dr+A4` (the better learned variant on validation) against `dr`: +0.516 actions
  [+0.133, +0.882], full-budget success −0.052 [−0.093, −0.011]. Learned loop-closure
  relocalization makes navigation worse than doing nothing about the noise.
* Learned against analytic fusion: +0.133 [−0.038, +0.326]. No difference.
* Learned mapping against the view check: +1.403 [+1.050, +1.770].
* **H5.** Verification leaves the localization-failure rate unchanged at both noise levels
  (difference 0.000 [0.000, 0.000]). It rejects about 1 closure in 72: perceptually
  aliased closures pass a 90% view-agreement test.
* At p = 0 all variants are within 0.016 actions of each other. The loop-closure variants
  cost nothing there, and they gain nothing.

Why relocalization does not help, from the episode records:
* A loop closure resets the believed pose. It does not repair the cells already written
  into the map under the wrong pose, so the planner keeps routing through a corrupted map.
* The failure flag is "position error ≥ 2 cells at any time". Corrections arrive after
  that has happened. Recovery (10 consecutive exact steps afterwards) follows in 14% of
  the failed episodes with A4 and in 57% with perfect place recognition.
* Even perfect place recognition leaves 1.791 actions against 1.114 for the view check.
  Pose resets are the wrong tool for this noise. Preventing the error is what works.
* Cost: 2.2 s per episode for `dr+A4` against 0.05 s for `vo`.

The full learned system (A4 mapping with the learned policy) needs 2.423 actions against
1.129 for the same policy on `vo`: +1.293 [+0.956, +1.664].

## 4. Why the two-frame check matches the true pose (post-hoc)

The check: after a commanded turn, compare the new 7×7 view with the old view and with
the old view rotated by a quarter turn. If "unchanged" fits better, the turn did not happen.

Measured on the 60 validation mazes with the nearest-frontier policy:

| slip rate | turns | slips | detected | false alarms | actions `dr` / `vo` / true pose |
|---|---|---|---|---|---|
| 5% | 2,460 | 115 | 115 | 2 | 1.916 / 1.289 / 1.261 |
| 10% | 2,290 | 207 | 207 | 0 | 2.625 / 1.215 / 1.215 |
| 20% (outside the registered range) | 3,069 | 630 | 627 | 1 | 3.437 / 1.427 / 1.377 |

It works because of four properties of the simulator, not because of anything learned:
1. **Turn slips are the only noise.** Forward moves always succeed or are reported as
   blocked truthfully, so position error can only come from heading error.
2. **A slip is all-or-nothing.** The heading either changes by 90° or not at all.
3. **The sensor is a 360° window centred on the agent.** A turn in place re-observes the
   same 49 cells, rotated.
4. **Visible cells carry no label noise.** Dropout hides cells; it never changes a code.
   The correct hypothesis therefore agrees on every mutually visible cell.

Property 4 makes the test exact. A variant that compares agreement *rates* on mutually
visible cells produced zero false alarms in every condition tried, and missed a slip only
when both hypotheses were fully consistent with the two views:

| condition (5% slips) | check as implemented: recall / precision | agreement-rate check: recall / precision | rate check, forward half of the view only |
|---|---|---|---|
| 5% dropout (registered) | 1.000 / 0.983 | 1.000 / 1.000 | 0.843 / 1.000 |
| 20% dropout | 0.979 / 0.846 | 0.921 / 1.000 | 0.678 / 1.000 |
| 40% dropout | 0.843 / 0.379 | 0.700 / 1.000 | 0.416 / 1.000 |
| 60% dropout | 0.644 / 0.196 | 0.380 / 1.000 | 0.201 / 1.000 |

The implemented check counts cells including hidden ones and degrades quickly with
dropout (at 20% dropout `vo` needs 2.185 actions against 1.673 for the true pose). That is
a weakness of my implementation. The shortcut itself is in the observation model.

**The same shortcut exists in Phases II and III.** Applied to stored Phase III development
trajectories, the check classifies every turn correctly: 313 of 313 slips at 5% and 666 of
666 at 10%, no false alarm, 60 of 60 trajectories fully corrected at each level. Slipped
frames in those datasets are exact copies of the preceding frame. On the protected
exact-odometry split, plain dead reckoning scored a map F1 of 1.000; at 5% slips it
scored 0.561, the analytic fusion B6 0.619 and the learned A4 0.630. A dead-reckoning mapper with view-checked turns was never among the Phase II
or III baselines. I did not run it on protected data (those sets are spent), so its score
there is unknown, but the development result makes it very likely that it would have
dominated every fusion model in both phases.

**Conclusion.** This is an observation-model shortcut, and it undermines the intended
challenge. The question "can learned place recognition correct odometry drift?" was posed
in a setting where the drift can be prevented from two consecutive frames. Phase I's
result (place recognition under aliasing) does not depend on the noise model and stands.
Phase II–III results on odometry–vision fusion stand as measured, but their baseline set
was incomplete, and their practical conclusion is weaker than reported.

What would not be removable by a two-frame check, measured on the same episodes: after
6.3% of forward moves the new view is fully consistent with not having moved (long
corridors). Silent translation errors would be undetectable there.

## 5. Learned exploration against the handcrafted policy (H2)

`test_id`, 90 mazes, three model seeds, mapping `vo` for every policy.

| policy | actions | success at β\* = 1.25 | success at 2 | path efficiency | revisit rate |
|---|---|---|---|---|---|
| `teacher(priv)` (knows the exit) | 0.483 | 0.967 | 0.989 | 0.862 | 0.081 |
| `nearest` | 1.114 | 0.667 | 0.867 | 0.456 | 0.252 |
| `nse` (final, DAgger) | 1.129 | 0.604 | 0.848 | 0.478 | 0.263 |
| `nse_im_bc` (matched expert, BC) | 1.129 | 0.622 | 0.833 | 0.465 | 0.251 |
| `utility_tuned` (registered comparator) | 1.146 | 0.600 | 0.856 | 0.461 | 0.250 |
| `nse_bc` (BC) | 1.161 | 0.589 | 0.885 | 0.449 | 0.265 |
| `nse_im` (matched expert, DAgger) | 1.170 | 0.619 | 0.822 | 0.463 | 0.256 |
| `dfs` | 1.234 | 0.589 | 0.889 | 0.404 | 0.289 |
| `random_walk` | 6.441 | 0.056 | 0.122 | 0.053 | 0.775 |

Every map-based policy reaches the exit within the full budget in every episode, except one `nse_bc` episode.

**Registered primary comparison, `nse` − `utility_tuned`:**
* success within budget: +0.004 [−0.078, +0.085] → condition 1 fails;
* actions: −0.017 [−0.148, +0.118] (not higher: condition 2 holds);
* full-budget success: 0.000 (condition 3 holds).
* Verdict by the registered rule: **inconclusive**.

**Paired episode-level detail** (descriptive; 270 maze × seed pairs, intervals resample mazes):

| slice | actions `nse` − `utility_tuned` | per seed (0 / 1 / 2) | mazes better / tied / worse | success within budget | only `nse` / only `utility_tuned` succeeds |
|---|---|---|---|---|---|
| `test_id`, p = 0 | −0.098 [−0.226, +0.028] | −0.041 / −0.167 / −0.086 | 41 / 12 / 37 | +0.030 [−0.059, +0.119] | 36 / 28 |
| `test_id`, p = 5% | −0.017 [−0.148, +0.118] | −0.014 / −0.057 / +0.020 | 37 / 12 / 41 | +0.004 [−0.078, +0.085] | 29 / 28 |
| `test_id`, p = 10% | +0.020 [−0.136, +0.179] | +0.043 / −0.006 / +0.024 | 35 / 11 / 44 | −0.015 [−0.100, +0.070] | 30 / 34 |
| `test_struct` | +0.065 [−0.058, +0.196] | +0.042 / +0.077 / +0.077 | 18 / 1 / 26 | −0.089 [−0.178, 0.000] | 3 / 15 |
| `test_large` | +0.245 [−0.041, +0.522] | +0.093 / +0.219 / +0.422 | 10 / 0 / 20 | −0.178 [−0.289, −0.067] | 2 / 18 |
| `test_xl` | +1.204 [+0.587, +1.862] | +2.322 / +0.808 / +0.481 | 1 / 0 / 11 | −0.111 [−0.362, +0.139] | 4 / 8 |

* On `test_id` the standardized effect is d_z = −0.03 (sign test p = 0.73, Wilcoxon p = 0.95).
* `nse` − `nearest` on `test_id`: +0.015 actions [−0.098, +0.132]; success within budget
  −0.063 [−0.152, +0.019].
* `nse` − `teacher(priv)`: +0.647 [+0.532, +0.774]. The privileged teacher is 2.3 times as
  efficient as any fair policy. That gap is exit knowledge and is not learnable.
* Variance: across model seeds the standard deviation of mean actions is 0.038; across
  mazes it is 0.65. The CI half-width of ±0.13 is maze variance. Detecting a 0.05
  difference at this spread needs roughly 600–700 test mazes, not 90.

No learned model outperforms the strongest fair classical baseline on any test set.

## 6. Behaviour cloning and DAgger, reported separately

Round 0 is behaviour cloning (BC) on teacher-driven states. DAgger is the validation-selected
later round. Difference = DAgger − BC, same seeds, same mazes.

| set | `nse` (privileged teacher): actions | `nse`: success within budget | `nse_im` (matched expert): actions |
|---|---|---|---|
| validation (selection data) | +0.013 [−0.089, +0.111] | +0.028 [−0.050, +0.111] | +0.008 [−0.032, +0.062] |
| `test_id`, p = 0 | −0.040 [−0.127, +0.046] | +0.044 [−0.030, +0.119] | +0.021 [0.000, +0.043] |
| `test_id`, p = 5% | −0.032 [−0.137, +0.073] | +0.015 [−0.056, +0.085] | +0.041 [−0.010, +0.103] |
| `test_id`, p = 10% | +0.018 [−0.100, +0.147] | −0.007 [−0.078, +0.059] | −0.015 [−0.064, +0.028] |
| `test_struct` | +0.039 [−0.071, +0.145] | −0.044 [−0.133, +0.037] | −0.008 [−0.054, +0.033] |
| `test_large` | −0.058 [−0.307, +0.187] | +0.122 [−0.033, +0.300] | +0.067 [−0.001, +0.152] |
| `test_xl` | **+0.566 [+0.061, +1.082]** | 0.000 [−0.250, +0.222] | +0.103 [−0.270, +0.444] |

* **Behaviour cloning works in complete unseen episodes.** `nse_bc` reaches the exit in
  99.6–100% of episodes on every test set, at 1.161 actions on `test_id`, level with the
  handcrafted policies. It does not exceed them.
* **DAgger did not help.** No interval excludes zero in DAgger's favour on any set. On
  51×51 mazes DAgger is worse (+0.566 actions; full-budget success 0.917 against 1.000),
  driven mainly by seed 0 (+1.47).
* On validation the mean over seeds gets worse with rounds: 1.191 (BC), 1.230, 1.278,
  1.249, 1.311.

Why DAgger had nothing to add (a diagnosis from the training log, not a tested claim):
* On teacher-driven states the student agrees with the teacher's top choice 89.3% of the
  time; the nearest-frontier rule alone gets 87.1%.
* On student-driven states the teacher's choice is predictable only 51–64% of the time,
  and the nearest rule gets within 1–2 points of the student. Off the teacher's path, the
  best frontier depends on where the exit is, which the student cannot see. The added
  labels are close to noise from the student's side.
* The round is then chosen on 60 validation mazes, where differences between rounds are
  smaller than the maze variance.

## 7. Memory (H3) and generalization (H4)

**Memory**, `test_id`:

| memory | learned policy | `utility_tuned` | `nearest` |
|---|---|---|---|
| persistent map | 1.129 (success 1.000) | 1.146 (1.000) | 1.114 (1.000) |
| last 30 steps | 2.116 (0.919) | 2.055 (0.900) | 1.825 (0.922) |
| current view only | 3.712 (0.717), two seeds | 4.305 (0.589) | 4.743 (0.567) |

* H3 is supported: full − 30-step = −0.986 [−1.338, −0.668]; full − current view =
  −2.583 [−3.152, −2.014].
* The handcrafted policies lose as much. The result shows that the *system* needs a
  persistent map. It does not show that the learned policy uses memory better than a rule.
* With the current view only, the learned policy is somewhat better than the rules
  (3.712 against 4.305 and 4.743). This comparison was not registered and has two seeds.
* M2 (recurrent memory) and M4 as a policy input were not implemented.

**Generalization**, `nse` − `utility_tuned` (table in §5):
* `test_struct` (room mazes, never trained on): success within budget −0.089 [−0.178, 0.000].
* `test_large` (31×31): −0.178 [−0.289, −0.067]. The interval lies below zero, so H4 is
  not supported.
* `test_xl` (51×51, 12 mazes): +1.204 actions [+0.587, +1.862]; full-budget success 0.917
  against 1.000 (limit −0.05).
* No advantage on any set.

Actions by maze size (`test_id` pooled over noise levels; one noise level for 31 and 51):

| size | `nearest` | `utility_tuned` | `nse` | `nse_bc` | `nse_im` | `teacher(priv)` |
|---|---|---|---|---|---|---|
| 9 | 0.914 | 0.907 | 0.839 | 0.927 | 0.873 | 0.582 |
| 15 | 1.127 | 1.169 | 1.183 | 1.076 | 1.164 | 0.395 |
| 21 | 1.088 | 1.160 | 1.152 | 1.216 | 1.197 | 0.419 |
| 31 | 1.119 | 0.897 | 1.142 | 1.200 | 0.908 | 0.306 |
| 51 | 1.680 | 1.247 | 2.451 | 1.885 | 1.515 | 0.289 |

* The matched-expert clone `nse_im` follows its expert to 31×31 (0.908 against 0.897) and
  falls behind at 51×51 (+0.268 [+0.070, +0.501]).
* `utility_tuned` is clearly ahead of `nearest` only on large mazes (success within budget
  on 31×31: +0.200 [+0.033, +0.367]).

## 8. Does the exit-aware teacher teach a placement shortcut? (post-hoc, validation only)

The generator puts the exit at least half the maximum path distance from the start. A
student of an exit-aware teacher could learn "go far from the start" and look clever.
Four checks, all on the 60 validation mazes.

**(a) What the teacher's labels contain.** On 1,184 teacher-driven decisions with at
least two candidates:
* the teacher's choice is the nearest frontier in 87.1%;
* it is the frontier farthest from the start in 59.5% — the nearest frontier is that one
  in 61.2%, so the teacher shows no extra preference for distance from the start;
* in the 153 decisions where the teacher differs from the nearest rule, its choice is
  farther from the start in 40.5% and closer in 36.6% (mean −0.28 cells).

**(b) How much the students use the distance-from-start inputs.** Replacing those three
inputs by their mean changes 3.4% of BC choices and 3.8% of DAgger choices.

**(c) `nse_nostart`: the same model trained without those inputs.** Trained post-hoc
exactly as registered, within a 20-minute cap (19 min 22 s used), never run on a test set.

| round | `nse_nostart` | `nse` | difference (paired, same seeds and mazes) |
|---|---|---|---|
| 0 (BC) | 1.225 | 1.191 | +0.034 [−0.041, +0.109] |
| 1 | 1.255 | 1.230 | +0.025 [−0.074, +0.129] |
| 2 | 1.219 | 1.278 | −0.059 [−0.172, +0.054] |
| 3 (seed 0 only) | 1.412 | 1.280 | +0.132 [−0.097, +0.376] |
| best of rounds 1–2 per seed | 1.212 | 1.223 | −0.011 [−0.107, +0.089] |

Limits: round 3 exists for one seed only, because the budget check stopped seeds 1 and 2
before it; the "best round" row selects on the mazes it is scored on, for both models
alike; `nse` had four DAgger rounds available at the freeze and `nse_nostart` at most three.

**(d) Moving the exit.** Same mazes and frozen models; the exit is re-drawn uniformly, or
only from the near half that the generator never uses.

| exit placement (mean distance fraction) | `nearest` | `utility_tuned` | same rule, w_far = 0 | `nse` | `nse_bc` |
|---|---|---|---|---|---|
| registered (0.74) | 1.289 | 1.212 | 1.216 | 1.204 | 1.191 |
| uniform (0.54) | 0.998 | 0.922 | 0.946 | 0.929 | 0.913 |
| near half (0.26) | 0.575 | 0.517 | 0.497 | 0.562 | 0.643 |

| gap | registered | near half | change in the gap |
|---|---|---|---|
| `nse_bc` − `nearest` | −0.099 [−0.270, +0.066] | +0.068 [−0.089, +0.240] | +0.166 [−0.017, +0.388] |
| `nse` − `nearest` | −0.086 [−0.255, +0.071] | −0.013 [−0.122, +0.078] | +0.072 [−0.109, +0.242] |
| `nse_bc` − rule with w_far = 0 | −0.025 [−0.182, +0.136] | +0.147 [+0.002, +0.312] | +0.172 [−0.030, +0.393] |
| `utility_tuned` − rule with w_far = 0 | −0.003 [−0.119, +0.114] | +0.020 [−0.014, +0.061] | +0.024 [−0.088, +0.154] |

With near exits the students' agreement with the teacher falls from 0.893 to 0.771 (BC)
and from 0.862 to 0.742 (DAgger), below the 0.849 that the nearest rule obtains.

**Reading.**
* The direction of every near-half result is what a placement prior predicts: the
  students lose their edge over the nearest rule and BC becomes worse than it.
* None of the changes in the gap excludes zero. One of the eight near-half comparisons
  does (`nse_bc` against the rule with w_far = 0), without correction for multiplicity.
* The prior is not carried by the distance-from-start inputs: removing them changes
  neither choices nor performance. If the students exploit placement, they do it through
  other inputs such as elapsed steps, explored area or unknown area around a candidate.
* The handcrafted w_far term, tuned on training mazes, is worth nothing measurable on
  validation (−0.003 [−0.119, +0.114]).
* **Verdict: a weak placement-dependent component is suggested and not established.**
  There is also no test advantage for it to explain: the learned policy does not beat
  the nearest rule under the registered placement either.

## 9. Failure modes

1. **Dead reckoning under silent slips.** One undetected slip rotates everything written
   to the map afterwards. Localization fails in 68% of episodes at 5% slips.
2. **Pose reset without map repair.** Loop-closure relocalization moves the agent in a map
   that stays wrong (§3).
3. **Aliased closures.** View-based verification passes them (1 rejection in 72 closures).
4. **Long episodes on large mazes.** On 51×51 mazes every `vo` policy has localization
   failures (8–28% of episodes). That is consistent with the false-alarm rate measured
   in §4 (2 in 2,460 turns) over episodes of 1,500–3,000 actions; the cause was not
   isolated. The privileged-teacher students revisit more (0.56 against 0.38) and
   reset their map more often (0.33 against 0.00 per episode for `utility_tuned`).
5. **DAgger drift.** Later rounds are worse on validation and on 51×51 (§6).
6. **No memory.** With the current view only, 28–43% of episodes fail.
7. **Clone error.** `nse_im` agrees with its expert on 99.3% of held-out decisions and
   still differs in closed loop: identical episodes on 61 of 90 test mazes, +0.024 actions
   [−0.042, +0.111] overall.
8. **Harness.** The belief buffer overflow that stopped the test (A2).

## 10. Data and compute

| item | amount |
|---|---|
| training mazes / validation mazes | 300 / 60 |
| labelled decisions, `nse`: BC → last DAgger round | 6,145 → about 53,500 |
| labelled decisions, `nse_im` | 11,604 → about 34,800 |
| ranker parameters | 22,721 |
| training wall-clock (CPU, 2 threads) | `nse` 22 min, `nse_im` 14 min, `nse_m30` 27 min, `nse_m0` 49 min for two seeds; 2 h limit reached |
| Gate A / baseline tuning | 14 min / 5 min |
| frozen test | 11,739 episodes, 19 min + 127 min wall-clock |
| post-hoc: `nse_nostart` / other diagnostics | 19 min / about 12 min |
| per-episode cost on `test_id` | `nearest` 0.05 s, `nse` 0.15 s, `dr+A4` 2.2 s |
| GPU | not used |

## 11. The fifteen questions

1. **Did Phase III meet its acceptance criteria?** No. Its primary comparison was
   supported with a small effect (A4 over B6: +0.011 map F1 [0.004, 0.019]), the
   exact-odometry safety bound failed (0.976 against 0.99), and H1–H5 were all falsified.
   §4 adds that its baseline set lacked a view-checked dead reckoning.
2. **Can the existing mapping system support navigation?** No. It is worse than dead
   reckoning (+0.516 actions) and far worse than the two-frame check (+1.403).
3. **Does learned mapping improve navigation over classical mapping?** No: +0.133
   [−0.038, +0.326] against analytic fusion, and both lose to dead reckoning.
4. **Can a neural policy learn useful exploration decisions?** It learns decisions as good
   as the handcrafted rules in distribution. It learns nothing beyond them.
5. **Does behaviour cloning work in complete unseen episodes?** Yes: at least 99.6%
   success on every test set, in-distribution efficiency equal to the rules.
6. **Does data aggregation improve closed-loop performance?** No. No gain anywhere; worse
   on 51×51 mazes.
7. **Does spatial memory improve navigation efficiency?** Yes for the system (H3). The
   learned policy does not use it better than a rule.
8. **How does performance change with maze size?** Rules stay near 0.9–1.2 actions per
   free cell up to 31×31. The privileged-teacher students degrade from 31×31 and fail in
   8% of 51×51 episodes with DAgger.
9. **Does the agent generalize to unseen structures?** It still reaches every exit in
   room mazes, with no advantage and a tendency to be worse within budget.
10. **What happens under localization uncertainty?** With the view check, almost nothing:
    1.114 actions at 5% slips, 1.084 at 10%. Without it, dead reckoning needs 2.0–2.8 and
    loop-closure variants more.
11. **Which models outperform the strongest fair classical baseline?** None.
12. **How much data and compute?** §10. Minutes of CPU per model.
13. **Main failure modes?** §9.
14. **Which ML components make a measurable contribution?** None improves navigation over
    non-learned alternatives. The frontier ranker matches a hand rule. The Phase I–III
    encoder and fusion head have a measurable negative contribution here.
15. **What remains unsolved?** A benchmark in which learned mapping is needed; a learned
    policy that beats frontier rules; map repair after a detected error; exploration at
    51×51 and above; everything in "unexecuted" below.

## 12. Classification of findings

**Confirmed positive**
* Persistent spatial memory is necessary for efficient navigation (H3, system level).
* Frontier-based navigation with a belief map reaches the unknown exit in 100% of
  in-distribution test mazes, about 2.3 times the action count of an exit-aware teacher.
* Behaviour cloning of a frontier ranker runs complete unseen episodes at the level of
  handcrafted rules, including under 10% turn slips.
* A two-frame view comparison removes the registered odometry noise (pose error ≥ 2 cells
  in 1.1% of test episodes; actions equal to the true-pose agent).

**Confirmed negative**
* Learned mapping does not help navigation; it hurts (H1).
* View-based closure verification does not reduce localization failures (H5).
* The learned policy does not transfer to larger mazes at parity; it is worse (H4).
* DAgger did not improve on behaviour cloning, and is worse on 51×51 mazes.
* The Phase II–IV noise model does not require learned mapping (post-hoc, §4).

**Inconclusive**
* H2: learned against handcrafted exploration in distribution (difference within ±0.13).
* Whether the students exploit the exit-placement rule (§8): suggested, not established.
* Learned against handcrafted policies without memory (two seeds, not registered).
* Whether `utility_tuned` or `nearest` is the stronger rule in distribution.

**Engineering achievements**
* A partially observable navigation environment with an agent-visible / privileged split,
  a belief map with frontier extraction, a BFS planner and six pose-tracking variants.
* An online version of the Phase III mapper, tested equal to the offline one.
* A frozen, hash-checked, resumable single test evaluation with a registered report.
* A post-hoc script that cannot open a test set.
* Four-panel comparison replays (`artifacts/phase4_replay_val57.png`; the GIF of the same
  episode is git-ignored).

**Unexecuted**
* `nse_nostart` on the test sets (A1); `nse_m0` seed 2 (A1).
* Reinforcement-learning fine-tuning, recurrent memory (M2), curriculum comparison.
* Uncertainty-aware frontier scoring (third arm of the uncertainty study).
* Stress runs on `dev_struct` and `dev_large` beyond cost profiling.
* A view-checked dead-reckoning baseline on Phase II–III protected data (sets are spent).
* An agreement-rate turn check inside the agent (measured offline only, §4).

**Future hypotheses** (untested)
* With translation noise or noisy cell codes, two-frame checks fail and place recognition
  becomes necessary for navigation.
* Map repair (re-writing the map after a closure) turns loop closures from harmful to useful.
* A ranker that sees the whole belief map, not 5×5 patches, can beat frontier rules in
  mazes with learnable structure (rooms, repeated geometry, landmarks tied to the exit).
* The students' small deviations from the nearest rule are tuned to far exits.

## 13. Preparation for Phase V (recommendations only; nothing is implemented)

The failures above point at the benchmark before they point at the models.

1. **Make the noise unobservable from two frames.** Add silent forward-move failures
   (6.3% of moves are already ambiguous), label noise in visible cells, and a forward-only
   field of view. Re-run §4's check as an acceptance test: the benchmark is ready when a
   two-frame check no longer matches the true pose.
2. **Put a view-checked dead reckoning into every mapping comparison** as a mandatory
   baseline.
3. **Remove the exit-placement prior** (uniform placement), or vary it and report it.
4. **Size the test for the effect.** Maze variance is 0.65 actions; 600–700 mazes are
   needed to resolve a 0.05 difference. Episodes cost 0.05–0.15 s, so this is affordable.
5. **Replace pose reset by map repair** before asking again whether learned place
   recognition helps navigation.
6. **Give a learned policy something to learn**: environments where the exit correlates
   with observable structure, and inputs that cover the whole map.
7. **Keep** the registered protocol, the frozen resumable test and the post-hoc guard.

## 14. Files

| file | content |
|---|---|
| `docs/phase4_frozen.json` | frozen selections and hashes |
| `docs/phase4_gate_a.json`, `docs/phase4_baseline_selection.json` | validation selections |
| `docs/phase4_train_log.csv` | every training round (validation metrics) |
| `docs/phase4_test_analysis.json`, `docs/phase4_test_tables.md` | registered decision rules and tables |
| `docs/phase4_paired_test.json` | paired episode-level statistics on the test results |
| `docs/phase4_posthoc_analysis.json` | all post-hoc results (§4, §8) |
| `artifacts/phase4_test.png` | success-versus-budget curves and per-set actions |
| `artifacts/phase4_replay_val57.png`, `artifacts/phase4_replay_val42.png` | comparison replays on validation mazes |
| `experiments/phase4/` (git-ignored) | per-episode CSVs, checkpoints, logs |
