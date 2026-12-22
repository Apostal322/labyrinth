# LABYRINTH Phase III — results

Protocol and decision rule: [PHASE_III_PROTOCOL.md](PHASE_III_PROTOCOL.md) (frozen before
training; amendments B1–B3). Diagnosis and design: [PHASE_III_DESIGN.md](PHASE_III_DESIGN.md).

Branch `phase3-reliability`, based on `06ef854`. Dataset `data/labyrinth_v3`, protected
manifest SHA-256 `f092cc76…c22d` (`docs/phase3_protected_manifest.json`).

Source tables:
* `experiments/phase3/protected/{pair_metrics,map_metrics,map_per_maze}.csv`
* `experiments/phase3/protected/analysis.json` (decision rule and hypothesis tests)
* `experiments/phase3/protected/long_gap_ap.json` (AP by revisit gap)
* `experiments/phase3/protected/report_tables.md`
* `experiments/phase3/dev_summary.txt`, `experiments/phase3/frozen.json`
* figure: `artifacts/phase3_protected.png`

Everything below marked **protected** was computed once, after `frozen.json` was written
(2026-11-09 19:34), with frozen models, thresholds and settings. Learned methods are the mean
of 3 seeds; model seed k uses Phase I encoder seed k. Confidence intervals are 95% paired
maze bootstraps (2000 resamples) on per-maze map pair F1. "Setting E" means every method
receives the same online-estimated slip rate; no method sees privileged state.

Names: **A4** = final neural candidate (B6 log-odds + bounded, gated learned residual,
6,018 parameters); **B6** = strongest fair non-learned baseline (analytic one-slip
likelihood + Platt-scaled vision); **A1** = Phase II architecture retrained on Phase III
data; **B1** = dead reckoning; **B5** = Phase II probabilistic fusion.

## Bottom line

* **The primary comparison is supported, with a small effect.** On `pt_id_p05`, A4 builds
  better maps than B6: pair F1 **0.630 vs 0.619**, difference **+0.011 [0.004, 0.019]**,
  d_z = 0.37, better on 58% of mazes and worse on 23%. All five pre-registered conditions
  hold, including the safety ones.
* **The co-primary exact-odometry safety bound fails.** With perfect odometry, A4 reaches
  **0.976** against the bound of 0.99 (dead reckoning = 1.000). 46 of 60 mazes fall below 0.99.
* **All five hypotheses H1–H5 are falsified by their registered criteria.** Two of them
  (H3, H5) contain a real positive effect that is cancelled by a registered cost clause.
* **Long horizons remain unsolved.** On trajectories of up to 4000 steps, every fusion
  method, learned or not, builds worse maps than dead reckoning by pair F1, and A4 is worse
  than both B6 and its own short-trajectory ablation.
* **Net result of the phase:** a slightly better and much more seed-stable fusion head than
  Phase II, a properly isolated evaluation, and a clear list of what did *not* work. It is
  not a robust learned mapper.

## 1. Primary comparison (protected, `pt_id_p05`, setting E, 60 mazes)

| | A4 (final) | B6 (baseline) | difference A4 − B6 |
|---|---|---|---|
| map pair F1 | 0.630 | 0.619 | **+0.011 [0.004, 0.019]**, d_z 0.37 |
| loop-closure precision | 0.957 | 0.952 | +0.004 |
| loop-closure recall | 0.495 | 0.488 | +0.007 |
| false merges per maze | 0.92 | 1.00 | −0.08 [−0.17, −0.006] |
| collapsed mazes | 0 | 0 | 0 |

| pre-registered condition | result |
|---|---|
| 1. CI lower bound > 0 | pass (0.004) |
| 2. false merges increase ≤ 0.5 per maze | pass (−0.08) |
| 3. closure precision drop ≤ 0.02 | pass (+0.004) |
| 4. closure recall ≥ 0.20 | pass (0.495) |
| 5. collapsed mazes do not increase | pass (0 vs 0) |

**Seeds.** The per-seed difference is positive for all three seeds but uneven: +0.005,
+0.002, +0.025. Most of the pooled gain comes from seed 2, where the baseline's visual
encoder is weakest (B6 per-seed F1 0.625 / 0.626 / 0.608; A4 0.630 / 0.627 / 0.633).

**Variance.** Seed standard deviation of A4's mean F1 is 0.003; the standard deviation
across mazes is 0.18. The uncertainty is dominated by which mazes are drawn, which is what
the paired maze bootstrap measures.

**Size in context.** Phase II reported +0.021 over B5. The margin halved because the
baseline is stronger now, not because the model is worse: on the same split A4 beats B5 by
+0.016 [0.002, 0.030].

## 2. Exact-odometry safety (protected, `pt_id_p00`, setting E) — failed

| | map pair F1 | closure precision | closure recall |
|---|---|---|---|
| B1 dead reckoning | 1.000 | 1.000 | 1.000 |
| B6 | 0.985 | 1.000 | 0.973 |
| A4 | **0.976** (seeds 0.983 / 0.982 / 0.963) | 0.9996 | 0.956 |

* Bound: A4 ≥ B1 − 0.01 = 0.99. **Not met**: A4 − B1 = −0.024 [−0.029, −0.020].
* A4 is also worse than B6 here: −0.010 [−0.012, −0.007].
* The loss is missed closures, not wrong ones: precision stays at 1.0.
* The analytic baseline misses the bound as well, so the learned residual is not the only cause.
  On dev, both models nearly meet it when the true slip rate is given (setting K: A4 0.996,
  B6 0.998). The gap therefore comes mainly from the online estimate being slightly above
  zero when the truth is zero (mean p̂ ≈ 0.006 on `dev_p00`). Setting K was not run on
  `pt_id_p00`, so this explanation rests on dev data only.
* This failure was visible on dev before the freeze (A4 0.974). I chose not to tune further
  against the bound on dev; the protected result confirms the dev result.

## 3. Hypotheses

| | claim | protected evidence | verdict |
|---|---|---|---|
| H1 | structured prior beats learning motion reliability from scratch | A4 vs A1 on `pt_id_p05`: 0.630 vs 0.632, **−0.002 [−0.014, 0.010]** | **falsified** (tie) |
| H2 | length-aware training + structured features generalise to long horizons | `pt_long_p05`: vs A1 **+0.018 [0.011, 0.026]**; vs short-only ablation **−0.009 [−0.012, −0.005]**; AP in gap bins ≥ 400 not improved over A1 (−0.011, −0.001) | **falsified** |
| H3 | online reliability estimate beats a fixed one | `pt_var`: E vs F **+0.167 [0.132, 0.206]**; `pt_id_p00`: E vs B1 **−0.024** (limit −0.01) | **falsified** by the safety clause |
| H4 | two-observation confirmation reduces false merges | `pt_id_p05`: false merges −0.017 per maze [−0.05, 0.00]; F1 −0.002 [−0.004, −0.0004] | **falsified** (no reduction) |
| H5 | augmentation-trained CNN improves appearance robustness without hurting in-distribution | `pt_app_p05` **+0.067 [0.054, 0.081]**; `pt_id_p05` **−0.015 [−0.021, −0.010]** (limit −0.01) | **falsified** by the cost clause |

Notes on each:

* **H1.** The analytic prior clearly helps pair ranking (AP 0.935 vs 0.885, recall@1 0.677
  vs 0.529 on `pt_id_p05`) but that does not carry over to the map built at a calibrated
  threshold. What the prior does buy is stability: A1's per-seed F1 ranges 0.602–0.656
  (sd 0.027), A4's 0.627–0.633 (sd 0.003).
* **H2.** The automated flag in `scripts/phase3_report.py` initially tested only the map-F1
  CI against A1 and reported "not falsified". The protocol also requires an improvement in
  the gap ≥ 400 bins. I corrected the flag to the registered text; it made the verdict
  stricter. No other number changed (`analysis_before_h2_flag_fix.json` is kept).
* **H3.** The E-vs-F map-F1 gap is inflated: thresholds were calibrated under setting E
  only, so scores under F and K sit on a different scale. The same confound makes "known p"
  (K, 0.622) look worse than "estimated p" (E, 0.709) on `pt_var`. The threshold-free
  evidence is smaller: pair AP E 0.937, K 0.934, F 0.920. A fixed 5% assumption is,
  however, clearly harmful at p = 0 (`pt_id_p00`: F 0.637, AP 0.985 vs 1.000).
* **H4.** Confirmation changes almost nothing; accepted-but-wrong closures were already rare.
* **H5.** The robustness gain is large and also holds under heavier sensor noise
  (`pt_app_noisy_p05`: +0.149 [0.122, 0.178]). The in-distribution cost exceeded the
  registered tolerance by 0.005 and came with more false merges (+0.28 per maze).

## 4. Robustness (protected, setting E): A4 against the baselines

Win = CI above 0, loss = CI below 0, tie = CI includes 0.

| split | A4 | B6 | B1 | A4 − B6 [CI] | vs B6 | A4 − B1 [CI] | vs B1 |
|---|---|---|---|---|---|---|---|
| `pt_id_p00` | 0.976 | 0.985 | 1.000 | −0.010 [−0.012, −0.007] | loss | −0.024 [−0.029, −0.020] | loss |
| `pt_id_p01` | 0.849 | 0.852 | 0.830 | −0.003 [−0.007, 0.002] | tie | +0.019 [0.002, 0.037] | win |
| `pt_id_p03` | 0.725 | 0.721 | 0.697 | +0.004 [−0.001, 0.010] | tie | +0.028 [0.010, 0.047] | win |
| `pt_id_p05` | 0.630 | 0.619 | 0.561 | +0.011 [0.004, 0.019] | win | +0.069 [0.050, 0.087] | win |
| `pt_id_p10` | 0.481 | 0.455 | 0.385 | +0.026 [0.017, 0.035] | win | +0.096 [0.078, 0.114] | win |
| `pt_id_p15` | 0.384 | 0.345 | 0.298 | +0.038 [0.029, 0.048] | win | +0.086 [0.064, 0.107] | win |
| `pt_struct_p05` (rooms) | 0.481 | 0.473 | 0.412 | +0.008 [0.004, 0.012] | win | +0.069 [0.051, 0.086] | win |
| `pt_flip_q05` (moved-flag noise) | 0.603 | 0.604 | 0.593 | −0.001 [−0.005, 0.003] | tie | +0.010 [−0.013, 0.031] | tie |
| `pt_var` (0% then 10%) | 0.709 | 0.712 | 0.630 | −0.003 [−0.006, 0.000] | tie | +0.079 [0.058, 0.102] | win |
| `pt_app_p05` (unseen themes) | 0.435 | 0.419 | 0.536 | +0.015 [0.008, 0.022] | win | −0.101 [−0.139, −0.066] | loss |
| `pt_app_noisy_p05` | 0.336 | 0.325 | 0.579 | +0.011 [0.004, 0.018] | win | −0.243 [−0.290, −0.198] | loss |
| `pt_long_p01` | 0.435 | 0.463 | 0.454 | −0.027 [−0.036, −0.019] | loss | −0.019 [−0.032, −0.006] | loss |
| `pt_long_p05` | 0.124 | 0.129 | 0.148 | −0.005 [−0.008, −0.002] | loss | −0.024 [−0.033, −0.017] | loss |

**Against B6:** 6 wins, 4 ties, 3 losses. **Against dead reckoning:** 7 wins, 1 tie, 5 losses.

The learned residual helps most where odometry is least reliable (the gain grows from
+0.004 at 3% to +0.038 at 15% slips) and hurts where odometry is exact or trajectories are
very long.

### 4.1 Long horizons

| `pt_long_p05` (24 mazes, up to 4000 steps) | map F1 | closure precision | closure recall | false merges per maze |
|---|---|---|---|---|
| B1 dead reckoning | **0.148** | 0.522 | 0.284 | 357 |
| A4-short (trained on short trajectories only) | 0.132 | 0.930 | 0.248 | 25.9 |
| B6 | 0.129 | 0.931 | 0.243 | 25.0 |
| A4 | 0.124 | 0.935 | 0.238 | 22.8 |
| A1 | 0.106 (seeds 0.136 / 0.081 / 0.102) | 0.933 | 0.210 | 20.6 |

Pair AP by revisit gap on `pt_long_p05` (seed mean):

| gap (steps) | A4 | A4-short | A1 | B6 | vision only |
|---|---|---|---|---|---|
| 20–60 | **0.975** | 0.968 | 0.932 | 0.968 | 0.691 |
| 60–150 | **0.877** | 0.862 | 0.800 | 0.861 | 0.670 |
| 150–400 | **0.717** | 0.703 | 0.687 | 0.704 | 0.678 |
| 400–1000 | 0.623 | 0.609 | 0.634 | 0.642 | **0.660** |
| ≥ 1000 | 0.595 | 0.592 | 0.596 | 0.635 | **0.639** |

* Below 400 steps the fusion models beat vision by a wide margin and A4 is the best.
* Beyond 400 steps odometry carries no information, and **every learned head is worse than
  the visual score it is given**. B6 comes close to vision because its odometry term vanishes
  analytically. The Phase II failure mode (learned motion signal hurting at long gaps) is
  reduced but not removed.
* Dead reckoning's higher pair F1 is bought with about 15 times more false merges; the
  fusion maps are fragmented but rarely wrong. Which of the two is more useful depends on
  the downstream task. Phase IV tests that directly.
* Length-aware training did not help: the short-only ablation is better on both long splits
  (`pt_long_p01`: 0.468 vs 0.435).

### 4.2 Appearance shift (unseen colours and textures)

| | `pt_id_p05` | `pt_app_p05` | `pt_app_noisy_p05` |
|---|---|---|---|
| B1 dead reckoning | 0.561 | 0.536 | 0.579 |
| A4 (frozen GRU encoder, final) | 0.630 | 0.435 | 0.336 |
| A4@cnn (frozen Phase I CNN) | 0.650 | 0.534 | 0.402 |
| A4@cnn_aug (augmentation-trained CNN) | 0.635 | **0.601** | 0.551 |

* With the frozen encoders, fusion is worse than ignoring vision altogether.
* Augmentation recovers most of the loss. `A4@cnn_aug` is the only variant above dead
  reckoning on `pt_app_p05`; that particular comparison was not registered and has no CI.
* The single-frame CNN encoder scores higher than the GRU encoder inside A4 on all three
  splits (seed means; this comparison was not registered and has no CI). The GRU was frozen as the primary encoder before this was known, so the final candidate is
  not the best configuration evaluated. This is reported, not acted on.
* The reliability estimator attributes weaker visual matches to slips under unseen themes.
  On dev, its end-of-trajectory estimate is 0.056–0.061 on `dev_app_p05` against
  0.034–0.040 on `dev_p05`, with the same true rate of 0.05. It cannot tell a degraded
  camera from degraded odometry.

### 4.3 False merges

| false merges per maze | A4 | B6 | B1 |
|---|---|---|---|
| `pt_id_p00` | 0.02 | 0.00 | 0.00 |
| `pt_id_p05` | 0.92 | 1.00 | 11.67 |
| `pt_id_p15` | 1.58 | 1.29 | 21.33 |
| `pt_struct_p05` | 5.12 | 4.97 | 41.44 |
| `pt_app_p05` | 1.12 | 1.02 | 12.27 |
| `pt_long_p05` | 22.75 | 24.96 | 357.42 |

* Both fusion methods cut false merges by roughly a factor of ten against dead reckoning,
  at every noise level above zero. Map collapse is 0 on every protected split.
* A4 and B6 are within 0.3 false merges per maze of each other everywhere except the long
  splits, where A4 has fewer.
* Repeated geometry (rooms) remains the hardest case for false merges.

### 4.4 Uncertainty and calibration

* ECE on genuine-revisit pairs, `pt_id_p05`: A4 0.022, B6 0.036, A1 0.034, B5 0.040.
* ECE stays ≤ 0.035 for A4 across the noise sweep and rises to 0.06–0.08 on the shifted
  splits (appearance, rooms, moved-flag noise, long horizons). The short-only ablation is badly calibrated on long trajectories
  (0.190).
* Reliability estimator, mean absolute error on dev (3 encoder seeds): 0.006 at p = 0,
  0.007 at 1%, 0.030 at 5%, 0.056 at 10%, 0.044 on `dev_var`. It is accurate when odometry
  is good and underestimates high slip rates on short trajectories.

## 5. Development-stage results (not confirmatory)

From `experiments/phase3/dev_summary.txt`:

* `dev_p05`, setting E, map F1: A1 0.602, A2 0.603, A3 0.601, A4 0.608, B5 0.590, B6 0.595,
  B1 0.533. A4 and B6 were selected here.
* `dev_p00`, setting E: A1 0.990, A2 0.982, A3 0.977, A4 0.974, B6 0.980, B5 0.942.
* `dev_long_p05`: A1 0.195, A4 0.217, A4-short 0.224, B6 0.220, B1 0.236.
* H5 on dev: `dev_app_p05` 0.532 → 0.546, `dev_p05` 0.623 → 0.601.

The protected results agree with dev: A4 above B6 at 5% slips, A1 and A4
indistinguishable, the same safety failure, the same long-horizon ordering
(B1 > A4-short > B6 > A4 > A1) and the same sign for H5. The dev differences were within
seed noise; the protected set, with paired maze statistics, resolves them.

## 6. Answers to the Phase III questions

1. **What caused the NSFN's long-horizon failure?** Motion features far outside the
   training range, a learned monotone "longer gap ⇒ less likely" penalty that extrapolates,
   and visual retrieval failure (the true place ranked first for only 40% of revisits). Not
   calibration and not activation saturation. Details in the design document.
2. **Does an analytic motion prior improve learned fusion?** At pair level yes (AP +0.05,
   recall@1 +0.15 over A1). At map level no (−0.002 [−0.014, 0.010]). It makes training
   ten times more stable across seeds.
3. **Does the new model beat the strongest fair non-learned baseline?** Yes on the primary
   split, by +0.011 [0.004, 0.019], with all safety conditions met. Not uniformly: 6 wins,
   4 ties, 3 losses over 13 protected splits.
4. **Does the improvement persist across seeds?** In sign, yes (3 of 3). In size, no:
   +0.005, +0.002, +0.025.
5. **Does the model degrade exact-odometry mapping?** Yes. 0.976 against 1.000; the
   registered bound is missed.
6. **Does it reduce false loop closures?** Marginally against B6 (−0.08 per maze), about
   tenfold against dead reckoning. The confirmation mapper adds nothing.
7. **Does it generalise to longer trajectories?** No. It loses to B6, to its short-only
   ablation and to dead reckoning.
8. **Does it handle unseen appearance?** Not with frozen encoders (−0.10 and −0.24 against
   dead reckoning). An augmentation-trained CNN recovers +0.067 and +0.149, at a small
   in-distribution cost.
9. **Which components have measurable value?**
   * online reliability estimation instead of a fixed assumption: large at p = 0
     (0.976 vs 0.637), smaller and partly confounded elsewhere;
   * the bounded learned residual over the analytic model: +0.011 at 5% slips, growing with noise;
   * visual augmentation: +0.067 under appearance shift;
   * the one-slip analytic term: better pair ranking than B5 (AP 0.922 vs 0.852), little at
     map level (0.619 vs 0.614);
   * no measurable value: two-observation confirmation, length-aware training.
10. **Computational cost.** Fusion heads have about 6k parameters and train in 3–47 s each
    on CPU. Scoring A4 costs about 3–5 times the analytic baseline (10–15 s vs 4–5 s for 60
    short mazes; 510–1070 s vs 130–200 s for 24 long mazes, on a shared 4-core CPU). The
    resumed part of the protected evaluation took 2 h 31 min for four splits. No GPU was
    needed for the fusion work; the three augmented CNNs were trained on the GTX 1050 Ti.
11. **Are the maps reliable enough for navigation?** Not established. At 5% slips closures
    are precise (0.87–0.96) but cover only 20–60% of revisits, and coverage is a quarter on
    long trajectories. The optional planner-on-estimated-map diagnostic was
    not run in Phase III. Phase IV's first experiment measures whether these maps help an
    agent reach an unknown exit, against dead reckoning and a simple consecutive-view check.
12. **What next?** See section 8.

## 6a. Tests

`pytest tests` for Phases I–III on 2026-11-10: **101 passed, 2 deselected** (`gpu`/`slow`
markers, excluded by default), 106 s, CPU. Log: `experiments/phase3/pytest_phase3_close.log`.
The run includes `tests/test_phase3_e2e.py` (the full pipeline on a tiny synthetic dataset
and the protected-split guard). GPU-marked tests were not run.

## 7. Findings by status

**Confirmed (protected, CI excludes 0)**
* A4 > B6 on in-distribution mazes at ≥ 5% slips, on rooms, and under unseen themes.
* Fusion (A4 or B6) > dead reckoning at 1–15% slips, with about ten times fewer false merges.
* Augmentation-trained CNN > frozen CNN under appearance shift.
* A4 > A1 on long trajectories, and far more stable across seeds.

**Negative (protected)**
* Exact-odometry bound missed (A4 and B6).
* H1: no map-level gain from the structured prior over learning from scratch.
* H2: no long-horizon generalisation; length-aware training does not help.
* H4: confirmation does not reduce false merges.
* Frozen-encoder fusion is worse than dead reckoning under appearance shift.
* Beyond a 400-step gap, learned fusion ranks pairs worse than vision alone.

**Inconclusive**
* H3's size: E beats F on `pt_var`, but the map-F1 gap is confounded by E-only threshold
  calibration; the threshold-free gap is 0.017 AP.
* Whether the p = 0 shortfall is entirely the estimator's: supported on dev (setting K), not
  measured on protected data.
* Whether `A4@cnn_aug` beats dead reckoning under appearance shift (0.601 vs 0.536, no CI).

**Not executed**
* The optional navigation-readiness diagnostic (planner on estimated maps).
* A2 and A3 on protected data (only the frozen final, baseline and controls were evaluated).
* Setting K on `pt_id_p00`; per-threshold calibration for settings F and K.
* Separating aliasing from positive-set composition in the long-gap vision decline.
* CUDA execution of the fusion heads (CPU only; they are tiny).

**Engineering limitations**
* Map construction is offline and O(T²) in memory for the similarity matrix; long
  trajectories are slow.
* The protected evaluation was interrupted once and resumed through the built-in path
  (amendment B3). The one split seed evaluated in both runs produced identical numbers.
* Deterministic baselines (B0, B1) are logged once per reliability setting in
  `map_metrics.csv`; the duplicate rows are identical and do not affect paired means.
* The protected sets are now spent. Any design change motivated by these results needs new ones.

## 8. What should be investigated next

1. **Whether map quality matters downstream.** Dead reckoning has higher pair F1 on long
   trajectories but about fifteen times more false merges. Only a task can say which error
   is worse.
2. **Safety at p = 0** through a hard fallback: when the estimated slip rate is
   indistinguishable from zero, use dead reckoning exactly.
3. **Long gaps:** make the residual vanish with the analytic odometry term, so that fusion
   can never rank below vision; and improve retrieval itself, which is the binding limit.
4. **Separating visual from motion degradation** in the reliability estimate.
5. **Encoder choice:** the single-frame CNN, with augmentation, should replace the GRU as
   the default visual front end in any new protected study.
