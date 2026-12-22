# LABYRINTH Phase II — results

Protocol: [PHASE_II_DESIGN.md](PHASE_II_DESIGN.md). It was frozen before training, apart
from amendments A1–A3, all made before any NSFN was trained.

Branch `phase2-sensor-fusion`, based on `d4bbbea`. The dataset is `labyrinth_v2` (version
in `data/labyrinth_v2/dataset.json`).

Source tables:
* `experiments/phase2/test/{pair_metrics,map_metrics,map_per_maze}.csv`
* `experiments/phase2/primary_comparison.json`
* `experiments/phase2/secondary_comparisons.csv`
* `experiments/phase2/report_tables.md`

Learned methods are reported as mean ± std over **3 seeds**. Seed k of the NSFN uses Phase I
encoder seed k. All parameters, thresholds and the choice of "strongest baseline" come from
`val_p05`. Test splits were evaluated once, with frozen settings.

## Bottom line

* **H1 (primary) is supported, but the effect is modest and has a small safety cost.**
  * On `test_id_p05`, the NSFN builds better maps than the strongest equally informed
    non-learned fusion: per-maze pair F1 **0.624 vs 0.603**, paired difference **+0.021
    [95% CI 0.012, 0.030]**, d_z = 0.58, NSFN better on 67% of mazes.
  * Collapse frequency is 0 for both, so the pre-registered criterion is met.
  * The NSFN pays for its extra recall with **slightly more false merges**: +0.44 per maze
    [0.26, 0.64]. Its closure precision is 0.918 vs 0.932 (difference CI −0.023 to −0.006).
* **The gain is not robust.** Gate 4 fails in three places:
  * with exact odometry, dead reckoning is perfect and every fusion method is worse;
  * under unseen visual themes the NSFN only ties dead reckoning;
  * on long trajectories the NSFN loses to both the hand-specified fusion and dead
    reckoning. The cause was identified: the learned motion branch extrapolates poorly
    beyond the training range of elapsed time and turn counts.
* **The robust finding is fusion itself, learned or not.**
  * Every odometry+vision fusion eliminates the Phase I failure mode. Map collapse is 0 on
    every test split, and false merges drop from 28–37 per maze (vision only) to about 1.5–2.
  * Dead reckoning is beaten at every noise level ≥ 3%.

## 1. Gate 1 — evaluation validity (passed)

| check | result |
|---|---|
| injected slip rate vs target | 0.96 / 2.9 / 4.9 / 10.1% for targets 1 / 3 / 5 / 10% (train splits); 14.7% for target 15% (test_id_p15) |
| injected vs native simulator, 5%, 15×15 mazes | slip rate 4.86% vs 5.05%; mean final drift 20.2 vs 21.7 cells; heading wrong 62% vs 64% of frames |
| B0 (exact odometry, privileged) = oracle | pair F1 1.000 on all 13 splits |
| B1 at p = 0 | 1.000; then 0.838 / 0.682 / 0.534 / 0.420 / 0.305 at 1 / 3 / 5 / 10 / 15% |
| genuine-revisit labels, dt-matched negatives, no privileged fields in inputs, split isolation | tests in `tests/test_phase2_data.py` |
| collapsed maps cannot score as precise | regression test retained, plus new collapse/fragmentation tests |

Genuine revisits (dt ≥ 20 and departure ≥ 3) per split:

| split | arrivals | with an earlier same-cell visit | genuine |
|---|---|---|---|
| val_p05 | 5,955 | 2,457 | 1,467 |
| test_id_p05 | 6,103 | 2,575 | 1,541 |
| test_struct_p05 | 8,168 | 3,234 | 2,067 |
| test_size_p05 | 18,689 | 8,109 | 5,596 |
| test_long_p05 | 18,432 | 13,339 | 12,174 |

Essentially every revisit with dt ≥ 20 also satisfies the departure criterion.

**Why odometry alone is not enough at 5%.** Over a typical genuine revisit (median 58 steps
and about 28 commanded turns), at least one turn slips in most cases. Only **27%** of
genuine revisits keep zero dead-reckoned displacement, against 0.2% of negatives.

## 2. Pair benchmark (test_id_p05, genuine revisits + dt-matched hard negatives)

| method | information | AP | AUROC | R@1 | ECE | Brier |
|---|---|---|---|---|---|---|
| V-cnn | vision | 0.647 ± 0.014 | 0.887 | 0.331 | – | – |
| V-gru | vision | 0.680 ± 0.016 | 0.894 | 0.310 | – | – |
| Gated-cnn-r0 (B3) | odo + vision | 0.490 | 0.636 | 0.285 | – | – |
| Prob-cnn (B5) | odo + vision | 0.807 ± 0.010 | 0.917 | 0.451 | **0.021** | 0.103 |
| Prob-gru (B5) | odo + vision | 0.817 ± 0.009 | 0.922 | 0.441 | 0.032 | 0.103 |
| LF-gru (linear, learned) | odo + vision | 0.824 ± 0.009 | 0.925 | 0.440 | 0.069 | 0.109 |
| **NSFN** (GRU) | odo + vision | **0.878 ± 0.006** | **0.948** | 0.501 ± 0.024 | 0.049 | **0.090** |
| NSFN-cnn | odo + vision | **0.886 ± 0.001** | **0.952** | **0.537 ± 0.009** | 0.051 | 0.088 |
| NSFN-varied | odo + vision | 0.875 ± 0.006 | 0.947 | 0.487 | 0.043 | 0.091 |

Notes:
* The gated scorer's pair AP is low by design: a hard gate assigns −∞ outside it, which
  ranks poorly, yet it maps well.
* Calibration is measured on 1:3 pairs, not the deployment base rate. The hand-specified
  likelihood (B5) is the best calibrated; the NSFN over-predicts slightly in the 0.3–0.8
  range (`artifacts/phase2_reliability.png`).
* Short-range revisits (diagnostic only) are easy for every fusion method (AP 0.99+).

## 3. Mapping — primary split test_id_p05 (safe operating point)

| method | F1 | closure P | closure R | false merges / maze | collapse | fragmentation | worst-decile F1 |
|---|---|---|---|---|---|---|---|
| B0 exact odometry (PRIVILEGED) | 1.000 | 1.000 | 1.000 | 0 | 0 | 0 | 1.000 |
| B1 dead reckoning | 0.534 | 0.626 | 0.518 | 13.3 | 0 | 0.312 | 0.292 |
| V-gru (vision only) | 0.263 ± 0.032 | 0.245 | 0.270 | 36.1 | 0.017 | 0.414 | 0.125 |
| Gated-cnn-r0 (B3) | 0.605 ± 0.011 | 0.908 | 0.472 | 2.04 | 0 | 0.352 | 0.362 |
| Prob-cnn (B5) | 0.613 ± 0.008 | 0.934 | 0.475 | 1.43 | 0 | 0.347 | 0.354 |
| **Prob-gru (B5; strongest fair non-learned, chosen on val)** | 0.603 ± 0.011 | 0.932 | 0.468 | 1.47 | 0 | 0.355 | 0.333 |
| LF-gru (learned linear control) | 0.579 ± 0.010 | 0.926 | 0.441 | 1.51 | 0 | 0.374 | 0.302 |
| **NSFN** | **0.624 ± 0.014** | 0.918 | **0.497** | 1.91 | 0 | **0.330** | 0.347 |
| NSFN-varied | **0.629 ± 0.009** | 0.917 | 0.504 | 1.96 | 0 | 0.326 | 0.352 |

**Pre-registered primary comparison** (NSFN vs Prob-gru, per-maze F1 averaged over seeds,
60 mazes, 2000-sample maze bootstrap):

| | NSFN | Prob-gru | difference [95% CI] |
|---|---|---|---|
| pair F1 | 0.624 | 0.603 | **+0.021 [0.012, 0.030]**, d_z = 0.58 |
| false merges / maze | | | +0.44 [0.26, 0.64] (worse) |
| closure precision | 0.918 | 0.932 | −0.014, CI [−0.023, −0.006] (worse) |
| collapse frequency | 0.000 | 0.000 | no change |

*Secondary (A2), val-max-F1 operating point:* +0.011 [0.002, 0.020]. At that point the NSFN
has *fewer* false merges than Prob-gru (−2.6 per maze), because Prob-gru's F1-optimal
setting is more aggressive (precision 0.833 vs 0.919).

**Effect size in context.** The NSFN's +0.021 is about the same size as the gap between
the best and worst *non-learned* fusion variants (Prob-cnn 0.613 vs Prob-gru 0.603 vs
Gated-cnn 0.605). The step from dead reckoning to *any* fusion is much larger: +0.07 to
+0.09.

## 4. Ablations (test_id_p05)

| variant | pair AP | map F1 | closure P |
|---|---|---|---|
| NSFN (GRU embeddings + motion) | 0.878 | 0.624 | 0.918 |
| NSFN-cnn (CNN embeddings + motion) | 0.886 | 0.622 | 0.928 |
| NSFN-vis (no motion branch) | 0.769 | 0.262 | 0.270 |
| NSFN-mot (no visual branch) | 0.624 | 0.550 | 0.674 |
| LF-gru (same inputs, linear) | 0.824 | 0.579 | 0.926 |

* Both modalities are necessary. Vision alone does not map (F1 0.26), and motion alone
  matches dead reckoning (0.55).
* The non-linear head beats the linear fusion of the same inputs (+0.045 F1, CI
  [0.033, 0.057]). So the gain is not just "using both inputs".
* A learned visual comparator beats cosine similarity (NSFN-vis AP 0.769 vs V-gru 0.680),
  but that alone does not help mapping.

## 5. Noise sweep (test_id; all methods trained and calibrated at 5% unless noted)

| map pair F1 | 0% | 1% | 3% | 5% | 10% | 15% |
|---|---|---|---|---|---|---|
| B0 (privileged) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| B1 dead reckoning | **1.000** | **0.838** | 0.682 | 0.534 | 0.420 | 0.305 |
| Prob-gru | 0.866 | 0.792 | 0.694 | 0.603 | 0.493 | 0.379 |
| LF-gru | 0.850 | 0.767 | 0.673 | 0.579 | 0.480 | 0.371 |
| NSFN | 0.914 | 0.833 | 0.725 | 0.624 | 0.516 | 0.396 |
| NSFN-varied (trained on 1/3/10%) | 0.946 | **0.850** | **0.736** | **0.629** | **0.517** | 0.394 |

* **Failure at p = 0:** every fusion method calibrated at 5% loses to perfect dead reckoning
  (NSFN −0.086, CI [−0.107, −0.068]). With odometry exact, a learned or likelihood-based
  doubt about displacement only costs recall. A deployed system would need to estimate the
  noise rate online.
* **Crossover:** at 1% the NSFN ties dead reckoning (−0.005, CI [−0.028, 0.017]). From 3%
  onwards every fusion method wins, and the NSFN wins by +0.04 to +0.10.
* **Precision:** fusion keeps closure precision ≥ 0.78 even at 15% noise, where dead
  reckoning falls to 0.37 (`artifacts/phase2_noise_sweep.png`).

**H4 (varied vs fixed noise training)** — partially supported:

| | 0% (unseen for both) | 1% (seen for varied only) | 5% (unseen for varied) | 15% (unseen for both) |
|---|---|---|---|---|
| varied − fixed, F1 | +0.032 [0.026, 0.038] | +0.017 [0.012, 0.023] | +0.005 [0.001, 0.009] | −0.002 [−0.005, 0.000] |

Varied training helps at low noise and transfers to the held-out 5% level. It gives nothing
at high noise.

## 6. Distribution shifts (5% noise; safe operating point; map pair F1)

| split (what changed) | B1 | Prob-gru | LF-gru | NSFN | NSFN − Prob-gru [CI] | NSFN − B1 [CI] |
|---|---|---|---|---|---|---|
| test_id (none) | 0.534 | 0.603 | 0.579 | 0.624 | +0.021 [0.012, 0.030] | +0.090 [0.073, 0.105] |
| test_struct (held-out rooms family) | 0.492 | 0.576 | 0.569 | 0.596 | +0.019 [0.015, 0.024] | +0.103 [0.087, 0.120] |
| test_size (21×21, 31×31) | 0.366 | 0.479 | 0.471 | 0.497 | +0.019 [0.015, 0.023] | +0.132 [0.115, 0.148] |
| test_appearance (unseen themes) | 0.512 | 0.430 | 0.415 | 0.524 | +0.095 [0.078, 0.111] | **+0.012 [−0.006, 0.030]** |
| test_long (6× longer trajectories in 21×21 rooms/loopy mazes) | 0.219 | **0.226** | 0.167 | **0.196** | **−0.030 [−0.047, −0.018]** | **−0.023 [−0.040, −0.009]** |
| test_flip (unseen noise *type*: moved-flag misreports) | 0.619 | 0.636 | 0.623 | 0.671 | +0.035 [0.025, 0.046] | +0.052 [0.037, 0.067] |

Collapse frequency was 0 for every fusion method on every split.

* **Appearance shift.** The visual evidence degrades. Prob-gru falls *below* dead
  reckoning (−0.082), so its fixed visual likelihood becomes over-confident. The NSFN
  degrades less but only ties dead reckoning.
* **Long trajectories: failure analysis.** Pair AP by elapsed time (seed 0):

  | test_long dt bin | NSFN AP | Prob-gru AP |
  |---|---|---|
  | 20–60 | **0.953** | 0.916 |
  | 60–150 | 0.794 | 0.789 |
  | 150–400 | 0.631 | **0.679** |
  | ≥ 400 | 0.562 | **0.634** |

  * 99% of *training* pairs have dt ≤ 255 and ≤ 123 turns. test_long's median pair is
    421 steps and 168 turns apart.
  * The NSFN's motion branch therefore extrapolates outside its training support, while
    the hand-specified slip likelihood (1−p)^n extrapolates correctly by construction.
  * At these horizons every method is weak (F1 ≈ 0.2): odometry is almost always corrupted
    and visual aliasing in rooms is high.

## 7. Hypotheses

| | verdict | evidence |
|---|---|---|
| **H1** learned fusion beats the best equally informed non-learned fusion at 5% | **supported, modest effect, small safety cost** | +0.021 F1 [0.012, 0.030]; false merges +0.44 per maze; precision −1.4 pts; no collapse. Holds on 3 of 5 shifts, fails on long trajectories |
| **H2** temporal embeddings beat single-frame on genuine revisits | **not supported** | V-gru vs V-cnn: AP 0.680 vs 0.647, but R@1 0.310 vs 0.331. Inside fusion, NSFN-cnn ≥ NSFN (AP 0.886 vs 0.878, R@1 0.537 vs 0.501) |
| **H3** calibrated loop closure reduces collapse | **partly supported, calibration effect not isolated** | All fusion methods: 0 collapse and 1.4–2.0 false merges per maze, vs vision-only 1.7–2.8% collapse and 28–37 false merges per maze. NSFN-vis (calibrated, no motion) still makes 27 false merges per maze, so odometry, not calibration, does most of the work |
| **H4** varied-noise training generalises better | **partly supported** | Better at 0–5% (including unseen levels), no gain at 15% |

## 8. Experiments not run

* **Experiment B (joint fine-tuning of the encoder) and Experiment C (encoder retraining
  with genuine-revisit sampling)** were not run. Gates 2 and 3 passed, but the Gate 4
  failure analysis points to the *motion* branch extrapolating and to *odometry trust at
  low noise*, not to the visual encoder. The CNN-vs-GRU ablation also shows the encoder is
  not the bottleneck inside fusion. Encoder retraining would also exceed the local 2-minute
  compute gate and needs approval.
* **Noise mechanism C** (noisy relative motion) is not implemented. Mechanism B is used
  only as an unseen-noise-type test.
* Only one fusion architecture size was trained, with no hyper-parameter search.

## 9. Compute (GTX 1050 Ti / i5-6400, shared machine)

| stage | wall-clock |
|---|---|
| building `labyrinth_v2` (19 splits) | 1.6 min |
| Gate 1 | 2 min |
| val calibration of 24 baselines × 3 seeds (embedding caches built here) | 25 min |
| NSFN training (15 runs, CPU) | 5–40 s each; 22 min total including val calibration |
| test evaluation (146 method × split × seed runs) | 36 min |

* **Inference per maze:** score matrices take 5 s (test_id, 60 mazes) to 45 s (test_long,
  24 mazes) for the NSFN, about 2× the hand-specified fusion. Mapping takes 9–135 ms per
  maze for every method.
* **Model size:** the NSFN head has 5,921 parameters. Frozen encoders: 475k (CNN) and 593k
  (GRU).
* **Disk:** about 370 MB for the cached embeddings in `experiments/phase2/cache` (git-ignored).
* **Memory:** peak memory was not measured systematically. Typical worker processes in
  Phase I were about 0.7 GB.

## 10. Limitations

* The NSFN's gain over the best non-learned fusion is about 2 F1 points. That is
  statistically clear at maze level, but practically small. It is also partly a recall-for-
  precision trade (more merges, slightly more of them wrong).
* All thresholds are calibrated at 5% on val. Performance at other noise levels reflects
  calibration transfer as well as model quality.
* Only turn slips (A) were used in training; moved-flag misreports (B) only in testing.
* Calibration metrics are measured on 1:3 class-balanced pairs, not on the mapper's actual
  candidate distribution.
* Seeds pair NSFN seed k with encoder seed k, so encoder and head variance are confounded.
  3 seeds give coarse variance estimates.
* The mapper is greedy and online: no loop-closure undo, no pose-graph optimisation, no
  multi-hypothesis tracking.

## 11. Tests

`python -m pytest` (project venv, after the final code change): **82 passed, 1 deselected**
in 7.0 min. That is the 61 Phase I tests plus 21 Phase II tests.

The deselected test is the GPU-marked regression for the Phase I CUDA resume bugs. Run on
its own with `-m gpu` on the GTX 1050 Ti, it **passed**.

Phase II tests cover:
* noise injection: identity at p = 0, silent and removable slips, rate and determinism,
  native-simulator semantics, moved flips only on forward commands;
* exact dead reckoning, and drift under slips;
* no privileged fields in `obs.npz`; split isolation;
* genuine-revisit labels; dt-matched hard negatives; motion features unaffected by
  scrambled labels; exact odometry ⇔ zero displacement;
* NSFN forward pass and gradients for all ablations; NSFN training with bit-exact resume and
  seed-mismatch rejection;
* hard odometry constraints in the gated and probabilistic scorers;
* the degree check rejecting an impossible merge; collapse and fragmentation flags;
  calibration metrics;
* an end-to-end fusion pipeline on a tiny dataset.

## 12. Recommended Phase III experiments

1. **Fix the motion branch's extrapolation** (highest priority; directly addresses the
   Gate 4 failure). Feed the NSFN the hand-specified slip likelihood log LR_odo as an input
   feature and/or a residual prior, so the network learns a correction on top of a model
   that extrapolates. Also train on long trajectories. Test on `test_long_p05` and a 30%
   noise split.
2. **Online noise-rate estimation.** Estimate p from visual/odometry disagreement during
   the trajectory, so that fusion recovers dead-reckoning performance at p = 0 (the second
   Gate 4 failure).
3. **Appearance robustness.** Train the encoder with theme augmentation, or condition the
   visual likelihood on appearance, then re-test `test_appearance_p05`.
4. Only after 1–3: learned navigation on the reconstructed maps (Phase III proper).
