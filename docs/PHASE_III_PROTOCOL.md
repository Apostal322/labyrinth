# LABYRINTH Phase III — pre-registered protocol

Branch `phase3-reliability`, based on `06ef854`.

Frozen on 2026-11-09, **before** any Phase III diagnosis influenced model design and
before any Phase III model was trained. Later changes are logged in the amendment log at
the end.

## 1. Why new test sets

Phase II's `test_long`, appearance and noise-sweep results were inspected and used to pick
the Phase III directions. They are therefore **spent**: Phase III uses them, at most, as
development diagnostics.

All confirmatory Phase III evidence comes from new **protected** splits in
`data/labyrinth_v3`:

* **New mazes.** Fresh seed offsets 12–15. Every maze is deduplicated, up to the 8 grid
  symmetries, against all 1,008 mazes of `labyrinth_v1`/`v2`.
* **Frozen manifest.** `docs/phase3_protected_manifest.json` records the configuration hash,
  maze seeds, maze hashes, and SHA-256 of every array file. The manifest is re-verified
  before the final evaluation.
* **Load guard.** Every protected directory contains a `PROTECTED` marker. `SplitData`
  refuses to open such a split unless `LABYRINTH_PROTECTED_EVAL=1`. Only the final
  evaluation command sets it.

| protected split | what it tests |
|---|---|
| `pt_id_p00/01/03/05/10/15` | in-distribution mazes (dfs/prim/loopy, 9 and 15), turn-slip sweep |
| `pt_long_p05`, `pt_long_p01` | trajectories at 8 steps per free cell, sizes 21 and 31 (up to 4000 steps). This is beyond the longest training trajectories (6 steps per cell, sizes ≤ 21) |
| `pt_struct_p05` | rooms family (repeated geometry), sizes 15 and 21 |
| `pt_app_p05` | themes 6–7: new colours **and** new textures (`diag`, `cross`) never rendered before |
| `pt_app_noisy_p05` | same mazes, heavier sensor noise (dropout 0.12, brightness ±0.30, pixel σ 0.08) |
| `pt_flip_q05` | moved-flag misreports (a noise type no model trains on) |
| `pt_var` | reliability that changes within a trajectory: p = 0 for the first half, then 10% |

**Development data** (selection, calibration, diagnosis):
* `dev_p00/01/05/10` (v1 val base);
* `dev_long_p05` (new long mazes);
* `dev_app_p05` (themes 4–5, i.e. the spent Phase II appearance mazes);
* `dev_var`.

**Training data:**
* the v1 train base at p ∈ {0, 1, 3, 5, 10}%;
* the new `train_long` base (15 and 21, 6 steps per cell) at the same rates.

## 2. Information settings (applied identically to every method)

* **K, known noise:** the per-split slip rate p is given to *all* methods. This is an
  upper-bound setting.
* **F, fixed training-estimated noise:** every method uses p = 5%, the training-mixture
  operating point.
* **E, online-estimated noise (primary):** every method uses the same causal estimate p̂_t,
  produced by the reliability estimator (§4) from agent-visible evidence only: reported
  actions, reported `moved`, and frozen visual embeddings. It never sees slip indicators.

No method ever sees privileged state. Learned models receive the setting's p value as an
input feature; non-learned models use it in their likelihood.

## 3. Methods

| id | description |
|---|---|
| B1 | dead reckoning (reported stream) |
| B5 | Phase II probabilistic fusion: Platt-scaled visual term + no-slip likelihood (1−p)^n |
| **B6** | **analytic one-slip likelihood** (new, non-learned): exact for zero or one slip, with ≥ 2 slips treated as uninformative (§4) |
| A1 | NSFN architecture retrained on the Phase III training data (control) |
| A2 | NSFN + analytic motion-reliability features (log P(no slip), log P(one consistent slip), log LR_odo, log p) |
| A3 | residual fusion: logit = B6 log-odds + unbounded MLP correction |
| A4 | bounded, gated residual: logit = B6 log-odds + gate(motion features) · B · tanh(MLP) |

* Visual encoders are frozen Phase I CNN/GRU (seeds 0–2). Model seed k uses encoder seed k.
* Visual-robustness variants (Experiment D) retrain only the CNN, and only with compute approval.
* **Final neural candidate:** one of A2–A4, chosen on `dev_p05` (setting E) by map F1
  subject to the safety tolerances in §6.
* **Strongest fair non-learned baseline:** the best of B1/B5/B6 on `dev_p05` (setting E),
  by map F1.

## 4. Analytic motion model (B6) and reliability estimator

**Slip model.** Under silent turn slips, a slipped LEFT command leaves the true heading one
quarter-turn clockwise of the believed heading for every later move (RIGHT: anticlockwise).
For candidate c, query q and commanded turns j ∈ (c, q] with believed positions P:

* **0 slips:** same place ⇔ P_q − P_c = 0.
* **1 slip at j:** same place ⇔ P_c = P_j + R_j (P_q − P_j), where R_j is the rotation
  implied by the slipped turn. Let m₁(c, q) be the number of turns j for which this holds.
* **≥ 2 slips:** treated as uninformative.

**Likelihood ratio.** With n turns between c and q:

  LR_odo = [ (1−p)ⁿ · 1(Δ = 0) + p(1−p)ⁿ⁻¹ · m₁ ] / ε + (1 − (1−p)ⁿ − n·p(1−p)ⁿ⁻¹)

This is computed in log space with `log1p` and `logaddexp`.

**Reliability estimator.** It is a causal, grid-Bayesian estimate of p:
* **Evidence:** each arrival q whose most recent earlier frame c has a zero dead-reckoned
  displacement with n ≥ 1 turns in between.
* **Visual likelihood ratio:** r_q, from the train-fitted Platt model.
* **Per-event likelihood:** P(r_q | p) ∝ (1−p)ⁿ · r_q + (1 − (1−p)ⁿ).
* **Prior and forgetting:** a weak prior over p ∈ [0, 0.3], and an exponential forgetting
  window with half-life 150 events, so the estimate can track changing reliability.
* **Output:** the posterior mean, with credible-interval width reported.
* **Scoring:** estimation error is measured against the true p, which is used only for
  scoring.
* **Identifiability caveat:** when there are few zero-displacement revisits, or vision is
  ambiguous, the posterior stays wide. That is reported, not hidden.

## 5. Hypotheses, baselines and falsification

| | claim | test (protected unless noted) | falsified if |
|---|---|---|---|
| H1 | the structured prior beats learning motion reliability from scratch | best of A3/A4 vs A1, same data and seeds, `pt_id_p05`, setting E | paired map-F1 CI includes or favours A1 |
| H2 | length-aware training + structured features generalise to long horizons | final candidate vs (a) A1 and (b) the same model trained on short trajectories only, `pt_long_p05`; plus AP by dt bin | no improvement in the dt ≥ 400 bins, or map-F1 CI includes 0 |
| H3 | online reliability estimation beats fixed reliability when sensor quality changes | setting E vs F for the final candidate and B6, on `pt_var` and `pt_id_p00` | E not better than F on `pt_var` map F1 (CI), or E worse than B1 by > 0.01 F1 on `pt_id_p00` |
| H4 | risk-aware loop closure (two-observation confirmation) reduces false merges and keeps coverage | same scorer, mapper with vs without confirmation, `pt_id_p05` | false merges not reduced (CI), or closure recall drops below the floor (§6) |
| H5 | targeted visual training improves appearance robustness without hurting in-distribution | augmentation-trained CNN vs frozen CNN inside the final fusion, `pt_app_p05` and `pt_id_p05` | no `pt_app` map-F1 gain (CI), or `pt_id` loss > 0.01 F1 |

## 6. Primary comparison and decision rule (fixed now)

**Primary comparison:** final neural candidate (mean of 3 seeds per maze) vs the strongest
fair non-learned baseline, both in setting E, on `pt_id_p05`, 60 mazes.

* **Metric:** per-maze map pair F1, paired difference, 2000-sample maze bootstrap 95% CI.
* **Supported** only if *all* of the following hold:
  1. CI lower bound > 0;
  2. false merges per maze increase by ≤ **0.5** (point estimate);
  3. loop-closure precision drops by ≤ **0.02** absolute;
  4. closure recall ≥ **0.20**;
  5. collapsed mazes do not increase.
* **Trade-off:** a positive F1 CI that breaks 2–5 is reported as a trade-off, not a win.

**Exact-odometry safety (co-primary):** on `pt_id_p00`, setting E, the final candidate's map
F1 must be ≥ B1 − 0.01. Since B1 = 1.0 by construction there, this is a non-inferiority bound.

All other comparisons are secondary and reported with CIs and win/tie/loss matrices
(tie = CI includes 0).

## 7. Procedure and gates

1. **Diagnose** the Phase II NSFN long-horizon failure using spent and development data only.
2. Build **B6 and the estimator**; check them against simulation (Gate 1).
3. **Train** A1–A4 (3 seeds each) on the training data with length-aware sampling. Select
   on dev only (Gates 2–4 on dev).
4. Run **H4** (mapper confirmation) and **H5** (visual robustness) on dev. H5 needs compute
   approval.
5. **Freeze** candidates, thresholds and settings in `experiments/phase3/frozen.json`, then
   verify the manifest.
6. Run the **protected evaluation once**: `LABYRINTH_PROTECTED_EVAL=1`, every protected split.
   Report everything. Any architecture change that a protected result motivates requires a
   fresh protected set.

## Amendment log

* **B1 (2026-11-09; before any model training; dev data only).** The reliability-estimator
  prior was changed from uniform to ∝ exp(−p / 0.03).
  * **Why:** with the uniform prior, short dev trajectories gave a biased estimate at
    p = 0 (mean p̂ = 0.023), because a 9×9 maze yields few revisit events.
  * **How it was chosen:** the pre-stated criterion of lowest mean absolute error over
    `dev_p00/01/05/10`, `dev_long_p05` and `dev_var` (seeds 0–1). Uniform 0.0415,
    exp/0.03 0.0277, exp/0.01 0.0299.
  * **Cost:** the new prior underestimates p at 5–10% on short trajectories. Under
    unseen themes (`dev_app_p05`) the estimator *overestimates* p (0.10 vs 0.05), because
    weaker visual matches are attributed to slips. That is an identifiability limit,
    reported as such.
  * **Evidence:** `experiments/phase3/prior_selection_dev.csv`.
* **B2 (2026-11-09; before freeze; found on dev).** B6's denominator was a constant
  ε = P(Δ = 0 | different place) = 0.01. That is wrong when odometry is reliable: without
  slips, a different place essentially cannot show zero displacement.
  * **Effect on dev:** at p = 0 (setting E, seed 0), A3 reached only F1 0.970 and B5 0.932,
    against B1 = 1.0. That breaks the co-primary safety bound.
  * **Fix:** ε_eff = ε₀ + (1 − (1−p)ⁿ)·ε, with ε₀ = 10⁻⁴. Nearly unchanged at 5%
    (tested), and close to exact dead reckoning as p → 0.
  * **What was re-run:** A2–A4 (which use B6 features) were retrained, and dev selection
    was re-run for B6/A2–A4. A1 and B5 do not use this term and are unchanged.
  * **Archive:** the superseded dev results are in `experiments/phase3/superseded_B2/`.
* **B3 (2026-11-09, execution note; no analysis choice involved).** The single protected
  evaluation was interrupted by a session restart at about 22:25, during `pt_long_p01`.
  * **State at interruption:** 9 of 13 splits were complete and saved (`pt_id_p00`–`p15`,
    `pt_struct_p05`, `pt_flip_q05`, `pt_long_p05`).
  * **Recovery:** `phase3 protected --resume`, the recovery path built into the command
    before the run. It re-verifies the manifest hash and every protected file hash, keeps
    the completed splits unchanged, and evaluates only the unfinished splits
    (`pt_long_p01`, `pt_app_p05`, `pt_app_noisy_p05`, `pt_var`) with the frozen
    calibration from `frozen.json`.
  * **Why this is safe:** the evaluation is deterministic, and no frozen choice was changed.
  * **Evidence:** the interrupted run's log is kept as
    `experiments/phase3/protected_run1_interrupted.log`.

