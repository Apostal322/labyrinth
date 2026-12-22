# LABYRINTH Phase III — diagnosis and design

Protocol and decision rule: [PHASE_III_PROTOCOL.md](PHASE_III_PROTOCOL.md).

This document records:
1. the Stage 3 diagnosis, which used spent Phase II data only;
2. the resulting design.

Both were written before any Phase III model was trained.

## 1. Why did the Phase II NSFN fail on long trajectories?

Sources:
* `scripts/phase3_diagnose.py`
* `experiments/phase3/diagnosis/{diagnosis.json,long_by_dt.csv}`
* `artifacts/phase3_diagnosis.png`

Model: NSFN seed 0, on the Phase II `test_long_p05` split. That split is spent, so it is
used only for diagnosis.

### Established findings

**1. Out-of-range motion features.**

| | revisit gap: median / 90th / 99th pct | commanded turns: median / 90th / 99th pct | positives with zero displacement |
|---|---|---|---|
| training pairs (`train_p05`) | 28 / 153 / 255 | 13 / 73 / 123 | 50% |
| `test_id_p05` | 59 / 173 / 241 | 28 / 82 / 113 | 28% |
| `test_long_p05` | **421 / 891 / 1164** | **168 / 392 / 493** | **9%** |

Most long-trajectory pairs lie outside the training support (log1p dt 6.0–7.1, against a
training maximum of about 5.5).

**2. The learned motion branch extrapolates a monotone penalty.** Hold the visual input
of 400 true revisits fixed and stretch only dt, turns and moves. The mean NSFN logit then
falls monotonically:

| horizon scale | 0.25× | 1× | 4× | 8× |
|---|---|---|---|---|
| mean logit | 1.55 | 0.91 | 0.17 | −0.20 |

The fraction of inactive ReLU units in the motion branch stays at about 48% throughout, so
this is **not** activation saturation. The ReLU network continues the "longer gap ⇒ less
likely the same place" trend it learned on short gaps.

**3. At long gaps the NSFN is worse than its own visual input.**

| gap bin | positives with zero displacement | AP NSFN | AP Prob-gru (analytic) | AP vision only (V-gru) |
|---|---|---|---|---|
| 20–60 | 50% | **0.953** | 0.916 | 0.733 |
| 60–150 | 19% | 0.794 | 0.789 | 0.708 |
| 150–400 | 4% | 0.631 | 0.679 | 0.665 |
| ≥ 400 | 0.05% | **0.562** | **0.634** | **0.634** |

Beyond about 150 steps, odometry carries essentially no information: almost no true
revisit keeps zero displacement. The analytic model's odometry term vanishes as
(1−p)ⁿ → 0, so it reduces exactly to vision (0.634 = 0.634). The NSFN instead adds a
learned, out-of-support motion signal that *hurts* ranking.

**4. Calibration is not the failure.** NSFN ECE is 0.036–0.057 in every bin. By contrast,
the analytic model's ECE grows to 0.12 at long gaps: its visual Platt term was fit on short
pairs.

**5. Map-level mechanism: missed revisits dominate, not false merges.** On `test_long`
(NSFN, val-calibrated threshold):

| | count |
|---|---|
| ground-truth revisit events | 13,339 |
| true place ranked first among candidates | 5,322 (40%) |
| top-1 above threshold, i.e. accepted | 3,867 |
| accepted but wrong | 185 (4.8%; median gap 12 steps) |

So the low long-horizon F1 comes from **retrieval failure plus a conservative threshold**.
Destructive merges are rare, and the few that happen are short-range.

### Plausible but not established

* **Weak visual discrimination at long gaps.** Vision-only AP falls from 0.733 to 0.634 with
  the gap, and long mazes are more aliased (78% vs 57% of cells share their clean view). It
  is unclear how much of the vision decline is aliasing and how much is the composition of
  long-gap positives. This was not separated.
* **Limits of the observation model.** A 7×7 omnidirectional view in 21×21 rooms/loopy
  mazes may cap single-frame recognition, so no fusion head can recover revisits that
  vision cannot rank. This is consistent with finding 5, but not tested directly.

### Diagnosis verdict

Of the seven candidate causes in the brief:
* **established:** (1) out-of-range motion features, combined with (2)-type extrapolation
  of learned reliability, and (5) candidate retrieval errors;
* **contributing:** (3) weak visual discrimination;
* **ruled out:** (4) calibration, and saturation;
* **minor:** (6) error propagation through merges.

The fix that follows is to put the motion reliability into an *analytic* term that
extrapolates correctly, and let the network learn only a bounded correction.

## 2. Analytic motion model (B6)

Details: `labyrinth/models/motion_prior.py`.

**One-slip geometry.** Under silent turn slips, a single slipped turn j rotates every later
believed move by a quarter-turn. Same place ⇔ P_c = P_j + R_j(P_q − P_j).

For each query q, the number m₁(c, q) of turns satisfying this is computed for *all*
candidates c in O(T log T). Each turn is turned into a composite key (position, turn index),
and the keys are found with two `searchsorted` calls. This is verified against brute force
and against simulated single slips (`tests/test_phase3_prior.py`).

**Likelihood ratio:**

  LR_odo = [(1−p)ⁿ·1(Δ = 0) + p(1−p)ⁿ⁻¹·m₁]/ε + (1 − (1−p)ⁿ − n·p(1−p)ⁿ⁻¹)

* It is computed in log space (`log1p`, `logaddexp`) and stays finite for n up to 10⁶.
* p = 0 gives exact dead reckoning: Δ = 0 → log(1/ε), Δ ≠ 0 → −∞.
* Large n tends to 0 (uninformative).
* Two or more slips are treated as uninformative. Exact cancellation of opposite slips is
  therefore ignored, which is a documented approximation.

ε = 0.01 is fixed a priori: it was Phase II's val choice and is not re-tuned.

## 3. Reliability estimator

Causal, grid-Bayesian estimate of p over 12 values from 0 to 0.3:

* **Evidence:** arrivals whose latest earlier visit to the same dead-reckoned position
  happened n ≥ 1 commanded turns ago.
* **Visual likelihood ratio:** r, from the train-fitted Platt model (with its training base
  rate removed).
* **Per-event likelihood:** (1−p)ⁿ·r + (1 − (1−p)ⁿ).
* **Forgetting:** half-life 150 events.
* **Output:** posterior mean and standard deviation per frame.

The estimator uses no slip labels. True p is used only to score its error (`prep` stage).

## 4. RANF heads (`labyrinth/models/ranf.py`)

All variants receive the same inputs:
* visual pair features from a frozen Phase I encoder;
* the 11 Phase II motion features plus log p;
* 4 analytic features: 1(Δ=0), log1p m₁, log P(no slip)/10, log LR_odo/10.

| variant | output | purpose |
|---|---|---|
| A1 | MLP(vis, mot) | Phase II design plus a p input: the "learn everything" control |
| A2 | MLP(vis, mot, ana) | analytic quantities as *features* only |
| A3 | B6 log-odds + MLP(vis, mot, ana) | free residual over the analytic model |
| A4 | B6 log-odds + σ(gate(mot, ana)) · 4 · tanh(MLP) | bounded, gated residual: can always fall back to the analytic model |

* **Initialisation.** A3 and A4 are initialised *exactly* at B6: the last layer is zeroed,
  and the A4 gate bias is −2.
* **Size.** About 6k parameters each.
* **Training.** Training pairs come from 10 splits: the short v1 base and the new
  `train_long` base, each at p ∈ {0, 1, 3, 5, 10}%. Each split contributes at most 4000
  query anchors.
  * Inputs use setting E: the estimator's online p̂, the same as at test time.
  * **Length-aware weighting:** equal total weight per (class, log-gap bin), with bins at
    0/20/60/150/400/1000 steps.
  * Early stopping uses dev AP on `dev_p05` + `dev_long_p05` genuine pairs.
* **Short-only versions** (the H2 ablation) use the 5 short splits only.

## 5. Risk-aware loop closure (H4)

`build_map(..., confirm=True)`:
* an accepted closure into node n is first given a tentative node;
* at the next arrival, if the best match confidently (≥ τ) hits a node that is neither n
  nor a map neighbour of n, the closure is **rejected** as contradicted;
* otherwise it is committed retroactively: frames, views, edges and neighbours are
  relabelled.

The degree check (≤ 4 neighbours) and margin rule from Phase II stay active. With
`confirm=False` the behaviour is identical to Phase II (tested).
