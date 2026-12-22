# LABYRINTH Phase II — design and pre-registered protocol

Status: **frozen before any Phase II model was trained** (branch `phase2-sensor-fusion`,
based on `d4bbbea`). Changes made after training are listed in an amendment log at the
end, with the reason for each.

## 1. Question and hypotheses

Can a neural model combine *unreliable* movement reports with visual evidence and build
better topological maps than odometry alone and than equally informed non-learned fusion?

* **H1 (primary).** Learned fusion of visual and odometric evidence reduces mapping errors
  under 5% silent turn slips, compared with the strongest equally informed non-learned
  fusion baseline.
* **H2.** Temporal (GRU) embeddings beat single-frame (CNN) embeddings on *genuine*
  revisits, once window-overlap shortcuts are excluded.
* **H3.** Confidence-calibrated loop closure reduces map collapse.
* **H4.** Training on varied noise rates generalises better to unseen rates than training
  on one fixed rate.

## 2. Sensor model (what every method may use)

All methods receive the same agent-visible stream: rendered egocentric frames (Phase I
observation model, unchanged), the *reported* previous action, and the *reported*
`moved` flag. Nothing else is available to any method except the privileged references
(B0, oracle), which are labelled as such.

**Noise mechanism A (primary): silent turn slips with rate p.** Each commanded turn fails
with probability p. The heading does not change, the observation does not change, and the
turn is still *reported* as executed.

* **Implementation.** Post-hoc injection into the Phase I trajectories. Before every
  executed turn, insert Geometric(p) failed attempts of the same command. Each inserted
  step is a frame whose view codes are identical to the previous frame (it gets fresh
  render noise), whose reported action is that turn, with `moved = False` and no change in
  the true state.
* **Equivalence.** This is distributionally identical to simulating with
  `turn_slip_prob = p`, because the Phase I collector re-plans from the true heading and
  re-issues the turn after a slip. It also gives a **paired design**: the same base
  trajectories appear at every noise level. The native simulator split `test_odom_noise`
  (p = 5%) is used to cross-check slip frequency and drift.

**Noise mechanism B (evaluation only, unseen noise type): moved-flag misreports.** Each
forward command has its reported `moved` flag flipped with probability q.

Mechanism C (noisy relative motion) is not implemented in Phase II.

Recorded for every step:

| field | where | visibility |
|---|---|---|
| commanded action | `obs.npz: prev_action` | agent-visible |
| reported `moved` | `obs.npz: moved` | agent-visible |
| true action effect | `labels.npz: true_effect` | privileged |
| true `moved` | `labels.npz: true_moved` | privileged |
| true position and heading | `labels.npz: pos, heading` | privileged |
| injected-failure flag | `labels.npz: phantom` | privileged |

The noise configuration and seed are stored in `dataset.json` and `trajectories.csv`.

**Noise levels:** p ∈ {0, 1, 3, 5, 10, 15}%. p = 0 is the exact-odometry sanity check.

## 3. Dataset `labyrinth_v2`

All splits are derived from the `labyrinth_v1` base trajectories (same mazes, same
maze-level split), plus one new long-trajectory split.

| split | base | noise | role |
|---|---|---|---|
| `train_p05` | v1 train | A, 5% | fixed-noise training |
| `train_p01`, `train_p03`, `train_p10` | v1 train | A, 1/3/10% | varied-noise training (H4), 5% held out |
| `val_p05` | v1 val | A, 5% | all model selection and all thresholds |
| `test_id_p{00,01,03,05,10,15}` | v1 test_id | A | noise sweep |
| `test_struct_p05` | v1 test_struct (rooms) | A, 5% | held-out generator family |
| `test_size_p05` | v1 test_size (21, 31) | A, 5% | larger mazes |
| `test_appearance_p05` | v1 test_appearance | A, 5% | unseen visual themes |
| `test_flip_q05` | v1 test_id | B, 5% | unseen noise *type* |
| `test_long_p05` | new: rooms+loopy, 21×21, 6 steps per free cell | A, 5% | long trajectories with repeated structure |
| `test_odom_native` | v1 test_odom_noise (native sim) | A, 5% | injection cross-check only |

## 4. Benchmark definitions (frozen)

The **query** is an arrival frame q (reported `moved = True`), the point where a mapper
decides on place identity. A **candidate** is any earlier frame c of the same trajectory.

* **Genuine revisit.** c and q show the same true cell, and:
  * temporal separation: t_q − t_c ≥ 20 steps. That is ≥ 2.5× the GRU window of 8, so no
    input frames are shared;
  * departure: between c and q, the agent reached geodesic distance ≥ 3 from the cell. The
    departure check uses BFS on the true maze, so it is privileged and used for labels only.
* **Short-range revisit.** Same cell and an earlier visit, but failing either criterion
  (e.g. stepping back). Reported separately, as a diagnostic.
* **Same-visit pairs** (turning in place) never appear, because q is an arrival.

Counts for each criterion are reported for every split.

**Negatives** use the same q and are **dt-matched**: |t_c⁻ − t_c⁺| ≤ max(5, 0.25·(t_q − t_c⁺)).
Elapsed time alone therefore cannot separate positives from negatives. Types:

* `aliased`: identical clean rotation-invariant view, different cell;
* `far_similar`: the subset of `aliased` at geodesic distance ≥ 5;
* `near`: geodesic distance 1–2;
* `random`: any other cell.

**Primary pair benchmark:** genuine revisits plus dt-matched negatives (1 positive : 3
negatives, one of each type when available). Short-range pairs are evaluated separately.

## 5. Methods

Every method outputs a score s(q, c) for pairs; the mapper uses the same algorithm for all.

| id | method | information |
|---|---|---|
| B0 | exact-odometry mapper (true action effects) | PRIVILEGED upper bound |
| oracle | true-cell mapper | PRIVILEGED |
| B1 | dead reckoning on reported stream | reported odometry |
| V-ring, V-cnn, V-gru | Phase I visual cosine only | vision |
| B2 / B3 / B4 | **odometry-gated visual matching** with ring-DFT / CNN / GRU: a candidate is admissible only if its dead-reckoned displacement satisfies L1 ≤ r (r tuned on val); if no turn was commanded between c and q, odometry is exact under mechanism A and is applied as a hard constraint | reported odometry + vision |
| B5 | **probabilistic fusion** (hand-specified odometry likelihood): log-odds = Platt(visual) + log LR_odo, with LR_odo = [(1−p̂)^n·1(Δ=0)/ε + (1 − (1−p̂)^n)] for n commanded turns between c and q. p̂ and ε are tuned on val. Variants use ring-DFT, CNN and GRU visual terms | reported odometry + vision |
| LF | **linear fusion control** (learned): logistic regression on handcrafted pair features (visual cosine, 1(Δ=0), ‖Δ‖₁, log(1+n), their interactions, log(1+dt)) | same |
| NSFN | **Neural Spatial Fusion Network** (§6) | same |

Δ is the dead-reckoned displacement from c to q, integrated from the reported stream and
expressed in c's dead-reckoned heading frame. n is the number of commanded turns between
c and q. dt is elapsed steps. All of these are agent-visible.

The **"strongest fair non-learned baseline"** for the primary comparison is chosen among
B1–B5 **by val pair-F1 at p = 5%**, before any test evaluation.

## 6. NSFN (Experiment A: frozen encoders)

```
e_q, e_c  (frozen Phase I GRU embeddings, 64-d)  -> [e_q*e_c, |e_q-e_c|] -> MLP 128->32
motion feats (dx, dy, |Δ|1, 1(Δ=0), Δheading one-hot(4), log1p n, log1p moves, log1p dt) = 11-d
                                                  -> MLP 11->16
concat(48) -> MLP 48->32->1 -> logit of P(same cell | visual pair, motion between them)
```

* About 7k trainable parameters; the encoder stays frozen.
* Seed k uses Phase I `gru_s{k}` (k = 0, 1, 2), so encoder variance is included.
* Loss: BCE. Training pairs are 50% genuine-revisit pool and 50% short-range pool, with
  dt-matched negatives in the same 1:3 mix as evaluation. Each training example is
  re-weighted to 1:1 class balance.
* The output is treated as a probability *only* to the extent that calibration metrics
  support it (§8).

Ablations, all same pairs, same training budget:
* NSFN-cnn (frozen CNN embeddings);
* NSFN-visual-only (motion branch removed);
* NSFN-motion-only (visual branch removed).

**H4:** NSFN trained on `train_p01+p03+p10` (varied) vs on `train_p05` (fixed), both
evaluated across the test_id sweep. 5% is unseen for the varied model; 0% and 15% are
unseen for both.

**Experiments B (joint fine-tuning) and C (encoder retraining with genuine-revisit
sampling)** run only if gates 2–3 pass (see §9), and only with approval for the compute.

## 7. Mapper and safeguards

The Phase I online mapper is extended, for all methods:

* candidate score = max over the node's stored frames;
* merge only if score ≥ τ **and** best − second best ≥ margin (rejects ambiguous matches);
* uncertain matches (τ − δ ≤ score < τ) are recorded as deferred hypotheses and never
  merged;
* **degree constraint (spatial consistency):** reject a merge that would give a node more
  than 4 distinct neighbours. A grid cell has at most 4;
* **conflict counter:** reported, not used for decisions;
* motion consistency enters through the fusion scores (B2–B5, LF, NSFN). Visual-only
  methods have none, by design.

**Thresholds (τ, margin) and method parameters** are chosen on `val_p05` by the Phase I
rule: maximise loop-closure recall subject to closure precision ≥ 0.9 and at least one
merge; otherwise maximise pair F1. The rule chosen is reported per method. Closure
coverage (accepted closures / true revisits) is always reported next to precision.

## 8. Metrics

* **Pairs:** AUROC, AP, genuine-revisit Recall@1/5 (database = frames ≥ 20 steps older),
  and per-type FPR at the val threshold.
* **Calibration** (probabilistic outputs only: NSFN, LF, B5, Platt-scaled visual): Brier
  score, ECE (15 equal-mass bins), and reliability diagrams. All are measured on the
  primary pair benchmark, whose 1:3 class balance is not the deployment base rate; this is
  noted wherever they are reported.
* **Maps**, using the corrected Phase I definitions:
  * closure precision, recall and coverage;
  * pairwise same-place precision/recall/F1;
  * false merges and missed revisits;
  * edge precision and recall;
  * node ratio and node purity;
  * **fragmentation** = fraction of true places spread over more than one node;
  * **collapse** = a maze where node purity < 0.5 or node ratio < 0.5;
  * collapse frequency = fraction of mazes collapsed;
  * **localization drift** (B1) = L1 distance between the dead-reckoned and true position
    at the end of the trajectory (aligned at t = 0);
  * runtime per maze.

  Maps are reported in aggregate, by percentile, and per maze.

## 9. Statistics and decision gates

* **Primary comparison:** NSFN (mean over 3 seeds, per maze) vs the strongest fair
  non-learned baseline on `test_id_p05`. Primary metric: per-maze pair F1.
  * Effect: mean paired difference, with a 95% CI from a bootstrap over mazes (2000
    resamples).
  * Safety co-primaries: false merges per maze, closure precision, collapse frequency.
  * Supported: the CI excludes 0 *and* collapse frequency does not increase.
  * Inconclusive: the CI includes 0.
* **Gate 1, evaluation validity:** before any NSFN training, all of these must hold:
  * injected slip frequency ≈ p, and it matches the native simulator at 5%;
  * B0 = oracle;
  * B1 is perfect at p = 0 and degrades with p;
  * genuine-revisit labels pass their tests;
  * the regression test against collapsed-map precision still passes.
* **Gate 2, learnable signal:** NSFN val AP on the primary pair benchmark must exceed LF
  and B5. If it does not, investigate inputs before adding complexity.
* **Gate 3, mapping benefit:** val pair F1 for NSFN ≥ strongest baseline; else analyse
  error propagation.
* **Gate 4, robustness:** check across shifts (§3).
* **Gate 5:** report positive, negative and inconclusive findings separately.

## Amendment log

* **A1 (2026-11-09, before any NSFN training).** The mapper threshold grid was refined from
  9 to 20 score quantiles (0.5 to 0.9999) for *all* methods. The 9-level grid made the
  ≥ 0.9-precision rule pick far lower recall for smooth log-odds scorers than for scorers
  with large discrete steps (seed-0 val: Prob-cnn R = 0.20 vs Gated-cnn R = 0.45), so it
  was an artefact of the grid, not of the methods. All val calibrations were re-run.
* **A2 (same time, secondary analysis only).** Each method is also reported at its
  val-chosen *max pair-F1* operating point, clearly labelled as secondary. The
  pre-registered primary comparison uses the §7 rule unchanged.
* **A3 (same time, before any NSFN training).** The §7 condition "at least one merge" let
  the rule pick degenerate points: seed-0 val, Gated-cnn-r4 had P = 1.0 at R = 0.000, i.e.
  a single merge. It was replaced by "closure recall ≥ 0.05". All val calibrations were
  re-run under A1 and A3 together; the superseded logs are kept in `experiments/phase2/logs/`.
