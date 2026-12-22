# LABYRINTH Phase I — results and assessment

All numbers come from runs recorded in `experiments/` (ledger: `experiments/ledger.csv`).
Learned models are reported as **mean ± std over 3 training seeds**, and 95% CIs on AP are
cluster-bootstrapped over mazes. Baselines are deterministic, so they have one value each.
Every threshold and mapper setting was chosen on **validation** and then frozen. Test splits
were used only by the final benchmark scripts.

Artifacts:
* `experiments/20261109-013837_benchmark_main/`: pair metrics, per-type slices, E3 slices,
  `summary.md`, and the E2 control in `e2_control/`
* `experiments/20261109-020551_mapping_main/`: E5 mapping metrics, per-trajectory metrics,
  and the calibration grids
* `artifacts/fig_place_recognition.png`, `artifacts/fig_mapping.png`,
  `artifacts/replay_gru_test_id_traj4.gif`

## Phase I status against the acceptance criteria

| Criterion | Status | Evidence |
|---|---|---|
| Functional Python repository | met | `labyrinth/`, CLI, uv project |
| Reproducible procedural mazes | met | tests: same seed gives the same maze for 4 generators |
| Validity-checked mazes | met | BFS validation on every maze; 400 mazes tested across 4 sizes × 4 generators |
| Partial visual observations | met | egocentric 7×7 line-of-sight view, rendered at 28×28 RGB with noise |
| No absolute location leakage | met | `obs.npz` holds agent-visible arrays only; tests show far or occluded map changes leave the view unchanged |
| Reproducible trajectory collection | met | test: same RNG gives the same trajectory; codes equal views re-rendered from ground truth |
| Correct place labels | met | tests check every pair type against ground truth |
| Leakage-resistant splits | met | maze-level splits, disjoint seeds, symmetry-invariant dedup across all splits (tested) |
| Functional PyTorch encoder | met | CNN and CNN+GRU |
| At least one genuinely trained model | met | 6 runs (3 seeds × 2 models), up to 2000 optimiser steps each |
| Non-learned baseline comparison | met | 4 visual baselines plus a privileged ceiling |
| Held-out evaluation | met | 4 test splits (+1 for mapping) |
| Checkpoint save/load | met | tests plus a real resume on CUDA |
| Automated tests | met | 61 tests, all passing (see the end of this document) |
| Reproduction commands | met | README |
| Scientific limitations | met | below |
| *Stretch:* CNN+GRU trained and compared | met | E2, including an overlap control |
| *Stretch:* learned mapping prototype + metrics | met, **negative result** | E5 |
| *Stretch:* visualization | met | 4-panel replay (GIF export or interactive) |

## Data

| split | mazes | frames | visited places | aliased-cell fraction (mean) |
|---|---|---|---|---|
| train | 240 | 46,800 | 14,292 | 0.55 |
| val | 60 | 11,700 | 3,558 | 0.60 |
| test_id | 60 | 11,700 | 3,588 | 0.57 |
| test_struct (rooms) | 48 | 16,194 | 4,982 | 0.71 |
| test_size (21, 31) | 36 | 35,730 | 10,616 | 0.77 |
| test_appearance (themes 4–5) | 60 | 11,700 | 3,570 | 0.49 |
| test_odom_noise | 30 | 8,880 | 2,651 | 0.60 |

The aliased-cell fraction is the share of free cells whose clean, rotation-invariant
7×7 view also occurs at another cell of the same maze. The collector visits 89–92% of free
cells on average.

## Training

GTX 1050 Ti (CUDA 12.6), batch of 48 pairs, AdamW (lr 1e-3, wd 1e-4), grad-clip 1.0, at
most 2000 steps, early stopping on val AP (patience 3). CNN: 475,362 parameters. CNN+GRU:
592,802 parameters, of which 8,256 (the unused CNN embedding head) receive no gradient.

| run | steps | stop | best val AP | final train loss | train time |
|---|---|---|---|---|---|
| cnn_s0 | 1500 | early stop | 0.681 | 0.468 | 148 s |
| cnn_s1 | 2000 | max | 0.694 | 0.444 | 158 s |
| cnn_s2 | 2000 | max | 0.692 | 0.453 | 162 s |
| gru_s0 | 2000 | max | 0.853 | 0.364 | 297 s |
| gru_s1 | 2000* | max | 0.832 | 0.392 | 371 + 125 s |
| gru_s1* | | | | | hit the 6-min guard at step 1250 under machine load, then resumed from `last.pt` to step 2000 |
| gru_s2 | 2000 | max | 0.837 | 0.400 | 358 s |

Pilot runs at 750 steps (`20261108-*`) are kept in the ledger but are **not** used in any
result. As a debugging check (not a result), both models overfit 64 fixed pairs
(loss 2.5 → 0.004; `scripts/overfit_check.py`).

![place recognition](../artifacts/fig_place_recognition.png)

## E1 — learned visual representation vs non-learned baselines

Same-place pair classification: 6000 fixed pairs per split, 50% positives. Rows are
test_id; the other splits appear in the figure and in `summary.md`.

| method (information) | AUROC | AP [95% CI] | Recall@1 | Recall@5 |
|---|---|---|---|---|
| untrained CNN (visual) | 0.481 | 0.497 [0.453, 0.536] | 0.142 | 0.281 |
| raw pixels (visual) | 0.497 | 0.506 [0.464, 0.550] | 0.177 | 0.309 |
| rotation-aware raw pixels (visual) | 0.743 | 0.665 [0.627, 0.700] | – | – |
| ring-DFT descriptor (visual, handcrafted) | 0.758 | 0.692 [0.658, 0.725] | 0.351 | 0.642 |
| **CNN, learned (visual)** | **0.790 ± 0.005** | **0.691 ± 0.003** | **0.369 ± 0.018** | **0.723 ± 0.028** |
| *clean-view equality (PRIVILEGED ceiling)* | *0.822* | *0.737* | – | – |

**Observed:**
* The CNN learns a rotation- and noise-robust place signal (chance is 0.50 AUROC).
* It beats the handcrafted ring-DFT descriptor on AUROC (+0.03) and Recall@5 (+0.08), but
  its AP is **the same** (0.691 vs 0.692).
* The CNN's AUROC (0.79) is close to the single-frame information ceiling (0.82). The rest
  of the gap is mostly *aliased negatives*: AUROC of aliased negatives vs all positives is
  0.465 for the CNN and 0.5 by construction for the ceiling. No single-frame method can
  separate them.
* At a strict operating point (val FPR ≤ 1%), recall is only about 2%. Confident
  single-frame matches are rare.

## E2 — temporal context (CNN vs CNN+GRU, same data, loss, steps)

| split | CNN AUROC | GRU AUROC | CNN AP | GRU AP |
|---|---|---|---|---|
| test_id | 0.790 ± 0.005 | **0.888 ± 0.007** | 0.691 ± 0.003 | **0.847 ± 0.012** |
| test_struct | 0.783 ± 0.002 | 0.835 ± 0.003 | 0.692 ± 0.001 | 0.772 ± 0.003 |
| test_size | 0.787 ± 0.004 | 0.857 ± 0.010 | 0.690 ± 0.004 | 0.805 ± 0.018 |
| test_appearance | 0.740 ± 0.012 | 0.798 ± 0.008 | 0.660 ± 0.020 | 0.753 ± 0.008 |

**Confound found and controlled.** Two frames close in time share most of their 8-frame
input windows. At the operating threshold the GRU recalls 11% of *same-visit* positives
but only about 2% of *revisits*, and its loop-closure Recall@1 does **not** improve
(0.327 ± 0.035 vs 0.369 ± 0.018 on test_id). The control re-evaluates on revisit positives
and on negatives whose frames are at least 8 steps apart (no window overlap), with thresholds
re-calibrated on val pairs filtered the same way:

| split (pairs ≥ 8 steps apart) | CNN AUROC | GRU AUROC | single-frame ceiling (privileged) |
|---|---|---|---|
| test_id | 0.792 ± 0.005 | **0.833 ± 0.008** | 0.800 |
| test_struct | 0.773 ± 0.008 | 0.770 ± 0.002 | 0.803 |
| test_size | 0.782 ± 0.007 | 0.800 ± 0.008 | 0.799 |
| test_appearance | 0.729 ± 0.015 | 0.751 ± 0.011 | 0.798 |

**Observed:**
* Roughly half of the raw GRU gain came from window overlap.
* In-distribution, the GRU still exceeds the single-frame information ceiling on true
  revisits (0.833 vs 0.800, all 3 seeds above it). So it uses information beyond the
  current frame.
* That advantage **shrinks on larger mazes, is absent on the held-out rooms family, and
  is small under unseen themes**.

**Not shown:** that the GRU forms a persistent spatial memory. Its window is 8 steps, and it
does not improve retrieval of long-range revisits.

## E3 — perceptual aliasing

* Aliasing is pervasive (49–77% of cells are aliased per split). Aliased negatives are the
  dominant failure: CNN AUROC is 0.465 on them, below chance, because noise makes true
  positives look slightly less alike than identical-looking different places. The GRU
  reaches 0.61–0.72 on them.
* Landmark density (0 / 0.05 / 0.15 of border walls) changed AP by at most about 0.06,
  with no consistent ordering. The privileged ceiling moved just as little, which means
  these densities barely reduce aliasing in a 7×7 view. **The landmark knob is too weak to
  serve as the E3 aliasing control.** A per-pair aliasing measure (clean-view equality) is
  the informative slice; see the per-type tables in `summary.md`.

## E4 — generalisation

* **Structure (rooms) and size:** CNN AUROC is stable (0.78–0.79). Retrieval degrades
  sharply with more candidate places (Recall@1: 0.37 on test_id, 0.24 on rooms, 0.16 on
  21×21 and 31×31).
* **Appearance:** CNN AUROC drops to 0.740 ± 0.012. The rotation-invariant ring-DFT
  descriptor is *not* affected (0.763). The learned model has partly fit the training
  colours and textures.
* **Calibration does not transfer.** Under unseen themes, the CNN's val threshold fires
  almost never (recall 0.2%), while ring-DFT's over-fires (FPR 8.9% against the 1% target).

![mapping](../artifacts/fig_mapping.png)

## E5 — topological mapping from embeddings: negative result

Mapper settings were selected on val. **No embedding reached the 0.9 loop-closure precision
target on val** (best-F1 fallback used). The table shows test_id; the full table is in
`mapping_metrics.csv`.

| mapper (information) | closure precision | closure recall | wrong merges | pair F1 | nodes / places | edge precision |
|---|---|---|---|---|---|---|
| no closure (moved flag only) | – | 0.000 | 0 | 0.000 | 1.71 | 1.000 |
| ring-DFT + moved flag | 0.212 | 0.242 | 2311 | 0.207 | 0.98 | 0.576 |
| CNN + moved flag | 0.203 ± 0.026 | 0.348 | 3513 | 0.265 ± 0.027 | 0.58 | 0.427 |
| CNN+GRU + moved flag | 0.212 ± 0.057 | 0.270 | 2763 | 0.250 ± 0.039 | 0.83 | 0.534 |
| dead reckoning (proprioception + memory) | 1.000 | 1.000 | 0 | 1.000 | 1.00 | 1.000 |
| *oracle (PRIVILEGED)* | *1.000* | *1.000* | *0* | *1.000* | *1.00* | *1.000* |

Under 5% silent turn slips (`test_odom_noise`), dead reckoning falls to pair F1 0.466 and
closure precision 0.604. That is still far better than every vision-based mapper there
(pair F1 0.146–0.159).

**Observed:**
1. With exact odometry, mapping is solved without vision. Under that sensor model the
   learned component is not needed.
2. Pairwise recognition quality at this level (AUROC 0.79–0.89) is **far too low for online
   loop closure**. A mapper compares each new place against every node, so even a 1%
   pair-level FPR yields thousands of wrong merges. Higher pair AUROC from the GRU did not
   give better maps.
3. The next step must fuse odometry with visual evidence rather than replace it.

## What has and has not been demonstrated

Demonstrated (with the evidence above):
* The pipeline is correct and reproducible end to end: generation, validation, leakage-free
  splits, training, held-out evaluation, mapping, and visualisation.
* A small CNN learns a rotation- and noise-robust place embedding that approaches the
  single-frame information ceiling in-distribution. It matches but does not clearly beat a
  well-designed handcrafted descriptor.
* An 8-step recurrent context exceeds the single-frame ceiling on true revisits in
  in-distribution mazes. This advantage does not transfer to the held-out maze family.
* Learned visual loop closure is currently not useful for mapping, and odometry dominates.

Not demonstrated / open hypotheses:
* Persistent or long-range spatial memory, or a learned map. The GRU window is 8 steps.
* That learned representations generalise better than handcrafted invariants, especially
  under appearance shift.
* That any learned component improves navigation. No navigation policy was trained in Phase I.

## Limitations

* **Observation model:** omnidirectional view (no field-of-view cone), no goal rendering,
  small 7×7 window, synthetic textures. Visual difficulty is far below real imagery.
* **Data:** the collector is privileged (true-graph DFS plus BFS walks), so the trajectory
  statistics are not those of a learned explorer. Positives and negatives are always
  within one maze.
* **Odometry:** exact by default, which makes dead reckoning perfect. Only one noise model
  (turn slips at 5%) was tested.
* **Compute:** about 2,000 steps per model, one architecture size, no hyper-parameter search.
  Models were still improving slightly for the GRU. Results may change with longer training.
* **Seeds:** 3 training seeds. Baseline CIs reflect test-set sampling only.
* **Mapper:** greedy and online, with no geometric verification and no multi-hypothesis
  tracking. Its calibration grid is coarse (12 thresholds × 3 margins), and selection fell
  back to best F1 because the precision target was infeasible.
* **Determinism:** data, pairs and evaluation renders are seeded per frame and reproducible.
  CUDA training used `cudnn.deterministic`; repeated CNN runs reproduced val AP to 4
  decimals at step 250, but GRU and cuDNN kernels are not guaranteed bit-identical across
  machines.
* **Engineering:** the CNN+GRU carries 8,256 unused parameters (the CNN embedding head).
  Removing them would break existing checkpoints and is left for Phase II. All runs record
  `git_sha = no-commit` because nothing had been committed when they ran.
* **Bugs found and fixed during Phase I** (each documented in its commit or code comments):
  * the validation scorer moved the model to the CPU;
  * resume failed on CUDA because of the RNG state;
  * resume overwrote the run's seed metadata (one run's metadata was corrected in place);
  * the loop-closure precision metric rewarded collapsed maps (fixed before the reported
    E5 run; the aborted run's log is kept as `experiments/logs/mapping_main_ABORTED_flawed_metric.log`).

## Next phase — highest-value experiment

**Odometry-visual fusion for loop closure under realistic odometry noise.** Train the
recurrent model to predict same-place probability *conditioned on the dead-reckoned
relative pose and its uncertainty* (noisy turns and slips at several rates). Evaluate the
resulting mapper against dead reckoning alone on `test_odom_noise`-style splits.

The hypothesis is that vision adds value **only** where odometry is uncertain. This is the
first experiment in which the learned component could beat its proprioceptive baseline
under equal information.

Supporting changes:
* a forward field-of-view cone, so that aliasing grows with heading;
* long-range revisit training pairs (time gap ≥ 50 steps) instead of mostly short-gap pairs;
* a geometric-consistency check before merges.

## Test suite (final run)

`python -m pytest` with the project venv: **61 passed** (77.6 s, CPU) after the last code
change to the mapper and trainer. After the final cosmetic fix to `export_replay`, the
integration test was re-run and passed. Coverage:

* environment: generation, validity, occlusion, no leakage, Gymnasium `check_env`,
  termination and truncation, reset reproducibility
* dataset: trajectory/view consistency, reproducibility, no cross-split maze duplicates,
  pair-label correctness for all 5 types, window boundaries
* models: shapes, gradients, history sensitivity, checkpoint round trip, inference without
  side effects, equality of the GRU feature-cache and image paths
* mapping: perfect, weak-evidence, ambiguous-match, wrong-merge, collapse, oracle and
  dead-reckoning cases
* end to end: build → train → resume (identity preserved) → benchmark → map → replay

Two test failures in the first full run were investigated: an under-budgeted coverage
assertion in a test, and the unused GRU head parameters (documented above). Both were
resolved as described.
