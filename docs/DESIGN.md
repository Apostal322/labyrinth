# LABYRINTH — Phase I design

## Research question

Can neural networks learn spatial representations from sequences of partial, egocentric
visual observations that let them recognise previously visited places and support a
topological map of a maze they have never seen?

Phase I targets the learning problem underneath that question: **visual place recognition
under perceptual aliasing**, with and without temporal context, and whether learned
embeddings can drive loop closure in a topological mapper.

## System overview

```
generator.py ──► Maze (grid, decor, start, goal, seed)     validate_maze(): BFS checks
     │                 │
     │           difficulty.py: structural descriptors (+ aliasing rate)
     ▼
simulator.py  MazeSimulator / LabyrinthEnv (Gymnasium)
     │  agent-visible: egocentric 7×7 view codes, prev commanded action, moved flag
     │  privileged:    position, heading, true action effect
     ▼
trajectories.py  privileged DFS explorer (data collector only)
     ▼
generate.py   data/<name>/<split>/{obs.npz, labels.npz, mazes.npz, trajectories.csv}
     ▼
place_pairs.py  SplitData (renders noisy RGB on the fly), PairSampler (hard negatives)
     ▼
place_recognition.py  VisualEncoder (CNN) | TemporalEncoder (CNN+GRU) + PairScorer
     ▼
trainer.py   bounded training, val-AP model selection, checkpoints, TensorBoard, ledger
     ▼
benchmark.py (E1–E4)      mapping.py + mapping_benchmark.py (E5)      replay.py (viz)
```

## Environment

* **Grid.** Odd-sized square grid; lattice cells at odd coordinates; 4-connected movement.
* **Generators.** `dfs` (perfect, long corridors), `prim` (perfect, many short dead ends),
  `loopy` (DFS plus about 15% of interior walls removed, so the graph has cycles), and
  `rooms` (DFS plus identical 3×3-cell rooms with a regular pillar pattern, i.e. deliberate
  repeated geometry). Structure, landmark decoration and start/goal use separate RNG streams
  spawned from one `SeedSequence([seed, size, generator])`, so changing the landmark
  density never changes topology.
* **Validity** is checked by graph search on every generated maze (`validate_maze`). It
  requires a square, odd-sized grid; a wall border; a free start and a free goal, distinct
  from each other; the goal reachable; no disconnected free regions; and decor only on walls.
* **Landmarks.** A configurable fraction of walls bordering free space carry one of 3
  *shared* landmark types. They are partial cues, never unique identifiers.

## Observation model (policy-visible information)

| Component | Content |
|---|---|
| view codes | 7×7 window centred on the agent, line-of-sight occlusion (conservative at corners), rotated so the agent faces up. Codes: unknown, floor, wall, wall+landmark k |
| rendering | each cell becomes a 4×4 RGB tile from a *theme* (colours + texture), giving a 3×28×28 image |
| sensor noise | per-frame cell dropout (5%, partial occlusion), brightness jitter (±15%), pixel noise (σ = 0.03) |
| proprioception | commanded previous action (0 forward, 1 left, 2 right, 3 none) and a `moved` flag |

Never exposed to models: coordinates, world-frame heading, the map, the goal (not
rendered at all in Phase I), distances, seeds, place IDs. `obs.npz` physically contains
only agent-visible arrays (asserted by `test_obs_file_has_no_privileged_arrays`).

The view is omnidirectional, so views at one cell under different headings are exact
90° rotations of each other. Orientation invariance is therefore learnable, and it is
also available to the handcrafted baselines.

**Perceptual aliasing is real and measured.** Within a maze, 49–77% of free cells (mean per
split) share their clean rotation-invariant view with at least one other cell
(`aliased_cell_frac` in `trajectories.csv`). For those cells, single-frame place
recognition is *impossible in principle*, which is exactly what makes temporal context
worth testing.

**Odometry.** Exact by default. `turn_slip_prob` makes a commanded turn silently fail
while it is still reported as executed. This creates heading drift for dead reckoning, while
the `moved` flag stays accurate.

## Data

* **Collector (PRIVILEGED).** A DFS explorer with backtracking on the true graph, random
  in-place look-arounds (p = 0.2 per arrival), then BFS walks to random targets, which
  produce long-range revisits from new directions. Trajectory length is 3 × the number of
  free cells (capped at 1500). The collector is never evaluated as an agent.
* **Splits** are at the maze level, with disjoint seed ranges per split. Every maze is also
  hashed up to the 8 dihedral symmetries, and duplicates are rejected across *all* splits.

| split | purpose | generators | sizes | themes |
|---|---|---|---|---|
| train | optimisation | dfs, prim, loopy | 9, 15 | 0–3 |
| val | model selection, threshold & mapper calibration | dfs, prim, loopy | 9, 15 | 0–3 |
| test_id | in-distribution | dfs, prim, loopy | 9, 15 | 0–3 |
| test_struct | held-out family | rooms | 15 | 0–3 |
| test_size | larger mazes | dfs, prim, loopy | 21, 31 | 0–3 |
| test_appearance | unseen colours + textures | dfs, prim, loopy | 9, 15 | 4–5 |
| test_odom_noise | E5 with 5% turn slips | dfs, prim, loopy | 15 | 0–3 |

Landmark density is drawn from {0, 0.05, 0.15} per maze, independently of generator
and size. E3 slices results by it.

## Place-recognition labels and pairs

All pairs come from one trajectory (one maze), because that is the mapping use case.

* positive `same_visit`: same cell, same contiguous stay (different heading/time)
* positive `revisit`: same cell, different visits
* negative `near`: different cells at Manhattan distance 1–2
* negative `aliased`: different cells whose *clean* rotation-invariant views are identical
* negative `random`: any other cell in the maze

Training batches are 50% positives (half of them revisits where possible) and 50%
negatives (1/3 of each type). Evaluation uses fixed, seeded pair sets of 6000 pairs per split.

## Models

* **VisualEncoder (E1).** conv3×3(32) → conv s2(32) → conv s2(64) → conv(64) → FC 128 → FC 64,
  L2-normalised (475k parameters including the scorer).
* **TemporalEncoder (E2).** The same CNN as a per-frame feature extractor; the GRU
  (hidden 128) consumes [CNN features, one-hot previous action, moved flag] over a
  **causal** 8-frame window; head(GRU state ⊕ current-frame features) → 64-d,
  L2-normalised (593k parameters).
* **Objective.** Pairwise sigmoid-contrastive loss,
  `P(same) = σ(s·cos(e_a, e_b) + b)` with learned `s` and `b`, trained with BCE. It was chosen
  because it (1) gives metric embeddings for retrieval and mapping, (2) gives a probability
  that can be thresholded, and (3) consumes explicitly mined hard negatives, without the large
  in-batch negative sets InfoNCE needs.
* **Fair comparison.** CNN and GRU see the same data, loss, optimiser, step budget
  (2000 steps × 48 pairs) and selection rule (best val AP).

## Evaluation protocol

* **Thresholds** are calibrated on **val pairs** at FPR ≤ 1% and frozen. Test splits are
  never used for any choice.
* **Metrics:** AUROC, AP (95% CI from a cluster bootstrap over mazes), precision, recall
  and FPR at the operating threshold; per-type recall/FPR; and loop-closure retrieval
  Recall@1/5. Retrieval searches only frames at least 10 steps older and counts only queries
  with a true earlier visit.
* **Baselines, by information category:**
  * A (visual only): untrained CNN, raw-pixel cosine, rotation-aware raw-pixel cosine,
    handcrafted rotation-invariant ring-DFT descriptor.
  * B (visual or proprioceptive + explicit memory): dead-reckoning mapper.
  * C (PRIVILEGED, a ceiling only): clean-signature equality; oracle mapper using true cells.

## Topological mapper (E5)

The mapper is online and causal. A turn (`moved == False`) attaches the frame to the current node. A
movement event scores all other nodes by the max cosine against their stored views. It
**merges** only if `best ≥ τ` and `best − second ≥ margin`; otherwise it creates a new node
(when `best ≥ τ − 0.05` it records a *deferred hypothesis* and never merges it). Every move
adds an edge. τ and the margin are chosen **on val** per embedding method: the highest
loop-closure recall subject to closure precision ≥ 0.9, or, if that target is infeasible
(it was for every method in Phase I), the highest pairwise same-place F1.

**Map evaluation never compares node IDs.** It uses:

* pairwise same-place precision/recall/F1 over movement events;
* loop-closure precision and recall, with incorrect merges and missed revisits counted. A
  merge is correct iff the chosen node already holds an earlier event at the same true cell;
* node ratio (#nodes / #true places) and node purity;
* edge precision and recall after labelling each node with the majority true cell of its events;
* hop-distance distortion between the predicted graph and the traversed true graph.

## Reproducibility

* Every run directory holds the resolved config, git SHA, package versions, dataset
  version hash, metrics JSONL, TensorBoard logs, `best.pt` and `last.pt`. Checkpoints are
  written atomically and carry the optimiser and RNG states, so `--resume` continues exactly.
* `experiments/ledger.csv` is append-only. Run directories are timestamped and never overwritten.
* **Nondeterminism.** Training ran on CUDA with `cudnn.deterministic = True`, but GRU and
  some CUDA reductions are not guaranteed bit-identical across runs or GPUs. Data
  generation, pair sampling and evaluation rendering are fully deterministic (seeded per
  frame).
