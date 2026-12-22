![Labyrinth](docs/assets/project-header.svg)

# Labyrinth

Evaluate what an agent can infer from a small egocentric view. Start with the [place-recognition results](docs/RESULTS.md), then follow the [navigation experiments](docs/PHASE_IV_RESULTS.md) and the [partially observable benchmark](docs/PHASE_V_RESULTS.md).

**Learning to Map, Remember, and Navigate Unseen Worlds**

An ML-first research codebase for **learned spatial representations from partial
egocentric vision**. An agent moves through procedurally generated mazes and sees only a
noisy, occluded 7×7 egocentric view. Neural models learn to tell whether two experiences
come from the **same physical place**, under heavy perceptual aliasing. The learned
embeddings then drive **loop closure in a topological mapper**, which is evaluated against
ground truth without ever giving the model coordinates.

Phase I status, measured results and limitations: [docs/RESULTS.md](docs/RESULTS.md).
Design, information budget and protocol: [docs/DESIGN.md](docs/DESIGN.md).

## What is in the box

| Component | Module |
|---|---|
| Procedural mazes (DFS, Prim, loopy, rooms-with-repeated-geometry), BFS validity checks | `labyrinth/environments/generator.py`, `maze.py` |
| Structural descriptors (dead ends, junctions, cycle rank, diameter, corridors, aliasing rate) | `labyrinth/environments/difficulty.py` |
| Egocentric line-of-sight observations, visual themes, sensor noise | `labyrinth/environments/observations.py` |
| Simulator with privileged state kept separate; Gymnasium `LabyrinthEnv` | `labyrinth/environments/simulator.py` |
| Trajectory collection, maze-level leakage-checked splits | `labyrinth/datasets/` |
| Pair labels with hard negatives (near / aliased / random) | `labyrinth/datasets/place_pairs.py` |
| CNN encoder, CNN+GRU temporal encoder, sigmoid-contrastive pair scorer | `labyrinth/models/place_recognition.py` |
| Bounded trainer: val-AP selection, early stopping, resume, TensorBoard, run ledger | `labyrinth/training/` |
| Baselines (raw pixels, rotation-aware pixels, ring-DFT descriptor, random CNN, privileged ceiling) | `labyrinth/evaluation/baselines.py` |
| Held-out benchmark (E1–E4), cluster-bootstrap CIs, retrieval Recall@K | `labyrinth/evaluation/benchmark.py` |
| Topological mapper + graph metrics, dead-reckoning and oracle mappers (E5) | `labyrinth/models/mapping.py`, `labyrinth/evaluation/mapping_benchmark.py` |
| 4-panel replay (ground truth / observation / learned map / model info) | `labyrinth/visualization/replay.py` |

## Setup

Python 3.12 with [uv](https://docs.astral.sh/uv/). Torch comes from the CUDA 12.6 index;
the same wheel runs on CPU.

```bash
uv sync --extra dev
```

## Reproduce

Every command below was run for the reported results. Run them from the repo root.

```bash
uv run python -m labyrinth.cli generate --size 21 --seed 42 --generator loopy --landmarks 0.05
```

```bash
uv run python -m labyrinth.cli build-dataset --config configs/dataset.yaml
```

```bash
uv run python scripts/overfit_check.py cuda
```

```bash
PY="uv run python" bash scripts/train_all.sh
```

```bash
uv run python -m labyrinth.cli benchmark --checkpoints experiments/*_s?/best.pt --tag benchmark_main
```

```bash
uv run python scripts/e2_overlap_control.py --checkpoints experiments/*_s?/best.pt --out experiments/<benchmark_dir>/e2_control
```

```bash
uv run python -m labyrinth.cli map --checkpoints experiments/*_s?/best.pt --tag mapping_main
```

```bash
uv run python scripts/summarize.py --bench experiments/<benchmark_dir> --map experiments/<mapping_dir>
```

```bash
uv run python scripts/make_figures.py --bench experiments/<benchmark_dir> --map experiments/<mapping_dir>
```

```bash
uv run python -m labyrinth.cli visualize --checkpoint experiments/<gru_run>/best.pt --split test_id --traj 4 --out artifacts/replay_gru.gif
```

```bash
uv run python -m pytest
```

Notes:

* `train_all.sh` runs 6 trainings sequentially (3 seeds × CNN/GRU, at most 2000 steps ×
  48 pairs each, early stopping on val AP). Each run took 2.5–6 minutes on a GTX 1050 Ti
  under load. To train without a GPU, set `training.device: cpu` in the configs; steps are
  then about 4× slower. The 6-minute guard (`max_minutes`) can stop a run early. Continue
  it with `train --config <cfg> --resume experiments/<run>/last.pt`, as was needed for
  `gru_s1`.
* `experiments/*_s?/best.pt` matches the six runs from `train_all.sh`. In this
  repository's own `experiments/`, it would also match the two 750-step pilot runs
  (`20261108-*`); the reported results used only the `20261109-*` runs, as listed in
  `benchmark.json`.
* The dataset build is deterministic. Rebuilding with the CLI reproduced every array
  byte-for-byte (dataset version `7cba91e6ec1f`).
* `visualize --interactive` opens a matplotlib window: space pauses, ←/→ step, +/− change
  speed, `m` toggles the full map and the observed-only view, and `r` restarts. Interactive
  mode was **not exercised** in this session; only the headless GIF/PNG export was run.
* Training curves are written as TensorBoard event files in `experiments/<run>/tb/`.

## Phase II — uncertainty-aware sensor fusion

Phase II asks whether a learned model can fuse *unreliable* odometry (silent turn slips)
with visual evidence and build better maps than dead reckoning and than equally informed
non-learned fusion.
* Protocol (pre-registered, with amendments): [docs/PHASE_II_DESIGN.md](docs/PHASE_II_DESIGN.md)
* Results: [docs/PHASE_II_RESULTS.md](docs/PHASE_II_RESULTS.md)

In short:
* At 5% slips, the Neural Spatial Fusion Network (a 5.9k-parameter head on frozen Phase I
  encoders) beats the strongest non-learned fusion by +0.021 map F1 [0.012, 0.030], with
  slightly more false merges.
* It does not beat dead reckoning when odometry is exact, under unseen visual themes, or on
  long trajectories, where its motion branch extrapolates poorly.

Reproduce, in order. Every command was run for the reported results.

```bash
uv run python -m labyrinth.phase2 build-data --config configs/dataset_v2.yaml
```

```bash
uv run python -m labyrinth.phase2 gate1
```

```bash
uv run python -m labyrinth.phase2 baselines --seeds 0 1 2
```

```bash
uv run python -m labyrinth.phase2 train
```

```bash
uv run python -m labyrinth.phase2 evaluate
```

```bash
uv run python -m labyrinth.phase2 primary
```

```bash
uv run python scripts/phase2_report.py
```

```bash
uv run python scripts/phase2_secondary.py
```

```bash
uv run python scripts/phase2_failure_dt.py
```

```bash
uv run python -m labyrinth.phase2 visualize --method NSFN --seed 0 --split test_id_p05 --traj 4 --out artifacts/phase2_replay_NSFN.gif
```

Notes:
* Phase II requires the Phase I dataset and the six Phase I checkpoints. Their paths are
  listed in `ENCODERS` in `labyrinth/phase2.py`.
* Training and evaluation settings are the constants in `labyrinth/phase2.py`:
  `VARIANTS`, `GATED_R`, `PROB_GRID`, the threshold grid in
  `labyrinth/evaluation/fusion_benchmark.py`, and the defaults in
  `labyrinth/training/train_fusion.py`.
* The values each run actually used are saved under `experiments/phase2/`:
  `calibration/*.json`, `runs/*/summary.json` and `val_selection.json`.
* `visualize --method` accepts `NSFN`, `NSFN-varied`, `Prob-gru`, `LF-gru`,
  `Gated-cnn-r0` and the others in `val_baselines.csv`, or `B1`.

## Phase III — reliability-aware fusion, protected evaluation

Phase III asks whether a fusion model can trust odometry when it is reliable, use vision
when it is not, and stay stable over longer trajectories.
* Protocol (pre-registered, with amendments B1–B3): [docs/PHASE_III_PROTOCOL.md](docs/PHASE_III_PROTOCOL.md)
* Diagnosis and design: [docs/PHASE_III_DESIGN.md](docs/PHASE_III_DESIGN.md)
* Results: [docs/PHASE_III_RESULTS.md](docs/PHASE_III_RESULTS.md)
* Decision-rule output (machine-readable): [docs/phase3_protected_analysis.json](docs/phase3_protected_analysis.json)

Outcome in brief (protected sets, 3 seeds, paired maze bootstrap):
* The final model (A4: analytic one-slip prior + bounded learned residual) beats the
  strongest non-learned fusion at 5% turn slips: map pair F1 0.630 vs 0.619,
  **+0.011 [0.004, 0.019]**, with all pre-registered safety conditions met.
* The exact-odometry safety bound **fails** (0.976 against 0.99), and all five hypotheses
  H1–H5 are falsified by their registered criteria.
* On trajectories of up to 4000 steps every fusion method loses to dead reckoning by pair
  F1, though with about 15 times fewer false merges.
* An augmentation-trained CNN recovers +0.067 map F1 under unseen colours and textures.

All confirmatory numbers come from **protected** splits in `data/labyrinth_v3`.
* They are hashed in `docs/phase3_protected_manifest.json`.
* Loading them requires `LABYRINTH_PROTECTED_EVAL=1`.
* They were evaluated once, after `experiments/phase3/frozen.json` was written.

Reproduce, in order. Every command was run for the reported results.

```bash
uv run python -m labyrinth.phase3 build-data --config configs/dataset_v3.yaml
```

```bash
uv run python scripts/phase3_diagnose.py
```

```bash
uv run python -m labyrinth.phase3 prep
```

```bash
uv run python scripts/phase3_prior_select.py
```

```bash
uv run python -m labyrinth.phase3 train --short
```

```bash
uv run python -m labyrinth.cli train --config configs/training_cnn_aug.yaml --seed 0
```

(Repeat the previous command with `--seed 1` and `--seed 2`.)

```bash
uv run python -m labyrinth.phase3 dev --methods B5 B6 A1 A2 A3 A4 --splits dev_p05 dev_p00
```

```bash
uv run python -m labyrinth.phase3 select
```

```bash
uv run python -m labyrinth.phase3 train-h5
```

```bash
uv run python -m labyrinth.phase3 dev-h5
```

```bash
uv run python -m labyrinth.phase3 dev --methods A4-short A4 B6 A1 --splits dev_long_p05 --tag _h2
```

```bash
uv run python -m labyrinth.phase3 freeze
```

```bash
LABYRINTH_PROTECTED_EVAL=1 uv run python -m labyrinth.phase3 protected
```

```bash
LABYRINTH_PROTECTED_EVAL=1 uv run python -m labyrinth.phase3 protected-gap
```

```bash
uv run python scripts/phase3_report.py
```

Notes:
* The protected evaluation refuses to run if the manifest or any protected file changed
  since the freeze, or if results already exist. It runs once.
* The reported run was interrupted by a session restart after 9 of 13 splits and finished
  with `phase3 protected --resume`, which keeps completed splits and evaluates only the
  missing ones (protocol amendment B3).
* `phase3 train --short` trains A1–A4 and their short-only ablations for 3 encoder seeds.
  Its inputs use the online-estimated reliability (setting E).
* `phase3 train` reproduces the post-amendment-B2 models. The pre-B2 runs and dev results
  are archived in `experiments/phase3/superseded_B2/`.

## Phase IV — navigation in unseen mazes

Phase IV asks whether the agent can reach an exit it has never seen, in mazes it has never
seen, and which learned components help it do so.
* Protocol (pre-registered, amendments A1–A2): [docs/PHASE_IV_PROTOCOL.md](docs/PHASE_IV_PROTOCOL.md)
* Design: [docs/PHASE_IV_DESIGN.md](docs/PHASE_IV_DESIGN.md)
* Results: [docs/PHASE_IV_RESULTS.md](docs/PHASE_IV_RESULTS.md)
* Machine-readable: `docs/phase4_test_analysis.json` (registered rules),
  `docs/phase4_paired_test.json`, `docs/phase4_posthoc_analysis.json`

Outcome in brief (frozen test sets, evaluated once; 5% silent turn slips; actions per free cell):
* A frontier agent with a belief map reaches the unknown exit in every in-distribution
  test maze. A learned frontier ranker matches the handcrafted rules and does not beat
  them: success within budget 0.604 against 0.600, **+0.004 [−0.078, +0.085]** (H2 inconclusive).
* It is worse on larger mazes: 31×31, success within budget −0.178 [−0.289, −0.067] (H4 not supported).
* DAgger did not improve on behaviour cloning, and is worse on 51×51 mazes.
* The Phase I–III mapping models make navigation **worse** than dead reckoning:
  +0.516 actions [+0.133, +0.882] (H1 not supported). Closure verification changes nothing (H5).
* A persistent map is necessary (H3 supported), for handcrafted and learned policies alike.
* Post-hoc: comparing two consecutive views detects every silent turn slip, so the noise
  model of Phases II–IV never required learned mapping. See results §4.

Reproduce, in order. Every command was run for the reported results, with the project
interpreter that `uv run` resolves to (`.venv`).

```bash
uv run python -m labyrinth.phase4 manifest
```

```bash
uv run python -m labyrinth.phase4 mapping
```

```bash
uv run python -m labyrinth.phase4 baselines
```

```bash
uv run python -m labyrinth.phase4 train --tags nse nse_im nse_m30 nse_m0 nse_nostart
```

```bash
uv run python -m labyrinth.phase4 freeze
```

```bash
LABYRINTH_NAV_TEST=1 uv run python -m labyrinth.phase4 test
```

```bash
uv run python -m labyrinth.phase4 report
```

Post-hoc diagnostics (validation and development data only; `paired` and `summary` read stored results):

```bash
uv run python scripts/phase4_posthoc.py paired
```

```bash
uv run python scripts/phase4_posthoc.py nostart --budget 1140
```

```bash
uv run python scripts/phase4_posthoc.py val-policies
```

```bash
uv run python scripts/phase4_posthoc.py exit-shift
```

```bash
uv run python scripts/phase4_posthoc.py shortcut
```

```bash
uv run python scripts/phase4_posthoc.py view-check
```

```bash
uv run python scripts/phase4_posthoc.py phase3-retro
```

```bash
uv run python scripts/phase4_posthoc.py summary
```

Single evaluations and replays:

```bash
uv run python -m labyrinth.phase4 run --policy nearest --mapping vo --set val --out experiments/phase4/run.csv
```

```bash
uv run python -m labyrinth.phase4 replay --policies utility_tuned nse --set val --index 57 --out artifacts/phase4_replay_val57.gif --every 3 --max-frames 100
```

Notes:
* The training command was run once under a 2-hour kill timer (`timeout 7500`), which it
  reached: `nse_m0` has two seeds and `nse_nostart` was not trained (amendment A1). Run
  without a timer it trains all five models.
* The test command refuses to run twice. The reported run stopped on an exception after 85
  of 165 groups and was finished with `phase4 test --resume` after a logged fix (amendment A2).
* Test sets load only with `LABYRINTH_NAV_TEST=1`. `scripts/phase4_posthoc.py` refuses to
  run when that variable is set.
* The `nostart` command was wrapped in `timeout 1200` (20 minutes).

## Phase V — learning under genuine partial observability (in progress)

Phase V rebuilds the benchmark before training anything, because Phase IV's sensor made
localization trivial. Status: **benchmark validated on development mazes; no neural model
trained yet.**
* Protocol with pre-registered gates and amendment A1: [docs/PHASE_V_PROTOCOL.md](docs/PHASE_V_PROTOCOL.md)
* Environment specification: [docs/PHASE_V_ENVIRONMENT.md](docs/PHASE_V_ENVIRONMENT.md)
* Estimators and audit: [docs/PHASE_V_DESIGN.md](docs/PHASE_V_DESIGN.md)
* Results so far: [docs/PHASE_V_RESULTS.md](docs/PHASE_V_RESULTS.md)

Labyrinth-POMDP has a forward field of view, noisy sensing, turn and forward-move errors
and noisy movement reports. In the default configuration (C5) two consecutive frames
identify 49.8% of motion errors (99.0% under the Phase IV sensor). A map-less
multi-hypothesis estimator reaches a place-consistency F1 of 0.754, against 0.165 for the
two-frame estimator and 0.982 for an exact filter that knows the map. The first registered
audit passed no configuration; the diagnosis and corrections are in the protocol.

Commands, all run for the reported numbers (project interpreter, `.venv`):

```bash
uv run python -m labyrinth.phase5 throughput --config C5
```

```bash
uv run python -m labyrinth.phase5 audit --config C5
```

(Repeat the audit for `C0` to `C7`.)

```bash
uv run python -m labyrinth.phase5 gates
```

```bash
uv run python -m labyrinth.phase5 pilot
```

```bash
uv run python -m labyrinth.phase5 manifest
```

```bash
uv run python -m labyrinth.phase5 build-data --sets val val_long train
```

```bash
uv run python -m labyrinth.phase5 profile --iters 5 --max-seconds 80
```

```bash
uv run python -m pytest tests/test_phase5_env.py tests/test_phase5_estimators.py tests/test_phase5_data.py -q
```

The manifest is frozen; `manifest` refuses to overwrite it. `phase5 train` exists and is
tested on tiny data, but the registered training runs have not been executed.

## Repository layout

```
configs/      dataset*.yaml, training_*.yaml, phase4_navigation.yaml, phase5_*.yaml
labyrinth/    environments/ datasets/ models/ training/ evaluation/ visualization/ navigation/ pomdp/ utils/
              cli.py, phase2.py, phase3.py, phase4.py, phase5.py
scripts/      training and report scripts per phase; phase4_posthoc.py
tests/        environment, dataset, model, mapping, fusion, navigation, end-to-end integration
docs/         design, protocol and results per phase; manifests and analysis files
data/         generated datasets (git-ignored)
experiments/  run directories, per-episode results, logs (git-ignored)
artifacts/    figures and replays (GIFs git-ignored)
```

## License

The project code is available under the [MIT License](LICENSE).
