#!/usr/bin/env bash
# Sequential, budget-matched training: 3 seeds x {CNN, CNN+GRU}. Never runs two jobs at once.
set -euo pipefail
PY=${PY:-python}
for seed in 0 1 2; do
  for model in cnn gru; do
    echo "=== $model seed $seed ==="
    $PY -u -m labyrinth.cli train --config configs/training_${model}.yaml --seed $seed
  done
done
