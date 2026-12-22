"""Debug check (not a generalisation result): can each model overfit 64 fixed pairs?"""
import sys

import numpy as np
import torch

from labyrinth.datasets.place_pairs import PairSampler, SplitData
from labyrinth.training.checkpoints import build_model
from labyrinth.training.trainer import pair_loss
from labyrinth.utils.seeds import set_seed

dev = sys.argv[1] if len(sys.argv) > 1 else "cpu"
set_seed(0)
d = SplitData("data/labyrinth_v1", "train")
batch = PairSampler(d).sample(64, np.random.default_rng(0))
for kind in ("cnn", "gru"):
    m = build_model({"kind": kind, "window": 8, "width": 32, "feat_dim": 128, "emb_dim": 64}).to(dev)
    opt = torch.optim.AdamW(m.parameters(), 1e-3)
    for step in range(301):
        # fixed noise seed -> identical inputs every step (pure memorisation test)
        loss = pair_loss(m, d, batch, np.random.default_rng(1), dev)
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 100 == 0:
            print(f"{kind} step {step} loss {loss.item():.4f}", flush=True)
