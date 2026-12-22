"""Neural Belief Navigator, localization form (Phase V). The name is a project identifier, not a novelty claim.

Task: at every step, classify what the last command actually did (a turn of 0, 1 or 2 quarter
turns; a forward move of 0, 1 or 2 cells) from the observation history.

Inputs, per step (nothing else): the 7x7 view codes, the commanded action, the reported movement flag.
Targets (training only): the executed motion from the simulator.

    mode "gru"        encoder -> GRU over the episode -> 3 logits            (whole history)
    mode "two_frame"  encoder(t-1), encoder(t) -> MLP -> 3 logits            (two frames, no memory)
    forward_window    the GRU restarted on the last k frames for every step  (bounded history)
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

N_CODES = 6      # view codes 0..5
N_OUTCOMES = 3


class NBN(nn.Module):
    def __init__(self, channels: int = 32, embed: int = 64, hidden: int = 128, mode: str = "gru", n_codes: int = N_CODES):
        super().__init__()
        if mode not in ("gru", "two_frame"):
            raise ValueError(mode)
        self.cfg = {"channels": channels, "embed": embed, "hidden": hidden, "mode": mode, "n_codes": n_codes}
        self.mode, self.n_codes = mode, n_codes
        self.conv = nn.Sequential(nn.Conv2d(n_codes, channels, 3, padding=1), nn.ReLU(),
                                  nn.Conv2d(channels, channels, 3, padding=1), nn.ReLU())
        self.proj = nn.Sequential(nn.Linear(channels * 49, embed), nn.ReLU())
        self.act = nn.Embedding(4, 8)
        self.rep = nn.Embedding(2, 4)
        self.feat = embed + 12
        if mode == "gru":
            self.gru = nn.GRU(self.feat, hidden, batch_first=True)
            self.head = nn.Linear(hidden, N_OUTCOMES)
        else:
            self.head = nn.Sequential(nn.Linear(2 * self.feat, hidden), nn.ReLU(), nn.Linear(hidden, N_OUTCOMES))

    def encode(self, view: torch.Tensor, prev_action: torch.Tensor, moved: torch.Tensor) -> torch.Tensor:
        """(B, T, 7, 7) codes, (B, T) actions, (B, T) reports -> (B, T, feat)."""
        B, T = view.shape[:2]
        x = nn.functional.one_hot(view.reshape(B * T, 7, 7).long(), self.n_codes).permute(0, 3, 1, 2).float()
        x = self.proj(self.conv(x).flatten(1)).reshape(B, T, -1)
        return torch.cat([x, self.act(prev_action.long()), self.rep(moved.long())], dim=-1)

    def forward(self, view, prev_action, moved, h=None):
        """Logits (B, T, 3) for the command that produced each frame, and the recurrent state."""
        x = self.encode(view, prev_action, moved)
        if self.mode == "gru":
            y, h = self.gru(x, h)
            return self.head(y), h
        prev = torch.cat([torch.zeros_like(x[:, :1]), x[:, :-1]], dim=1)
        return self.head(torch.cat([prev, x], dim=-1)), None

    def forward_window(self, view, prev_action, moved, k: int, chunk: int = 4096) -> torch.Tensor:
        """Logits when only the last ``k`` frames (including the current one) are available at every step."""
        if self.mode != "gru":
            raise ValueError("bounded history is defined for the recurrent model")
        x = self.encode(view, prev_action, moved)
        B, T, F = x.shape
        t = torch.arange(T, device=x.device)
        start = (t - k + 1).clamp(min=0)
        lens = (t - start + 1).repeat(B).cpu()             # early steps simply have fewer frames
        idx = (start[:, None] + torch.arange(k, device=x.device)[None, :]).clamp(max=T - 1)
        win = x[:, idx].reshape(B * T, k, F)
        out = []
        for i in range(0, B * T, chunk):
            packed = nn.utils.rnn.pack_padded_sequence(win[i:i + chunk], lens[i:i + chunk], batch_first=True,
                                                       enforce_sorted=False)
            out.append(self.head(self.gru(packed)[1][0]))  # state after the last real frame of every window
        return torch.cat(out).reshape(B, T, N_OUTCOMES)

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


def outcome_loss(logits: torch.Tensor, outcome: torch.Tensor) -> torch.Tensor:
    """Cross-entropy over steps that follow a command (the reset frame has outcome -1 and is ignored)."""
    return nn.functional.cross_entropy(logits.reshape(-1, N_OUTCOMES), outcome.reshape(-1).long(), ignore_index=-1)


def save_model(model: NBN, path: Path, meta: dict | None = None, optimizer=None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": model.state_dict(), "cfg": model.cfg, "meta": meta or {},
                "optimizer": optimizer.state_dict() if optimizer is not None else None}, path)


def load_model(path: Path | str, device: str = "cpu") -> tuple[NBN, dict]:
    ck = torch.load(path, map_location=device, weights_only=False)
    model = NBN(**ck["cfg"]).to(device)
    model.load_state_dict(ck["state"])
    return model.eval(), ck
