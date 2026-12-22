"""Checkpoints carry everything needed to rebuild and audit a model."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from labyrinth.models.place_recognition import PlaceModel


def save_checkpoint(path: Path, model: PlaceModel, optimizer: torch.optim.Optimizer | None, *,
                    config: dict[str, Any], epoch: int, step: int, val_metrics: dict[str, Any],
                    dataset_version: str, seed: int, git_sha: str, best_score: float, **extra: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save({
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict() if optimizer is not None else None,
        "model_arch": {"kind": model.kind, "window": model.window, **config["model"].get("encoder", {})},
        "config": config,
        "epoch": epoch,
        "step": step,
        "val_metrics": val_metrics,
        "dataset_version": dataset_version,
        "seed": seed,
        "git_sha": git_sha,
        "best_score": best_score,
        **extra,
    }, tmp)
    tmp.replace(path)  # atomic: an interrupted save never corrupts the previous checkpoint


def build_model(arch: dict[str, Any]) -> PlaceModel:
    arch = dict(arch)
    kind = arch.pop("kind")
    window = arch.pop("window", 1)
    return PlaceModel(kind=kind, window=window, **arch)


def load_checkpoint(path: Path | str, device: str = "cpu") -> tuple[PlaceModel, dict[str, Any]]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ckpt["model_arch"]).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt
