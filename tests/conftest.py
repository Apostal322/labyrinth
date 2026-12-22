import copy
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def tiny_dataset(tmp_path_factory):
    """A tiny but real dataset built with the production pipeline (all splits)."""
    from labyrinth.datasets.generate import build_dataset

    cfg = yaml.safe_load((ROOT / "configs" / "dataset.yaml").read_text())
    cfg = copy.deepcopy(cfg)
    cfg["name"] = "tiny"
    for name, spec in cfg["splits"].items():
        spec["n_mazes"] = 6
        if name == "test_size":
            spec["sizes"] = [21]
            spec["n_mazes"] = 3
    root = tmp_path_factory.mktemp("data")
    build_dataset(cfg, root)
    return root / "tiny"
