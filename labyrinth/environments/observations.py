"""Partial, egocentric visual observations.

Pipeline (policy-visible information only):

1. ``local_codes``: a ``view x view`` window centred on the agent, computed in the
   world frame with line-of-sight occlusion, then rotated so the agent always faces
   "up" (egocentric). Codes::

       0 = unknown (occluded / out of sight)
       1 = floor
       2 = plain wall
       2 + k = wall carrying shared landmark type k (k = 1..K)

   The view is omnidirectional (360 deg), so two views taken at the same cell with
   different headings are exact 90-degree rotations of each other.

2. ``render_batch``: codes -> RGB image (``view*tile`` square pixels) using a visual
   *theme* (wall/floor colours and textures), followed by per-frame sensor noise
   (cell dropout = partial occlusion, brightness jitter, pixel noise).

Never exposed: global coordinates, heading in world frame, maze map, goal location,
seeds, distances. The goal is not rendered at all in Phase I.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from labyrinth.environments.maze import FREE, WALL, Maze

UNKNOWN, FLOOR, PLAIN_WALL = 0, 1, 2


@lru_cache(maxsize=8)
def _los_table(radius: int) -> list[list[tuple[int, int]]]:
    """For each offset in the (2r+1)^2 window, the intermediate cells a ray crosses.

    Conservative: when a ray passes exactly through a cell corner, both candidate
    cells count as blockers (prevents peeking diagonally between two walls).
    """
    side = 2 * radius + 1
    table: list[list[tuple[int, int]]] = []
    eps = 1e-6
    for dr in range(-radius, radius + 1):
        for dc in range(-radius, radius + 1):
            cells: set[tuple[int, int]] = set()
            steps = max(abs(dr), abs(dc)) * 8
            for i in range(1, steps):
                t = i / steps
                y, x = dr * t, dc * t
                for ey in (-eps, eps):
                    for ex in (-eps, eps):
                        cells.add((int(np.floor(y + 0.5 + ey)), int(np.floor(x + 0.5 + ex))))
            cells.discard((0, 0))
            cells.discard((dr, dc))
            table.append(sorted(cells))
    assert len(table) == side * side
    return table


def world_view(maze: Maze, r: int, c: int, view: int = 7) -> np.ndarray:
    """World-aligned code window around (r, c) with occlusion (not yet egocentric)."""
    rad = view // 2
    pad = rad + 1
    grid = np.pad(maze.grid, pad, constant_values=WALL)
    decor = np.pad(maze.decor, pad, constant_values=0)
    R, C = r + pad, c + pad
    win = grid[R - rad:R + rad + 1, C - rad:C + rad + 1]
    dwin = decor[R - rad:R + rad + 1, C - rad:C + rad + 1]
    codes = np.where(win == FREE, FLOOR, PLAIN_WALL + dwin.astype(np.int64)).astype(np.uint8)
    table = _los_table(rad)
    visible = np.ones(view * view, dtype=bool)
    for k, inter in enumerate(table):
        for dr, dc in inter:
            if win[dr + rad, dc + rad] == WALL:
                visible[k] = False
                break
    codes = codes.reshape(-1)
    codes[~visible] = UNKNOWN
    return codes.reshape(view, view)


def egocentric(world_codes: np.ndarray, heading: int) -> np.ndarray:
    """Rotate a world-aligned window so that ``heading`` points up (row 0 side)."""
    return np.ascontiguousarray(np.rot90(world_codes, k=int(heading)))


def local_codes(maze: Maze, r: int, c: int, heading: int, view: int = 7) -> np.ndarray:
    return egocentric(world_view(maze, r, c, view), heading)


def canonical_signature(codes: np.ndarray) -> bytes:
    """Rotation-invariant key of a (noise-free) view: min over the 4 rotations.

    Two different places with equal signatures are *indistinguishable from a single
    clean frame*. Used only for analysis / hard-negative mining (privileged), never as
    model input.
    """
    return min(np.rot90(codes, k).tobytes() for k in range(4))


# ----------------------------------------------------------------------------- rendering

@dataclass(frozen=True)
class Theme:
    name: str
    floor: tuple[float, float, float]
    wall: tuple[float, float, float]
    unknown: tuple[float, float, float]
    wall_texture: str  # solid | checker | dots | stripes | frame | noise
    floor_texture: str
    landmarks: tuple[tuple[float, float, float], ...]


# Themes 0-3: training appearance. Themes 4-5: held out (appearance OOD): unseen
# colours *and* unseen textures ("frame", "noise"), so they cannot be matched by
# memorising pixel values.
THEMES: tuple[Theme, ...] = (
    Theme("stone", (0.80, 0.78, 0.72), (0.30, 0.30, 0.34), (0.05, 0.05, 0.05), "solid", "solid",
          ((0.85, 0.20, 0.20), (0.20, 0.55, 0.85), (0.95, 0.80, 0.15))),
    Theme("moss", (0.70, 0.82, 0.62), (0.18, 0.38, 0.20), (0.05, 0.05, 0.05), "checker", "solid",
          ((0.90, 0.35, 0.60), (0.35, 0.35, 0.90), (0.95, 0.65, 0.20))),
    Theme("sand", (0.92, 0.84, 0.62), (0.55, 0.38, 0.20), (0.05, 0.05, 0.05), "dots", "dots",
          ((0.20, 0.70, 0.70), (0.60, 0.20, 0.70), (0.25, 0.65, 0.25))),
    Theme("ice", (0.82, 0.90, 0.96), (0.30, 0.45, 0.65), (0.05, 0.05, 0.05), "stripes", "solid",
          ((0.90, 0.45, 0.10), (0.85, 0.15, 0.45), (0.40, 0.75, 0.25))),
    Theme("ember", (0.35, 0.22, 0.20), (0.85, 0.45, 0.25), (0.02, 0.02, 0.10), "frame", "noise",
          ((0.30, 0.85, 0.95), (0.95, 0.95, 0.40), (0.75, 0.40, 0.95))),
    Theme("violet", (0.55, 0.50, 0.75), (0.15, 0.10, 0.30), (0.20, 0.20, 0.20), "noise", "checker",
          ((0.95, 0.60, 0.20), (0.30, 0.90, 0.50), (0.95, 0.30, 0.30))),
)
# Themes 6-7 (Phase III): PROTECTED appearance shift. New colours and two textures ("diag",
# "cross") that no model or dataset used before Phase III's protected evaluation.
THEMES = THEMES + (
    Theme("rust", (0.25, 0.35, 0.30), (0.70, 0.30, 0.15), (0.10, 0.02, 0.02), "diag", "cross",
          ((0.20, 0.95, 0.85), (0.95, 0.90, 0.75), (0.55, 0.20, 0.90))),
    Theme("night", (0.12, 0.15, 0.30), (0.75, 0.80, 0.85), (0.30, 0.25, 0.10), "cross", "diag",
          ((0.95, 0.20, 0.20), (0.20, 0.85, 0.30), (0.95, 0.75, 0.10))),
)
TRAIN_THEMES = (0, 1, 2, 3)
HELDOUT_THEMES = (4, 5)
PROTECTED_THEMES = (6, 7)


def _texture(kind: str, tile: int, seed: int) -> np.ndarray:
    """Multiplicative texture mask in [0.6, 1.0], shape (tile, tile)."""
    yy, xx = np.mgrid[0:tile, 0:tile]
    if kind == "solid":
        m = np.ones((tile, tile))
    elif kind == "checker":
        m = np.where((yy + xx) % 2 == 0, 1.0, 0.75)
    elif kind == "dots":
        m = np.where((yy % 2 == 1) & (xx % 2 == 1), 0.65, 1.0)
    elif kind == "stripes":
        m = np.where(yy % 2 == 0, 1.0, 0.75)
    elif kind == "frame":
        m = np.where((yy == 0) | (xx == 0) | (yy == tile - 1) | (xx == tile - 1), 0.65, 1.0)
    elif kind == "diag":
        m = np.where((yy + xx) % 3 == 0, 0.65, 1.0)
    elif kind == "cross":
        m = np.where((yy == tile // 2) | (xx == tile // 2), 0.65, 1.0)
    elif kind == "noise":
        m = np.random.default_rng(seed).uniform(0.65, 1.0, size=(tile, tile))
    else:
        raise ValueError(kind)
    return m.astype(np.float32)


@lru_cache(maxsize=32)
def tile_bank(theme_id: int, tile: int = 4, n_landmark_types: int = 3) -> np.ndarray:
    """(n_codes, tile, tile, 3) float32 appearance of each code under a theme."""
    th = THEMES[theme_id]
    n_codes = PLAIN_WALL + 1 + n_landmark_types
    bank = np.zeros((n_codes, tile, tile, 3), dtype=np.float32)
    wall_tex = _texture(th.wall_texture, tile, 100 + theme_id)
    floor_tex = _texture(th.floor_texture, tile, 200 + theme_id)
    bank[UNKNOWN] = np.asarray(th.unknown, dtype=np.float32)
    bank[FLOOR] = floor_tex[..., None] * np.asarray(th.floor, dtype=np.float32)
    bank[PLAIN_WALL] = wall_tex[..., None] * np.asarray(th.wall, dtype=np.float32)
    for k in range(n_landmark_types):
        col = np.asarray(th.landmarks[k % len(th.landmarks)], dtype=np.float32)
        # landmark = wall texture with a coloured centre patch
        t = wall_tex[..., None] * np.asarray(th.wall, dtype=np.float32)
        t = t.copy()
        lo, hi = tile // 4, tile - tile // 4
        t[lo:hi, lo:hi] = col
        bank[PLAIN_WALL + 1 + k] = t
    return bank


@dataclass
class NoiseConfig:
    dropout: float = 0.05      # prob. a visible cell is rendered as unknown (partial occlusion)
    brightness: float = 0.15   # multiplicative brightness jitter U(1-b, 1+b) per frame
    pixel_std: float = 0.03    # additive Gaussian pixel noise

    @classmethod
    def from_dict(cls, d: dict | None) -> "NoiseConfig":
        return cls(**(d or {}))


TRAIN_TEXTURES = ("solid", "checker", "dots", "stripes")  # textures of the training themes only


def random_tile_banks(rng: np.random.Generator, n: int, tile: int = 4, n_landmark_types: int = 3) -> np.ndarray:
    """(n, n_codes, tile, tile, 3) random appearances for augmentation (Phase III, H5).

    Colours are uniform in [0.05, 0.95]^3; textures come ONLY from the training textures, so
    held-out ("frame", "noise") and protected ("diag", "cross") textures stay unseen.
    """
    n_codes = PLAIN_WALL + 1 + n_landmark_types
    out = np.zeros((n, n_codes, tile, tile, 3), dtype=np.float32)
    for k in range(n):
        col = rng.uniform(0.05, 0.95, size=(3 + n_landmark_types, 3)).astype(np.float32)
        wt = _texture(TRAIN_TEXTURES[rng.integers(4)], tile, 0)
        ft = _texture(TRAIN_TEXTURES[rng.integers(4)], tile, 0)
        out[k, UNKNOWN] = col[0] * 0.2
        out[k, FLOOR] = ft[..., None] * col[1]
        out[k, PLAIN_WALL] = wt[..., None] * col[2]
        lo, hi = tile // 4, tile - tile // 4
        for j in range(n_landmark_types):
            t = wt[..., None] * col[2]
            t = t.copy()
            t[lo:hi, lo:hi] = col[3 + j]
            out[k, PLAIN_WALL + 1 + j] = t
    return out


def render_batch(
    codes: np.ndarray,
    theme_ids: np.ndarray,
    noise: NoiseConfig,
    rng: np.random.Generator | None,
    tile: int = 4,
    n_landmark_types: int = 3,
    banks: np.ndarray | None = None,
) -> np.ndarray:
    """Render (B, V, V) codes to (B, 3, V*tile, V*tile) float32 images in [0, 1].

    ``rng=None`` disables noise (clean rendering).
    """
    codes = np.asarray(codes)
    if codes.ndim == 2:
        codes = codes[None]
    B, V, _ = codes.shape
    theme_ids = np.broadcast_to(np.asarray(theme_ids), (B,))
    codes = codes.astype(np.int64)
    if rng is not None and noise.dropout > 0:
        drop = rng.random(codes.shape) < noise.dropout
        drop[:, V // 2, V // 2] = False  # the agent's own cell is always perceived
        codes = np.where(drop, UNKNOWN, codes)
    if banks is None:
        all_banks = np.stack([tile_bank(int(t), tile, n_landmark_types) for t in range(len(THEMES))])
        tiles = all_banks[theme_ids[:, None, None], codes]  # (B, V, V, tile, tile, 3)
    else:  # per-sample appearance (augmentation): banks (B, n_codes, tile, tile, 3)
        tiles = banks[np.arange(B)[:, None, None], codes]
    img = tiles.transpose(0, 5, 1, 3, 2, 4).reshape(B, 3, V * tile, V * tile)
    if rng is not None:
        if noise.brightness > 0:
            img = img * rng.uniform(1 - noise.brightness, 1 + noise.brightness, size=(B, 1, 1, 1)).astype(np.float32)
        if noise.pixel_std > 0:
            img = img + rng.normal(0, noise.pixel_std, size=img.shape).astype(np.float32)
        img = np.clip(img, 0.0, 1.0)
    return img.astype(np.float32, copy=False)
