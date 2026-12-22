"""Replay a saved trajectory with the learned topological map (matplotlib).

Panels
  A  ground-truth maze + trajectory (PRIVILEGED, debugging only)
  B  the agent's current observation exactly as the model sees it (noisy egocentric frame)
  C  predicted topological map. Nodes are *drawn* at the GT cell of their members purely for
     display; the mapper never sees coordinates. Green = pure node, red = wrong merge
     (contains several GT cells), orange ring = node with a deferred loop-closure hypothesis.
  D  model information: decision, match confidence, revisit truth, node/edge/closure counts.

Headless export (GIF/PNG) by default; ``interactive=True`` opens a window with controls:
space = pause/resume, right/left = step, +/- = speed, m = toggle panel A full-map/observed-only,
r = restart.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from labyrinth.datasets.place_pairs import SplitData
from labyrinth.environments.maze import Maze
from labyrinth.models.mapping import MapResult
from labyrinth.visualization.renderer import maze_rgb


def load_maze(data_root: Path, split: str, traj: int) -> Maze:
    z = np.load(Path(data_root) / split / "mazes.npz")
    s = int(z["sizes"][traj])
    return Maze(grid=z["grids"][traj, :s, :s].copy(), start=tuple(int(v) for v in z["start"][traj]),
                goal=tuple(int(v) for v in z["goal"][traj]), decor=z["decor"][traj, :s, :s].copy(),
                generator="?", seed=-1)


class ReplayFigure:
    def __init__(self, data: SplitData, traj: int, maze: Maze, res: MapResult, conf_threshold: float,
                 title: str = "", render_seed: int = 77, dr_track: np.ndarray | None = None,
                 method: str = "learned"):
        """``dr_track``: optional (T, 2) dead-reckoned cells already mapped into the world frame
        (display only), drawn over the true path so accumulated drift is visible."""
        import matplotlib.pyplot as plt

        self.d, self.traj, self.maze, self.res, self.thr = data, traj, maze, res, conf_threshold
        self.dr_track, self.method = dr_track, method
        self.s, self.e = int(data.traj_start[traj]), int(data.traj_end[traj])
        self.cells = data.positions()[self.s:self.e]
        self.heads = data.headings()[self.s:self.e]
        self.frames = data.render_eval(np.arange(self.s, self.e), seed=render_seed)
        self.ev_at = {int(f): k for k, f in enumerate(res.event_frames)}
        self.hyp_nodes = {n for _, n, _ in res.hypotheses}
        self.full_map = True
        self.fig, axes = plt.subplots(1, 4, figsize=(16, 4.4))
        self.axA, self.axB, self.axC, self.axD = axes
        self.fig.suptitle(title, fontsize=10)

    def draw(self, t: int) -> None:
        d, res = self.d, self.res
        cells = self.cells[: t + 1]
        visited = np.zeros_like(self.maze.grid, dtype=bool)
        visited[cells[:, 0], cells[:, 1]] = True
        for ax in (self.axA, self.axB, self.axC, self.axD):
            ax.clear()
            ax.set_xticks([])
            ax.set_yticks([])
        img = maze_rgb(self.maze, agent=tuple(cells[-1]), heading=int(self.heads[t]), visited=visited)
        if not self.full_map:  # observed-only view: hide cells never inside a visible window
            sc = img.shape[0] // self.maze.size
            mask = np.kron(visited, np.ones((sc, sc))).astype(bool)
            img = np.where(mask[..., None], img, 40).astype(np.uint8)
        self.axA.imshow(img)
        sc = img.shape[0] / self.maze.size
        self.axA.plot((cells[:, 1] + 0.5) * sc, (cells[:, 0] + 0.5) * sc, "-", color="#d0308f", lw=1, alpha=0.6)
        title_a = "A  ground truth (privileged)"
        if self.dr_track is not None:
            drt = self.dr_track[: t + 1]
            self.axA.plot((drt[:, 1] + 0.5) * sc, (drt[:, 0] + 0.5) * sc, "--", color="#ff8c00", lw=1.2, alpha=0.9)
            self.axA.set_xlim(-0.5 * sc, (self.maze.size + 0.5) * sc)
            self.axA.set_ylim((self.maze.size + 0.5) * sc, -0.5 * sc)
            drift = int(np.abs(drt[-1] - cells[-1]).sum())
            title_a = f"A  truth (pink) vs dead reckoning (orange), drift {drift}"
        self.axA.set_title(title_a, fontsize=9)
        self.axB.imshow(self.frames[t].transpose(1, 2, 0))
        self.axB.set_title("B  agent observation (egocentric, noisy)", fontsize=9)
        # C: predicted graph up to t
        fn = res.frame_node[: t + 1]  # MapResult indices are trajectory-local
        nodes = np.unique(fn)
        pos = {}
        pure = {}
        for n in nodes:
            members = cells[fn == n]
            keys, cnt = np.unique(members[:, 0] * 1000 + members[:, 1], return_counts=True)
            k = keys[np.argmax(cnt)]
            pos[int(n)] = (k % 1000, k // 1000)
            pure[int(n)] = len(keys) == 1
        for a, b in res.edges:
            if a in pos and b in pos and a <= fn.max() and b <= fn.max():
                xa, ya = pos[a]
                xb, yb = pos[b]
                self.axC.plot([xa, xb], [ya, yb], "-", color="#888", lw=0.8)
        for n, (x, y) in pos.items():
            self.axC.scatter([x], [y], s=28, c="#2a9d4a" if pure[n] else "#d62828", zorder=3,
                             edgecolors="#f4a261" if n in self.hyp_nodes else "none", linewidths=1.5)
        cur = int(fn[-1])
        self.axC.scatter([pos[cur][0]], [pos[cur][1]], s=90, facecolors="none", edgecolors="#d0308f", lw=2, zorder=4)
        self.axC.set_xlim(-0.5, self.maze.size - 0.5)
        self.axC.set_ylim(self.maze.size - 0.5, -0.5)
        self.axC.set_aspect("equal")
        self.axC.set_title("C  learned topological map", fontsize=9)
        # D: info
        evs = [k for k, f in enumerate(res.event_frames) if f <= t]
        dec = res.event_decision[evs]
        g = cells[res.event_frames[evs]]
        gkeys = g[:, 0] * 1000 + g[:, 1]
        gt_rev = sum(gkeys[k] in set(gkeys[:k]) for k in range(len(gkeys)))
        k_now = self.ev_at.get(t)
        if k_now is None:
            decision, conf = "same place (no translation)", float("nan")
        else:
            decision = {0: "NEW node", 1: "MERGE (loop closure)", 2: "initial node"}[int(res.event_decision[k_now])]
            conf = float(res.event_conf[k_now])
        truth_rev = bool((cells[:-1, 0] * 1000 + cells[:-1, 1] == cells[-1, 0] * 1000 + cells[-1, 1]).any())
        action = ["forward", "turn left", "turn right", "-"][int(d.prev_action[self.s + t])]
        lines = [
            f"t = {t} / {self.e - self.s - 1}",
            f"prev action: {action}   moved: {bool(d.moved[self.s + t])}",
            f"decision: {decision}",
            f"best match similarity: {conf:.3f}  (merge thr {self.thr:.3f})",
            f"truth: cell visited before? {truth_rev}",
            "",
            f"map nodes: {len(nodes)}   edges: {sum(1 for a, b in res.edges if a <= fn.max() and b <= fn.max())}",
            f"GT places visited: {len(np.unique(cells[:, 0] * 1000 + cells[:, 1]))}",
            f"closures so far: {int((dec == 1).sum())}   GT revisits: {gt_rev}",
            f"wrong-merge nodes (red): {sum(not v for v in pure.values())}",
            f"deferred hypotheses: {sum(1 for f, _, _ in res.hypotheses if f <= t)}",
            f"rejected by degree check: {getattr(res, 'n_conflicts', 0)} (whole run)",
            f"method: {self.method}",
        ]
        self.axD.text(0.02, 0.98, "\n".join(lines), va="top", ha="left", family="monospace", fontsize=7.5,
                      transform=self.axD.transAxes)
        self.axD.set_title("D  model information", fontsize=9)


def export_replay(fig: ReplayFigure, out: Path, every: int = 2, max_frames: int = 150, fps: int = 6) -> Path:
    from matplotlib.animation import FuncAnimation, PillowWriter

    T = fig.e - fig.s
    ts = list(range(0, T, every))[:max_frames]
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix == ".gif":
        anim = FuncAnimation(fig.fig, lambda t: fig.draw(t), frames=ts, interval=1000 // fps)
        anim.save(str(out), writer=PillowWriter(fps=fps))
    else:
        fig.draw(ts[-1])
        fig.fig.savefig(out, dpi=110, bbox_inches="tight")
    return out


def interactive_replay(fig: ReplayFigure) -> None:
    import matplotlib.pyplot as plt

    state = {"t": 0, "paused": False, "interval": 0.15}
    T = fig.e - fig.s

    def on_key(ev):
        if ev.key == " ":
            state["paused"] = not state["paused"]
        elif ev.key == "right":
            state["t"] = min(T - 1, state["t"] + 1)
        elif ev.key == "left":
            state["t"] = max(0, state["t"] - 1)
        elif ev.key in ("+", "="):
            state["interval"] = max(0.02, state["interval"] / 1.5)
        elif ev.key == "-":
            state["interval"] = min(2.0, state["interval"] * 1.5)
        elif ev.key == "m":
            fig.full_map = not fig.full_map
        elif ev.key == "r":
            state["t"] = 0
        fig.draw(state["t"])
        fig.fig.canvas.draw_idle()

    fig.fig.canvas.mpl_connect("key_press_event", on_key)
    fig.draw(0)
    plt.show(block=False)
    while plt.fignum_exists(fig.fig.number):
        if not state["paused"] and state["t"] < T - 1:
            state["t"] += 1
            fig.draw(state["t"])
            fig.fig.canvas.draw_idle()
        plt.pause(state["interval"])
