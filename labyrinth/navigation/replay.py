"""Replay of a navigation episode (matplotlib; headless GIF/PNG export).

Panels
  A  true maze (PRIVILEGED, for debugging): agent, exit, path walked so far
  B  what the agent sees now: the egocentric 7x7 view (unknown cells dark)
  C  the agent's belief map in its own frame: free / wall / unknown, frontier candidates
     (coloured by the policy's score when it has one), the chosen frontier and the planned route
  D  decision state: step, exit discovered or not, coverage, localization error, candidate scores

Two agents can be rendered on the same maze with ``compare`` to see where their choices differ.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

VIEW_COLORS = np.array([[0.08, 0.08, 0.10], [0.92, 0.92, 0.88], [0.25, 0.27, 0.32],
                        [0.85, 0.2, 0.2], [0.2, 0.55, 0.85], [0.95, 0.8, 0.15]])
BELIEF_COLORS = np.array([[0.12, 0.12, 0.14], [0.92, 0.92, 0.88], [0.25, 0.27, 0.32]])


def _draw(axes, maze, trace: list[dict], i: int, label: str) -> None:
    s = trace[i]
    axA, axB, axC, axD = axes
    for ax in axes:
        ax.clear()
        ax.set_xticks([])
        ax.set_yticks([])
    img = np.where(maze.grid[..., None] == 1, [0.25, 0.27, 0.32], [0.92, 0.92, 0.88])
    axA.imshow(img, interpolation="nearest")
    pts = np.array([t["pos"] for t in trace[: i + 1]])
    axA.plot(pts[:, 1], pts[:, 0], "-", color="#d0308f", lw=1, alpha=0.7)
    axA.scatter([maze.goal[1]], [maze.goal[0]], marker="*", s=140, c="#f4a261", zorder=3)
    axA.scatter([s["pos"][1]], [s["pos"][0]], s=40, c="#d0308f", zorder=4)
    axA.set_title(f"A  true maze (privileged) - {label}", fontsize=9)
    axB.imshow(VIEW_COLORS[np.clip(s["view"], 0, 5)], interpolation="nearest")
    axB.set_title("B  agent observation", fontsize=9)
    b = s["belief"]
    r0, c0 = s["origin"]
    axC.imshow(BELIEF_COLORS[b], interpolation="nearest")
    d = s["decision"]
    if d is not None:
        cells = np.array(d["cells"])
        sc = d["scores"]
        col = "#2a9d8f" if sc is None else np.array(sc)
        axC.scatter(cells[:, 1] - c0, cells[:, 0] - r0, c=col, cmap="viridis", s=36, edgecolors="k", linewidths=0.4, zorder=3)
    if s["path"]:
        p = np.array(s["path"])
        axC.plot(p[:, 1] - c0, p[:, 0] - r0, "-", color="#e76f51", lw=1.2, zorder=2)
    if s["target"] is not None:
        axC.scatter([s["target"][1] - c0], [s["target"][0] - r0], marker="x", s=70, c="#e63946", zorder=5)
    if s["exit_known"] is not None:
        axC.scatter([s["exit_known"][1] - c0], [s["exit_known"][0] - r0], marker="*", s=140, c="#f4a261", zorder=4)
    axC.scatter([s["pose"][1] - c0], [s["pose"][0] - r0], s=40, c="#d0308f", zorder=6)
    axC.set_title("C  belief map (agent frame): frontiers, target x, route", fontsize=9)
    lines = [f"step {s['t']}", f"exit discovered: {s['exit_known'] is not None}", f"coverage: {s['coverage']:.2f}",
             f"localization error: {s['pos_err']} cells", f"believed pose: {s['pose']}"]
    if d is not None:
        lines += ["", f"last decision at step {d['t']}: {len(d['cells'])} candidates"]
        order = range(len(d["cells"])) if d["scores"] is None else np.argsort(d["scores"])[::-1]
        for k in list(order)[:6]:
            mark = "<- chosen" if k == d["choice"] else ""
            val = "" if d["scores"] is None else f"score {d['scores'][k]:+.2f}"
            lines.append(f"  frontier {d['cells'][k]} {val} {mark}")
    axD.text(0.02, 0.98, "\n".join(lines), va="top", ha="left", family="monospace", fontsize=7.5, transform=axD.transAxes)
    axD.set_title("D  decision state", fontsize=9)


def export(maze, traces: dict[str, list[dict]], out: Path, every: int = 2, max_frames: int = 160, fps: int = 6) -> Path:
    """One row of panels per agent in ``traces`` (name -> trace); frames are aligned by step index."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    names = list(traces)
    fig, axes = plt.subplots(len(names), 4, figsize=(15, 4.1 * len(names)), squeeze=False)
    n = max(len(t) for t in traces.values())
    frames = list(range(0, n, every))[:max_frames]

    def draw(i: int) -> None:
        for row, name in enumerate(names):
            tr = traces[name]
            _draw(axes[row], maze, tr, min(i, len(tr) - 1), name + (" (finished)" if i >= len(tr) else ""))

    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix == ".gif":
        FuncAnimation(fig, draw, frames=frames, interval=1000 // fps).save(str(out), writer=PillowWriter(fps=fps))
    else:
        draw(frames[-1])
        fig.savefig(out, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return out
