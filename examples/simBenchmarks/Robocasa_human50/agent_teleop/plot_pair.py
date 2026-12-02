"""Paper figures: human vs. agent raw action trajectories on the same Human-50 scene.

    python -m examples.simBenchmarks.Robocasa_human50.agent_teleop.plot_pair --pairs-dir <dir with Task.npz> --out-dir <dir>

fig_action_pair_<Task>_<demo>.{pdf,png}: rows = Human / Agent, cols = translation, rotation, gripper.
fig_action_pair_grid.{pdf,png}: rows = tasks, cols = Human / Agent translation commands.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

FPS = 20
# validated categorical slots 1-3 (blue, orange, aqua) + line style as a secondary encoding
XYZ = [("#257de0", "-", "x"), ("#f47230", "--", "y"), ("#00b894", ":", "z")]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 15, "axes.titlesize": 16, "axes.labelsize": 15, "xtick.labelsize": 13, "ytick.labelsize": 13,
    "legend.fontsize": 13, "font.family": "DejaVu Sans", "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 1.0,
})


def _style(ax):
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def _lines(ax, t, a, lw=2.0):
    for k, (c, ls, _) in enumerate(XYZ):
        ax.plot(t, a[:, k], color=c, ls=ls, lw=lw)


def plot_single(d, task, demo, out: Path):
    rows = [("Human", d[f"{demo}/human_actions"]), ("Agent", d[f"{demo}/agent_actions"])]
    tmax = max(len(a) for _, a in rows) / FPS
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.2), sharex=True, gridspec_kw=dict(width_ratios=[1, 1, 0.62]))
    for r, (name, a) in enumerate(rows):
        t = np.arange(len(a)) / FPS
        ax = axes[r, 0]; _lines(ax, t, a[:, 0:3]); ax.set_ylim(-1.1, 1.1)
        ax.set_ylabel(f"{name}\n\nnormalized cmd")
        ax = axes[r, 1]; _lines(ax, t, a[:, 3:6]); ax.set_ylim(-1.1, 1.1)
        ax = axes[r, 2]; ax.step(t, (a[:, 6] > 0).astype(float), where="post", color=INK, lw=2.0)
        ax.set_ylim(-0.15, 1.15); ax.set_yticks([0, 1]); ax.set_yticklabels(["open", "close"])
        ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(5))
        for ax in axes[r]:
            _style(ax); ax.set_xlim(0, tmax)
            ax.axvline(len(a) / FPS, color=INK2, lw=1.0, ls=(0, (1, 2)))
    axes[0, 0].set_title("Translation  $\\Delta p$")
    axes[0, 1].set_title("Rotation  $\\Delta \\theta$")
    axes[0, 2].set_title("Gripper")
    for ax in axes[1]:
        ax.set_xlabel("time [s]")
    h = [plt.Line2D([], [], color=c, ls=ls, lw=2.5, label=n) for c, ls, n in XYZ]
    h.append(plt.Line2D([], [], color=INK2, ls=(0, (1, 2)), lw=1.5, label="episode end"))
    fig.legend(handles=h, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    for ext in ("pdf", "png"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_grid(items, out: Path):
    """items: list of (task_label, npz, demo)."""
    n = len(items)
    fig, axes = plt.subplots(n, 2, figsize=(12, 2.9 * n + 0.6), sharey=True)
    axes = np.atleast_2d(axes)
    for r, (label, d, demo) in enumerate(items):
        ha, aa = d[f"{demo}/human_actions"], d[f"{demo}/agent_actions"]
        tmax = max(len(ha), len(aa)) / FPS
        for c, a in enumerate((ha, aa)):
            ax = axes[r, c]
            _lines(ax, np.arange(len(a)) / FPS, a[:, 0:3])
            ax.set_xlim(0, tmax); ax.set_ylim(-1.1, 1.1); _style(ax)
            ax.axvline(len(a) / FPS, color=INK2, lw=1.0, ls=(0, (1, 2)))
        axes[r, 0].set_ylabel(f"{label}\n\n$\\Delta p$ cmd")
    axes[0, 0].set_title("Human teleoperation")
    axes[0, 1].set_title("Agent teleoperation")
    for ax in axes[-1]:
        ax.set_xlabel("time [s]")
    h = [plt.Line2D([], [], color=c, ls=ls, lw=2.5, label=nm) for c, ls, nm in XYZ]
    h.append(plt.Line2D([], [], color=INK2, ls=(0, (1, 2)), lw=1.5, label="episode end"))
    fig.legend(handles=h, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.5 / (2.9 * n + 0.6)))
    for ext in ("pdf", "png"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--main", default="OpenDrawer:demo_1")
    ap.add_argument("--grid", nargs="+", default=["OpenDrawer:demo_1", "TurnOnStove:demo_4", "CoffeePressButton:demo_1"])
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    task, demo = a.main.split(":")
    plot_single(np.load(a.pairs_dir / f"{task}.npz"), task, demo, a.out_dir / f"fig_action_pair_{task}_{demo}")
    items = []
    for s in a.grid:
        t, dm = s.split(":")
        items.append((t, np.load(a.pairs_dir / f"{t}.npz"), dm))
    plot_grid(items, a.out_dir / "fig_action_pair_grid")
    print("wrote", sorted(p.name for p in a.out_dir.glob("fig_action_pair*")))


if __name__ == "__main__":
    main()
