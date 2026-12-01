"""Figures for the human-data report (PNG, light background). Reads human_report.json & friends."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

A = Path("/mnt/nvme/duhoekim/logs/robocasa_agent/analysis")
OUT = A / "figs"
INK, MUTED, GRID = "#1d2433", "#6b7280", "#e5e7eb"
C_H, C_A, C_R, C_M = "#1f5fbf", "#d9822b", "#2a9d8f", "#8e6cc9"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "figure.dpi": 150,
                     "savefig.bbox": "tight", "font.family": "DejaVu Sans"})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name)
    plt.close(fig)


def main():
    rep = json.loads((A / "human_report.json").read_text())
    T = list(rep["success"]["human"])
    sr = rep["success"]
    # 1. per-task success, 4 models
    fig, ax = plt.subplots(figsize=(11, 3.6))
    x = np.arange(len(T))
    for i, (k, c) in enumerate((("human", C_H), ("agent", C_A), ("retimed", C_R), ("mix", C_M))):
        if k in sr:
            ax.bar(x + (i - 1.5) * 0.2, [100 * sr[k][t] for t in T], 0.19, color=c, label=k)
    ax.set_xticks(x, T, rotation=35, ha="right")
    ax.set_ylabel("success %")
    ax.legend(ncol=4, frameon=False, loc="upper left")
    save(fig, "success_tasks.png")

    # 2. per-task: model spread on training frames vs success (human model)
    pr = rep["probes"]["human"]["per_task"]
    fig, ax = plt.subplots(figsize=(5.2, 4))
    xs = [pr[t]["spread_10"] for t in T]
    ys = [100 * sr["human"][t] for t in T]
    ax.scatter(xs, ys, s=40, color=C_H, zorder=3, edgecolor="white", linewidth=1.5)
    for t, a, b in zip(T, xs, ys):
        ax.annotate(t, (a, b), fontsize=7.5, color=MUTED, xytext=(4, 3), textcoords="offset points")
    r = spearmanr(xs, ys)
    ax.set_xlabel("sample spread on own training frames (NFE 10)")
    ax.set_ylabel("human-model success %")
    ax.set_title(f"Spearman rho = {r.correlation:+.2f} (15 tasks)", fontsize=10, color=MUTED, loc="left")
    save(fig, "spread_vs_success.png")

    # 3. NFE sweep (human model)
    o = rep["probes"]["human"]
    n = [1, 2, 5, 10, 50]
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for k, lab, c, ls in (("err_mean", "error of one sample", C_H, "-"), ("err_of_mean", "error of the sample mean", INK, "--"),
                          ("err_best", "best of 16 samples", C_R, "-"), ("spread", "spread between samples", C_A, "-"),
                          ("disc", "difference from NFE 50", MUTED, ":")):
        ax.plot(n, [o[f"{k}_{i}"] for i in n], ls, color=c, marker="o", ms=4, lw=2, label=lab)
    ax.set_xscale("log")
    ax.set_xticks(n, [str(i) for i in n])
    ax.set_xlabel("Euler steps (NFE)")
    ax.set_ylabel("RMS, normalized action units")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", bbox_to_anchor=(1.02, 1))
    save(fig, "nfe_sweep.png")

    # 4. deadzone: |a| histogram data vs samples
    h2 = rep.get("h234", {}).get("h2")
    if h2:
        b = np.array(h2["hist_bins"])
        hd = np.array(h2["hist_data"], float)
        hs = np.array(h2["hist_samples"], float)
        fig, ax = plt.subplots(figsize=(5.6, 3.6))
        w = np.diff(b)
        ax.bar(range(len(hd)), hd / hd.sum(), color=C_H, alpha=0.85, label="recorded human commands")
        ax.bar(range(len(hs)), hs / hs.sum(), color=C_A, alpha=0.55, label="policy samples (NFE 10)")
        dec = [i for i in range(1, len(b) - 1) if abs(np.log10(b[i]) - round(np.log10(b[i]))) < 1e-6 and b[i] >= 1e-3]
        ticks = [0] + dec
        ax.set_xticks(ticks, ["exact 0"] + [f"{b[i]:g}" for i in dec], fontsize=8.5)
        ax.set_xlabel("|arm command| (bin lower edge)")
        ax.set_ylabel("share of entries")
        ax.legend(frameon=False, fontsize=8.5)
        save(fig, "deadzone_hist.png")
    # 5. onset profile
    h3 = rep.get("h234", {}).get("h3")
    if h3 and "onset_profile_gt" in h3:
        fig, ax = plt.subplots(figsize=(5.6, 3.4))
        ax.plot(h3["onset_profile_gt"], color=C_H, lw=2.2, label="recorded")
        ax.plot(h3["onset_profile_samples"], color=C_A, lw=2.2, label="policy samples")
        ax.set_xlabel("step in chunk")
        ax.set_ylabel("mean max |arm command|")
        ax.legend(frameon=False)
        save(fig, "onset_profile.png")
    # 6. rollout: action jump at chunk boundary vs inside
    ro = pd.read_csv(A / "h5_rollouts.csv")
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    for i, (s, lab) in enumerate(((True, "success"), (False, "failure"))):
        g = ro[ro.success == s]
        ax.bar(i * 3, g.inner_jump.mean(), color=MUTED, width=0.9, label="inside a chunk" if i == 0 else None)
        ax.bar(i * 3 + 1, g.boundary_jump.mean(), color=C_H if s else C_A, width=0.9,
               label="at a chunk boundary" if i == 0 else None)
        ax.text(i * 3 + 0.5, -0.03, lab, ha="center", va="top", color=INK, fontsize=10)
    ax.set_xticks([])
    ax.set_ylabel("mean max_i |a_t - a_{t-1}|")
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, fontsize=8.5)
    save(fig, "boundary_jump.png")
    # 7. failure modes per task
    fm = rep["h5"]["failure_modes_by_task"]
    fig, ax = plt.subplots(figsize=(11, 3.2))
    bottom = np.zeros(len(T))
    for k, c in (("wander", C_A), ("dither", C_M), ("stall", INK)):
        v = np.array([fm.get(t, {}).get(k, 0) for t in T], float)
        ax.bar(x, v, bottom=bottom, color=c, label=k, width=0.7)
        bottom += v
    ax.set_xticks(x, T, rotation=35, ha="right")
    ax.set_ylabel("failed episodes (of 50)")
    ax.legend(frameon=False, ncol=3)
    save(fig, "failure_modes.png")
    # 8. ablations
    ab = rep.get("ablations")
    if ab:
        names = list(ab)
        fig, ax = plt.subplots(figsize=(6, 3.2))
        vals = [100 * ab[k]["avg"] for k in names]
        ax.barh(names[::-1], vals[::-1], color=[C_H if k == "baseline" else C_R for k in names[::-1]])
        for i, v in enumerate(vals[::-1]):
            ax.text(v + 0.5, i, f"{v:.1f}", va="center", fontsize=9, color=INK)
        ax.set_xlabel("average success % (15 tasks x 50)")
        save(fig, "ablations.png")
    print("figs ->", OUT)


if __name__ == "__main__":
    main()
