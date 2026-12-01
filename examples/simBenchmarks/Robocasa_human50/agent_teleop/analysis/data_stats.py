"""Data-only analysis of the training action distributions (human vs agent vs retimed), from the
flow-matching point of view. Per task and source:

B  stops / timing   : idle frames, mid-episode idle runs, start delay, chunks that mix idle and motion
C  jitter           : high-frequency power share, roughness (|d2a| / |a|), sign flips
D  marginal shape   : exact zeros, saturation at +-1, kurtosis, gripper switches, base-motion frames
E  chunk geometry   : PCA of 50x7 (arm + gripper) chunks: dims for 90/95/99 % variance, participation ratio

    python -m examples.simBenchmarks.Robocasa_human50.agent_teleop.analysis.data_stats
Output: /mnt/nvme/duhoekim/logs/robocasa_agent/analysis/data_stats.json (+ hist arrays for plots)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kurtosis

from examples.simBenchmarks.Robocasa_human50.human50_tasks import AGENT_POC_TASKS, HUMAN50_TASKS

REPO = Path(__file__).resolve().parents[5]
DS = REPO / "playground/Datasets"
SOURCES = {"human": "robocasa_human50_matched", "agent": "robocasa_agent50", "retimed": "robocasa_agent50_retimed"}
OUT = Path("/mnt/nvme/duhoekim/logs/robocasa_agent/analysis")
IDLE = 0.05  # |arm command|_inf below this = idle (commands are in [-1, 1])
FS = 20.0
H = 50  # action chunk length used in training


def load(src, task):
    root = DS / SOURCES[src] / HUMAN50_TASKS[task][0] / "lerobot/data"
    eps = []
    for p in sorted(root.glob("chunk-*/episode_*.parquet")):
        df = pd.read_parquet(p, columns=["action"])
        eps.append(np.stack(df["action"].to_numpy()).astype(np.float64))
    return eps


def runs(mask):
    """(start, length) of True runs."""
    m = np.concatenate([[0], mask.astype(int), [0]])
    d = np.diff(m)
    s, e = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    return list(zip(s, e - s))


def chunks(a, stride=5):
    """Training-style chunks a[t:t+H] (padded with the last action past the end, as the loader does)."""
    pad = np.concatenate([a, np.repeat(a[-1:], H - 1, 0)])
    return np.stack([pad[t:t + H] for t in range(0, len(a), stride)])


def per_task(eps):
    r = {}
    arm = [e[:, :6] for e in eps]
    mag = [np.abs(x).max(1) for x in arm]
    allarm = np.concatenate(arm)
    # ---- B stops / timing
    r["len_mean"] = float(np.mean([len(e) for e in eps]))
    r["len_cv"] = float(np.std([len(e) for e in eps]) / np.mean([len(e) for e in eps]))
    r["frac_zero_frames"] = float(np.mean(np.concatenate(mag) == 0))
    r["frac_idle_frames"] = float(np.mean(np.concatenate(mag) < IDLE))
    mid_runs, start = [], []
    for m in mag:
        rr = [(s, l) for s, l in runs(m < IDLE) if l >= 3]
        start.append(rr[0][1] if rr and rr[0][0] == 0 else 0)
        mid_runs.append([l for s, l in rr if s > 0 and s + l < len(m)])
    r["mid_idle_runs_per_demo"] = float(np.mean([len(x) for x in mid_runs]))
    allmid = [l for x in mid_runs for l in x]
    r["mid_idle_run_len"] = float(np.mean(allmid)) if allmid else 0.0
    r["start_delay_mean"] = float(np.mean(start))
    r["start_delay_std"] = float(np.std(start))
    mixed = []
    for m in mag:
        idle = m < IDLE
        for t in range(0, len(m), 5):
            w = idle[t:t + H]
            long_idle = any(l >= 5 for _, l in runs(w))
            mixed.append(long_idle and (~w).sum() >= 5)
    r["frac_chunks_idle_and_move"] = float(np.mean(mixed))
    # ---- C jitter
    hf, rough, flips = [], [], []
    for x, m in zip(arm, mag):
        if len(x) < 32:
            continue
        xc = x - x.mean(0)
        p = np.abs(np.fft.rfft(xc, axis=0)) ** 2
        f = np.fft.rfftfreq(len(x), 1 / FS)
        tot = p[1:].sum()
        hf.append(p[f > 2.0].sum() / tot if tot > 0 else np.nan)
        rough.append(np.abs(np.diff(x, 2, axis=0)).mean() / max(np.abs(x).mean(), 1e-9))
        both = (np.abs(x[1:]) > IDLE) & (np.abs(x[:-1]) > IDLE)
        fl = (np.sign(x[1:]) != np.sign(x[:-1])) & both
        flips.append(fl.sum() / max(both.sum(), 1))
    r["hf_power_share_gt2hz"] = float(np.nanmean(hf))
    r["roughness_d2_over_abs"] = float(np.mean(rough))
    r["sign_flip_rate"] = float(np.mean(flips))
    r["mean_abs_cmd_moving"] = float(np.abs(allarm[np.abs(allarm).max(1) >= IDLE]).mean())
    # ---- D marginal shape
    r["frac_entries_exact_zero"] = float(np.mean(allarm == 0))
    r["frac_entries_saturated"] = float(np.mean(np.abs(allarm) >= 0.999))
    mov = allarm[np.abs(allarm).max(1) >= IDLE]
    r["kurtosis_moving"] = float(np.mean(kurtosis(mov, axis=0, fisher=True))) if len(mov) > 10 else float("nan")
    r["frac_entries_small_nonzero"] = float(np.mean((allarm != 0) & (np.abs(allarm) < 0.1)))
    r["gripper_switches_per_demo"] = float(np.mean([(np.diff(np.sign(e[:, 6])) != 0).sum() for e in eps]))
    r["frac_frames_base_motion"] = float(np.mean(np.abs(np.concatenate([e[:, 7:11] for e in eps])).max(1) > 0))
    # ---- E chunk geometry (arm + gripper)
    C = np.concatenate([chunks(e[:, :7]) for e in eps]).reshape(-1, H * 7)
    C = C - C.mean(0)
    ev = np.linalg.svd(C, compute_uv=False) ** 2
    ev = ev / ev.sum()
    cs = np.cumsum(ev)
    for q in (0.9, 0.95, 0.99):
        r[f"pca_dims_{int(q * 100)}"] = int(np.searchsorted(cs, q) + 1)
    r["participation_ratio"] = float(1.0 / (ev ** 2).sum())
    r["chunk_total_var"] = float((C ** 2).sum(1).mean())
    return r, allarm


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    res, hist = {}, {}
    bins = np.linspace(-1.0, 1.0, 81)
    for src in SOURCES:
        res[src], hist[src] = {}, {}
        for t in AGENT_POC_TASKS:
            eps = load(src, t)
            res[src][t], allarm = per_task(eps)
            res[src][t]["n_demos"] = len(eps)
            h, _ = np.histogram(allarm.ravel(), bins=bins)
            hist[src][t] = h.tolist()
            print(src, t, {k: round(v, 3) for k, v in res[src][t].items() if k in
                           ("frac_idle_frames", "hf_power_share_gt2hz", "frac_entries_saturated", "pca_dims_95")}, flush=True)
    (OUT / "data_stats.json").write_text(json.dumps({"metrics": res, "hist": hist, "bins": bins.tolist(),
                                                     "idle_threshold": IDLE}, indent=1))
    keys = list(next(iter(res["human"].values())).keys())
    print(f"\n{'metric':28s}" + "".join(f"{s:>10s}" for s in SOURCES))
    for k in keys:
        print(f"{k:28s}" + "".join(f"{np.mean([res[s][t][k] for t in AGENT_POC_TASKS]):10.3f}" for s in SOURCES))


if __name__ == "__main__":
    main()
