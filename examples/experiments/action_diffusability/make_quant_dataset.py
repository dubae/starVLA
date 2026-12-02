"""E1 (controlled corruption): put the human SpaceMouse lattice on the agent demos.

Every arm command of the agent data (continuous) is snapped to the Human-50 lattice (position 1/140,
rotation 1/350) with per-axis error feedback (sigma-delta), so the commanded displacement summed over
any window stays within one lattice step of the original: the information is kept, only the value
distribution changes (atoms at 0 and on the lattice, like the human data). --deadzone additionally holds
small outputs at 0 (carrying their displacement) with a per-axis width fitted to the human zero fraction. Gripper, base, mode, state,
videos and lengths are unchanged. Videos are symlinked, meta is copied without the stats cache.

    python -m examples.experiments.action_diffusability.make_quant_dataset \
        --src playground/Datasets/robocasa_agent50 --dst playground/Datasets/robocasa_agent50_hq
"""
from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

Q = np.array([1 / 140] * 3 + [1 / 350] * 3)


# per-axis fraction of exact zeros in robocasa_human50_matched (the SpaceMouse deadzone), --deadzone target
HUMAN_ZERO = np.array([0.203, 0.340, 0.311, 0.426, 0.421, 0.482])


def sigma_delta(a: np.ndarray, dz: np.ndarray | None = None) -> np.ndarray:
    """Snap a[:, :6] to the lattice with error feedback; with dz, outputs below dz (per axis) are held at 0
    and their displacement is carried until it reaches dz (deadzone with error feedback)."""
    out = a.copy()
    err = np.zeros(6)
    for t in range(len(a)):
        v = a[t, :6] + err
        y = np.clip(np.round(v / Q) * Q, -1.0, 1.0)
        if dz is not None:
            y = np.where(np.abs(y) < dz, 0.0, y)
        err = v - y
        out[t, :6] = y
    return out


def fit_deadzone(acts: list[np.ndarray]) -> np.ndarray:
    """Per-axis deadzone width (in lattice steps) whose zero fraction matches HUMAN_ZERO (bisection)."""
    lo, hi = np.zeros(6), np.full(6, 200.0)
    for _ in range(14):
        mid = (lo + hi) / 2
        z = np.mean(np.concatenate([sigma_delta(x, mid * Q)[:, :6] == 0 for x in acts]), 0)
        lo, hi = np.where(z < HUMAN_ZERO, mid, lo), np.where(z < HUMAN_ZERO, hi, mid)
    return (lo + hi) / 2 * Q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--dst", type=Path, required=True)
    ap.add_argument("--deadzone", action="store_true", help="also match the human per-axis zero fraction")
    a = ap.parse_args()
    dz = None
    if a.deadzone:
        acts = [np.stack(pq.read_table(p, columns=["action"]).column("action").to_pylist()).astype(np.float64)
                for p in sorted(a.src.rglob("data/chunk-*/episode_*.parquet"))[::5]]
        dz = fit_deadzone(acts)
        print("deadzone per axis (raw units):", np.round(dz, 4).tolist(), "= lattice steps", np.round(dz / Q, 1).tolist())
    n, zeros, tot, maxdrift = 0, 0, 0, 0.0
    for meta in sorted(a.src.rglob("meta")):
        le = meta.parent
        out = a.dst / le.relative_to(a.src)
        (out / "meta").mkdir(parents=True, exist_ok=True)
        for f in meta.iterdir():
            if f.name != "stats_gr00t.json" and f.is_file():
                shutil.copy2(f, out / "meta" / f.name)
        if not (out / "videos").exists():
            os.symlink((le / "videos").resolve(), out / "videos")
        for p in sorted((le / "data").glob("chunk-*/episode_*.parquet")):
            t = pq.read_table(p)
            act = np.stack(t.column("action").to_pylist()).astype(np.float64)
            new = sigma_delta(act, dz)
            zeros += (new[:, :6] == 0).sum(0); tot += len(new)
            maxdrift = max(maxdrift, float(np.abs(np.cumsum(new[:, :6] - act[:, :6], 0)).max()))
            col = pa.array(list(new), type=t.schema.field("action").type)
            t = t.set_column(t.schema.get_field_index("action"), "action", col)
            q = out / "data" / p.parent.name / p.name
            q.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(t, q)
            n += 1
    print(f"{n} episodes -> {a.dst}; arm zero fraction per axis {np.round(zeros / tot, 3).tolist()}; max cumulative drift {maxdrift:.4f}")


if __name__ == "__main__":
    main()
