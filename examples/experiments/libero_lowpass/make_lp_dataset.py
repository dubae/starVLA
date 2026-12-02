"""Low-passed copy of a RoboCasa-layout LeRobot dataset root (exp/libero_lowpass).

The arm commands (action dims 0:6, delta eef pos + rot) of every episode are replaced by a centred
W-step moving average (edge-padded); gripper, the constant dims, state, videos and episode lengths
are unchanged, and the sum of the commands over a window (the commanded displacement) is preserved
except at the episode edges. Videos are symlinked, meta is copied without the stats cache (the
loader recomputes it from the new actions).

    python -m examples.experiments.libero_lowpass.make_lp_dataset \
        --src playground/Datasets/libero4_rl --dst playground/Datasets/libero4_rl_lp5 --window 5

Same transform as exp/robocasa_agent's analysis/make_lp_dataset.py (RoboCasa Human-50: 44.4 -> 46.9%).
"""
from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def smooth(a: np.ndarray, w: int) -> np.ndarray:
    k = np.ones(w) / w
    out = a.copy()
    for j in range(6):
        out[:, j] = np.convolve(np.pad(a[:, j], (w // 2, w // 2), mode="edge"), k, "valid")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--dst", type=Path, required=True)
    ap.add_argument("--window", type=int, default=5)
    a = ap.parse_args()
    n = 0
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
            new = smooth(act, a.window)
            col = pa.array(list(new), type=t.schema.field("action").type)
            t = t.set_column(t.schema.get_field_index("action"), "action", col)
            q = out / "data" / p.parent.name / p.name
            q.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(t, q)
            n += 1
    print(f"{n} episodes -> {a.dst}")


if __name__ == "__main__":
    main()
