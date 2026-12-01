"""Training-time test of the "fine texture" hypothesis (H2 deadzone zeros / quantization / jitter):
a copy of the matched human dataset whose arm commands (dims 0:6) are low-passed with a centred
W-step moving average per episode. Everything else (gripper, base, mode, state, videos, lengths) is
unchanged; the sum of the commands over a window (i.e. the commanded displacement) is preserved
except at the episode edges. Videos are symlinked, meta is copied (the stats cache is rebuilt).

    python -m examples.simBenchmarks.Robocasa_human50.agent_teleop.analysis.make_lp_dataset --window 5
"""
from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[5]
DS = REPO / "playground/Datasets"


def smooth(a: np.ndarray, w: int) -> np.ndarray:
    k = np.ones(w) / w
    out = a.copy()
    for j in range(6):
        out[:, j] = np.convolve(np.pad(a[:, j], (w // 2, w // 2), mode="edge"), k, "valid")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=int, default=5)
    ap.add_argument("--src", default="robocasa_human50_matched")
    a = ap.parse_args()
    src = DS / a.src
    dst = DS / f"robocasa_human50_lp{a.window}"
    n = 0
    for le in sorted(src.rglob("lerobot")):
        out = dst / le.relative_to(src)
        (out / "meta").mkdir(parents=True, exist_ok=True)
        for f in (le / "meta").iterdir():
            if f.name != "stats_gr00t.json":
                shutil.copy2(f, out / "meta" / f.name)
        if not (out / "videos").exists():
            os.symlink((le / "videos").resolve(), out / "videos")
        for p in sorted((le / "data").glob("chunk-*/episode_*.parquet")):
            t = pq.read_table(p)
            act = np.stack(t.column("action").to_pylist()).astype(np.float32)
            new = smooth(act.astype(np.float64), a.window).astype(np.float32)
            col = pa.array(list(new), type=t.schema.field("action").type)
            t = t.set_column(t.schema.get_field_index("action"), "action", col)
            q = out / "data" / p.parent.name / p.name
            q.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(t, q)
            n += 1
    print(f"{n} episodes -> {dst}")


if __name__ == "__main__":
    main()
