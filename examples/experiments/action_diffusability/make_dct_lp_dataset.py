"""Training-time version of the replay low-pass (replay_lpf.py variant ep<f>): a copy of the matched human dataset whose
arm commands (dims 0:6) are low-passed per episode with an ideal DCT-II (ortho) filter, coefficients >= f Hz zeroed
(k -> k * 20 / (2 n) Hz), then clipped to [-1, 1]. Unlike the 5-step moving average of exp/robocasa_agent (human_lp5,
gain 0.65 at 2 Hz, 0.31 at 3 Hz, 0.25 at 6 Hz) the pass band is untouched. Gripper, base, mode, state, videos and
lengths are unchanged. Videos are symlinked, meta is copied (the stats cache is rebuilt).

    python -m examples.experiments.action_diffusability.make_dct_lp_dataset --hz 3   # -> robocasa_human50_ep3
"""
from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from examples.experiments.action_diffusability.replay_lpf import variant

REPO = Path(__file__).resolve().parents[3]
DS = REPO / "playground/Datasets"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hz", type=float, required=True)
    ap.add_argument("--src", default="robocasa_human50_matched")
    a = ap.parse_args()
    tag = f"{a.hz:g}"
    src, dst = DS / a.src, DS / f"robocasa_human50_ep{tag}"
    n, removed = 0, []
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
            act = np.stack(t.column("action").to_pylist()).astype(np.float64)
            new = variant(act, f"ep{tag}")
            removed.append(((act[:, :6] - new[:, :6]) ** 2).sum() / max((act[:, :6] ** 2).sum(), 1e-12))
            col = pa.array(list(new.astype(np.float32)), type=t.schema.field("action").type)
            t = t.set_column(t.schema.get_field_index("action"), "action", col)
            q = out / "data" / p.parent.name / p.name
            q.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(t, q)
            n += 1
    print(f"{n} episodes -> {dst}; arm energy removed {100 * np.mean(removed):.2f}% (mean over episodes)")


if __name__ == "__main__":
    main()
