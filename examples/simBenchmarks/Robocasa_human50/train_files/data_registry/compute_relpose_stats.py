"""Per-slot statistics for the relpose target (exp/interval-sum variant 3, see ``rel_pose.py``).

For every complete 50-step chunk of the Human-50 training set: D_i = p_{t+i} - p_t and
Q_i = q_{t+i} q_t^{-1} (recorded eef pose, robot-base frame). The target is
y_i = ([D_i, Q_i] - mean_i) / std_i * scale_d with scale = mean interval-sum scale of the position
(D) / rotation (Q) dims (``human50_interval_sum_stats.json``), i.e. the same spread as A's arm target.

    python examples/simBenchmarks/Robocasa_human50/train_files/data_registry/compute_relpose_stats.py
"""
import argparse
import glob
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
_spec = importlib.util.spec_from_file_location("_t", HERE.parents[1] / "human50_tasks.py")
_tasks = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_tasks)
HORIZON = 50


def relative_pose(p, q):
    # local copy of rel_pose.relative_pose (that module imports torch / pydantic)
    def mul(a, b):
        ax, ay, az, aw = np.moveaxis(a, -1, 0); bx, by, bz, bw = np.moveaxis(b, -1, 0)
        return np.stack([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                         aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz], -1)
    q0 = q[..., :1, :]
    inv = q0 * np.array([-1.0, -1.0, -1.0, 1.0]) / np.sum(q0 * q0, -1, keepdims=True)
    Q = mul(q, inv); Q = Q / np.linalg.norm(Q, axis=-1, keepdims=True)
    return p - p[..., :1, :], np.where(Q[..., 3:4] < 0, -Q, Q)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=str(ROOT / "playground/Datasets/robocasa_human50"))
    ap.add_argument("--out", default=str(HERE / "human50_relpose_stats.json"))
    args = ap.parse_args()
    s1, s2, n = np.zeros((HORIZON, 7)), np.zeros((HORIZON, 7)), 0
    for task in _tasks.HUMAN50_TASKS:
        root = Path(args.data_root) / _tasks.lerobot_relpath(task)
        for f in sorted(glob.glob(str(root / "data/chunk-*/episode_*.parquet"))):
            s = np.stack(pd.read_parquet(f, columns=["observation.state"])["observation.state"]).astype(np.float64)
            if len(s) < HORIZON:
                continue
            w = lambda x: np.lib.stride_tricks.sliding_window_view(x, HORIZON, axis=0).transpose(0, 2, 1)
            D, Q = relative_pose(w(s[:, 7:10]), w(s[:, 10:14]))
            x = np.concatenate([D, Q], -1)
            s1 += x.sum(0); s2 += (x ** 2).sum(0); n += len(x)
    mean = s1 / n
    std = np.sqrt(np.maximum(s2 / n - mean ** 2, 0))
    isum = json.loads((HERE / "human50_interval_sum_stats.json").read_text())["scale"]
    scale = [float(np.mean(isum[0:3]))] * 3 + [float(np.mean(isum[3:6]))] * 4
    out = dict(horizon=HORIZON, n_chunks=n, columns=["dx", "dy", "dz", "qx", "qy", "qz", "qw"],
               mean=mean.tolist(), std=std.tolist(), scale=scale)
    Path(args.out).write_text(json.dumps(out))
    print(f"{n} chunks; std slot1 {std[1].round(4)}; slot49 {std[49].round(4)}; scale {np.round(scale, 3)} -> {args.out}")


if __name__ == "__main__":
    main()
