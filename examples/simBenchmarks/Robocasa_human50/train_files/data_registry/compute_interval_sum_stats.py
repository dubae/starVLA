"""Per-slot statistics for the interval-sum action target (exp/interval-sum).

For every complete 50-step chunk of the Human-50 training set, S_i = sum_{k<=i} a[t+k] for the arm
command (eef position 3 + eef rotation 3). The target fed to the model is

    y_i = (S_i - mean_i) / std_i * scale_d

where mean_i / std_i are per slot i and per dimension d, and scale_d is the std of the min-max
normalized raw action a_d (the normalization A uses), so each slot of y has the same spread as one
slot of A's target.

Run from the repo root:
    python examples/simBenchmarks/Robocasa_human50/train_files/data_registry/compute_interval_sum_stats.py \
        --data-root playground/Datasets/robocasa_human50
"""

import argparse
import glob
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("_t", HERE.parents[1] / "human50_tasks.py")
_tasks = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_tasks)

HORIZON = 50
ARM = slice(0, 6)  # eef position (0:3) + eef rotation (3:6) in the 12-D action


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", default="playground/Datasets/robocasa_human50")
    p.add_argument("--out", default=str(HERE / "human50_interval_sum_stats.json"))
    args = p.parse_args()

    s1 = np.zeros((HORIZON, 6))
    s2 = np.zeros((HORIZON, 6))
    n = 0
    frames = []
    for task in _tasks.HUMAN50_TASKS:
        root = Path(args.data_root) / _tasks.lerobot_relpath(task)
        for f in sorted(glob.glob(str(root / "data/chunk-*/episode_*.parquet"))):
            a = np.stack(pd.read_parquet(f, columns=["action"])["action"])[:, ARM].astype(np.float64)
            frames.append(a)
            if len(a) < HORIZON:
                continue
            c = np.lib.stride_tricks.sliding_window_view(a, HORIZON, axis=0)  # (N, 6, H)
            S = np.cumsum(c.transpose(0, 2, 1), axis=1)                        # (N, H, 6)
            s1 += S.sum(0)
            s2 += (S ** 2).sum(0)
            n += len(S)
    mean = s1 / n
    std = np.sqrt(np.maximum(s2 / n - mean ** 2, 0))
    A = np.concatenate(frames)
    lo, hi = A.min(0), A.max(0)
    scale = (2 * (A - lo) / (hi - lo) - 1).std(0)
    out = {
        "description": "exp/interval-sum: y_i = (S_i - mean[i]) / std[i] * scale, S_i = cumsum of the arm "
                       "command over the chunk; dims = eef_position(3) + eef_rotation(3)",
        "horizon": HORIZON,
        "n_chunks": int(n),
        "keys": {"action.end_effector_position": [0, 3], "action.end_effector_rotation": [3, 6]},
        "mean": mean.tolist(),
        "std": std.tolist(),
        "scale": scale.tolist(),
    }
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"chunks {n}; std slot0 {np.round(std[0], 3)}; std slot49 {np.round(std[-1], 3)}; scale {np.round(scale, 3)}")


if __name__ == "__main__":
    main()
