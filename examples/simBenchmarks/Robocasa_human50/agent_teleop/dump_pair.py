"""Dump human vs. agent action trajectories for the same Human-50 scenes (no rendering).

    python -m examples.simBenchmarks.Robocasa_human50.agent_teleop.dump_pair --task OpenDrawer \
        --demos demo_1 demo_10 --out pairs/OpenDrawer.npz [--policy-dir <snapshot dir>]

npz keys per demo: <demo>/human_actions, <demo>/human_eef, <demo>/agent_actions, <demo>/agent_eef,
<demo>/agent_success_t (-1 if failed).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np

from examples.simBenchmarks.Robocasa_human50.agent_teleop import scene as S
from examples.simBenchmarks.Robocasa_human50.agent_teleop.collect import POLICY_DIR, load_policy, run_episode
from examples.simBenchmarks.Robocasa_human50.human50_tasks import HUMAN50_TASKS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--demos", nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--policy-dir", type=Path, default=POLICY_DIR)
    a = ap.parse_args()
    policy = load_policy(a.policy_dir / f"{a.task}.py")
    env = S.make_env(a.task, render=False)
    out = {}
    with h5py.File(S.human_hdf5(a.task), "r") as f:
        for demo in a.demos:
            g = f["data"][demo]
            out[f"{demo}/human_actions"] = g["actions"][:]
            out[f"{demo}/human_eef"] = g["obs"]["robot0_base_to_eef_pos"][:]
            d = S.Demo(a.task, demo)
            api, rec, err = run_episode(env, a.task, d, None, policy, record=False, seed=int(demo.split("_")[1]),
                                        horizon=HUMAN50_TASKS[a.task][1])
            out[f"{demo}/agent_actions"] = np.stack(rec.actions)
            out[f"{demo}/agent_eef"] = np.stack(rec.obs["robot0_base_to_eef_pos"])
            out[f"{demo}/agent_success_t"] = np.array(api.success_t if api.done else -1)
            print(a.task, demo, "agent success", api.done, "steps", api.t, "human steps", len(g["actions"]), "err", (err or "")[-120:])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, **out)


if __name__ == "__main__":
    main()
