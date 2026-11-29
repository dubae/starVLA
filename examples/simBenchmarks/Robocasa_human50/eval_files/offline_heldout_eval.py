"""Offline action-chunk evaluation on the held-out Human-50 demos (exp/interval-sum).

The Human-50 HDF5 files hold 53-54 demos per task; training uses the 50 in ``50_demos``. The rest
(93 demos) are converted with ``convert_human50_to_lerobot.py --complement`` and used here.

For every held-out episode and every ``--stride``-th base frame with a complete 50-step chunk, the
policy predicts a chunk through the same path as the policy server (``PolicyServerWrapper``: bf16,
training-time un-normalization; ``--fp32`` to serve without the bf16 cast, so interval-sum checkpoints are decoded to per-step commands). The
noise is seeded per batch, so every checkpoint sees the same noise. Per chunk slot i we report
  - mse_arm[i]        : mean squared error of the 6-D arm command (raw units, range [-1, 1])
  - pos_err_mm[i]     : |sum_{k<=i} (pred - gt)_pos| x 12.7 mm (measured command gain)
  - rot_err_deg[i]    : |sum_{k<=i} (pred - gt)_rot| x 0.11 rad, in degrees
  - grip_acc[i]       : sign agreement of the gripper command
Only the first 12 predicted dims (the env command) are scored; ``--save-pred`` also stores the full
predictions, the ground-truth commands and the recorded states (``.npz``) for post-hoc analysis.

Usage (repo root, starVLA env):
    python examples/simBenchmarks/Robocasa_human50/eval_files/offline_heldout_eval.py \
        --ckpt playground/Checkpoints/<run>/final_model/pytorch_model.pt --out <json>
"""

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from deployment.model_server.policy_wrapper import PolicyServerWrapper
from examples.simBenchmarks.Robocasa_human50 import human50_tasks as tasks
from starVLA.dataloader.lerobot_datasets import make_LeRobotSingleDataset

H = 50
POS_GAIN_MM, ROT_GAIN_RAD = 12.7, 0.11
# images / state / language only; ground-truth actions are read raw from the parquet files
OBS_ROBOT_TYPE = "panda_omron_robocasa_human50_chunk50"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--heldout-root", default="/mnt/nvme/duhoekim/starvla_playground/Datasets/robocasa_human50_heldout")
    p.add_argument("--out", required=True)
    p.add_argument("--stride", type=int, default=10)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tasks", nargs="*", default=list(tasks.HUMAN50_TASKS))
    p.add_argument("--fp32", action="store_true", help="serve in fp32 (default bf16, as the sim eval server)")
    p.add_argument("--save-pred", default=None, help="optional .npz with predictions / gt / states per task")
    args = p.parse_args()

    ckpt = Path(args.ckpt)
    cfg = OmegaConf.load(ckpt.parents[1] / "config.yaml")
    data_cfg = copy.deepcopy(cfg.datasets.vla_data)
    data_cfg.data_root_dir = args.heldout_root
    data_cfg.state_action_dtype = "float32"
    wrapper = PolicyServerWrapper(ckpt_path=str(ckpt), device="cuda", use_bf16=not args.fp32)

    acc, saved = {}, {}
    t0 = time.time()
    for task in args.tasks:
        ds = make_LeRobotSingleDataset(Path(args.heldout_root), tasks.lerobot_relpath(task), OBS_ROBOT_TYPE, data_cfg=data_cfg)
        examples, gts, sts = [], [], []
        for traj, L in zip(ds.trajectory_ids, ds.trajectory_lengths):
            for base in range(0, int(L) - H + 1, args.stride):
                raw = ds.get_step_data(traj, base)
                gts.append(np.stack(ds.curr_traj_data["action"])[base:base + H].astype(np.float64))
                sts.append(np.stack(ds.curr_traj_data["observation.state"])[base:base + H].astype(np.float64))
                examples.append(ds._pack_sample(ds.transforms(raw)))
        preds = []
        for b in range(0, len(examples), args.batch):
            torch.manual_seed(args.seed * 100003 + b)
            preds.append(wrapper.predict_action(examples[b:b + args.batch])["actions"])
        full, gt = np.concatenate(preds).astype(np.float64), np.array(gts)
        pred = full[:, :, :12]
        if args.save_pred:
            saved.update({f"{task}/pred": full.astype(np.float32), f"{task}/gt": gt.astype(np.float32),
                          f"{task}/state": np.array(sts).astype(np.float32)})
        err = pred - gt
        cp = np.cumsum(err[:, :, 0:3], 1)
        cr = np.cumsum(err[:, :, 3:6], 1)
        acc[task] = dict(
            n=len(gt),
            mse_arm=(err[:, :, 0:6] ** 2).mean((0, 2)).tolist(),
            mse_pos=(err[:, :, 0:3] ** 2).mean((0, 2)).tolist(),
            mse_rot=(err[:, :, 3:6] ** 2).mean((0, 2)).tolist(),
            pos_err_mm=(np.linalg.norm(cp, axis=2) * POS_GAIN_MM).mean(0).tolist(),
            rot_err_deg=np.rad2deg(np.linalg.norm(cr, axis=2) * ROT_GAIN_RAD).mean(0).tolist(),
            grip_acc=(np.sign(pred[:, :, 6]) == np.sign(gt[:, :, 6])).mean(0).tolist(),
        )
        print(f"[{task}] n={len(gt)} mse_arm={np.mean(acc[task]['mse_arm']):.4f} "
              f"pos_err@49={acc[task]['pos_err_mm'][-1]:.1f}mm ({time.time() - t0:.0f}s)", flush=True)

    keys = ["mse_arm", "mse_pos", "mse_rot", "pos_err_mm", "rot_err_deg", "grip_acc"]
    overall = {k: np.mean([acc[t][k] for t in acc], 0).tolist() for k in keys}  # task-uniform
    out = dict(ckpt=str(ckpt), heldout_root=args.heldout_root, stride=args.stride, seed=args.seed, fp32=args.fp32,
               n=int(sum(a["n"] for a in acc.values())), overall=overall, tasks=acc)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out))
    if args.save_pred:
        np.savez_compressed(args.save_pred, **saved)
    print(f"overall n={out['n']} mse_arm={np.mean(overall['mse_arm']):.4f} pos_err@49={overall['pos_err_mm'][-1]:.1f}mm "
          f"grip_acc={np.mean(overall['grip_acc']):.3f} -> {args.out}")


if __name__ == "__main__":
    main()
