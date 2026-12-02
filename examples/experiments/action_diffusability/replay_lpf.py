"""Open-loop replay of the recorded Human-50 demos with low-passed arm commands (robocasa env, no rendering).

Each demo's scene is restored exactly (scene.restore: MJCF + first sim state), then its recorded 12-D env
actions are replayed; arm dims 0:6 are low-passed first (gripper / base untouched). After the recorded actions
run out the arm holds still (zero arm command, last gripper command) for TAIL steps. Success = env._check_success()
at any step. Variants:
  raw        recorded commands
  ep<f>      DCT-II (ortho) over the whole episode, coefficients >= f Hz zeroed (k -> k * 20 / (2 n) Hz)
  ch<f>      the same per non-overlapping 50-step chunk (as the policy's chunks are executed, N_ACT=50)

    python -m examples.experiments.action_diffusability.replay_lpf --demos-per-task 20 --workers 6
"""
from __future__ import annotations

import argparse
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

import h5py
import numpy as np
from scipy.fft import dct, idct

from examples.experiments.action_diffusability.timing import mean_speed, retime
from examples.simBenchmarks.Robocasa_human50.agent_teleop import scene as S
from examples.simBenchmarks.Robocasa_human50.human50_tasks import AGENT_POC_TASKS, HUMAN50_TASKS

HZ, TAIL = 20.0, 30
OUT = Path("/mnt/nvme/duhoekim/logs/action_diff/replay")


def lp(x: np.ndarray, f: float) -> np.ndarray:
    n = len(x)
    C = dct(x, axis=0, norm="ortho")
    C[np.arange(n) * HZ / (2 * n) >= f] = 0.0
    return idct(C, axis=0, norm="ortho")


def variant(acts: np.ndarray, v: str, task_speed: float | None = None) -> np.ndarray:
    a = acts.astype(np.float64).copy()
    if v == "raw":
        return a
    if v in ("A1", "A2", "A3"):  # idea A: timing removed (timing.py)
        return retime(a, v, task_speed)
    f = float(v[2:])
    if v.startswith("ep"):
        a[:, :6] = lp(a[:, :6], f)
    elif v.startswith("ch"):
        for s in range(0, len(a), 50):
            a[s:s + 50, :6] = lp(a[s:s + 50, :6], f)
    a[:, :6] = np.clip(a[:, :6], -1, 1)
    return a


def worker(args):
    task, demos, variants = args
    env = S.make_env(task, render=False)
    horizon = HUMAN50_TASKS[task][1]
    out = []
    with h5py.File(S.human_hdf5(task), "r") as f:
        rec = {d: f["data"][d]["actions"][:] for d in demos}
        task_speed = float(np.mean([mean_speed(f["data"][d]["actions"][:]) for d in S.human_demos(task)]))
    for demo in demos:
        d = S.Demo(task, demo)
        ref = None
        for v in variants:
            t0 = time.time()
            a = variant(rec[demo], v, task_speed)
            S.restore(env, d, None)
            hold = a[-1].copy(); hold[:6] = 0.0
            seq = np.concatenate([a, np.repeat(hold[None], TAIL, 0)])[:horizon]
            succ_t, eef = None, []
            for t, act in enumerate(seq):
                obs, _, _, _ = env.step(act)
                eef.append(np.asarray(obs["robot0_eef_pos"], np.float64))
                if env._check_success():
                    succ_t = t + 1
                    break
            eef = np.stack(eef)
            if v == "raw":
                ref = eef
            m = min(len(eef), len(ref))
            dev = float(np.linalg.norm(eef[:m] - ref[:m], axis=1).max() * 1000) if ref is not None else None
            removed = float(((rec[demo][:, :6] - a[:, :6]) ** 2).sum() / max((rec[demo][:, :6] ** 2).sum(), 1e-12)) if len(a) == len(rec[demo]) else None
            r = dict(task=task, demo=demo, variant=v, success=succ_t is not None, success_t=succ_t, n_rec=len(a),
                     max_eef_dev_mm=dev, removed_energy=removed, sec=round(time.time() - t0, 1))
            out.append(r)
            print(json.dumps(r), flush=True)
    env.close()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demos-per-task", type=int, default=20)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--demo-offset", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--variants", default="raw,ep6,ep3,ep2,ep1,ch6,ch3")
    a = ap.parse_args()
    variants = a.variants.split(",")
    assert variants[0] == "raw"
    jobs = []
    for t in AGENT_POC_TASKS:
        ds = S.human_demos(t)[a.demo_offset: a.demo_offset + a.demos_per_task]
        for i in range(0, len(ds), 2):  # small jobs keep the pool balanced
            jobs.append((t, ds[i:i + 2], variants))
    OUT.mkdir(parents=True, exist_ok=True)
    res = []
    with Pool(a.workers, maxtasksperchild=1) as p:
        for r in p.imap_unordered(worker, jobs):
            res += r
    (OUT / f"replay_lpf{a.tag}.json").write_text(json.dumps(res))
    for v in variants:
        rr = [r for r in res if r["variant"] == v]
        print(f"{v:5s} success {100 * np.mean([r['success'] for r in rr]):5.1f}%  n={len(rr)}  "
              f"removed energy {100 * np.mean([r['removed_energy'] or 0 for r in rr]):.2f}%  "
              f"median max eef dev {np.median([r['max_eef_dev_mm'] for r in rr]):.1f} mm")


if __name__ == "__main__":
    main()
