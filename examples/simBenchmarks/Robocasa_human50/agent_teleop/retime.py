"""Post-process the agent teleop demos by re-executing them in the restored scene:

1. stop removal: frames whose arm command is all zero (start idle, gripper open/close waits,
   post-success idle, any other pause) are dropped from the agent's end-effector path;
2. time matching: the stop-free path is resampled to the length of the human demo of the same scene
   (stretched where the agent was faster, compressed where it was slower).

The resampled world-frame eef pose sequence (position lerp, orientation slerp) plus the agent's
gripper command at that point of the path is tracked step by step with the same P-servo as
`RobotAPI.move_to` (one step per target, no tolerance stop), so images, states and actions are
re-rendered and physically consistent. The episode ends at the first success (no post-success idle);
if the path ends before success, the last pose keeps being tracked for up to `--tail` steps.

    python -m examples.simBenchmarks.Robocasa_human50.agent_teleop.retime --task CloseDrawer [--dev] [--demos demo_1 ...]
Output: playground/Datasets/robocasa_agent50_retimed_raw/<task path>/<HDF5_FILENAME> (same layout as the agent HDF5).
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
import traceback
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R, Slerp

from examples.simBenchmarks.Robocasa_human50.agent_teleop import scene as S
from examples.simBenchmarks.Robocasa_human50.agent_teleop.api import POS_SCALE, ROT_SCALE, EpisodeDone, RobotAPI
from examples.simBenchmarks.Robocasa_human50.agent_teleop.collect import Recorder, append_hdf5, write_hdf5
from examples.simBenchmarks.Robocasa_human50.human50_tasks import HDF5_FILENAME, HUMAN50_TASKS

OUT_RAW = S.AGENT_RAW.parent / "robocasa_agent50_retimed_raw"


def make_plan(actions, eef_pos, eef_quat, target_len, grip_lead=10, keep_grip_wait=False):
    """Stop-free eef path of one agent demo resampled to `target_len` steps.

    Returns (pos[L,3], quat[L,4], grip[L], ff[L,6], info): target pose after each new step, gripper
    command, and a feed-forward arm command = the agent's own commands integrated over the path
    interval the step covers (so the commanded displacement is preserved under stretching).
    Gripper switches are issued `grip_lead` new steps before the arm reaches the switch point, so the
    fingers close/open while the arm finishes its approach instead of during a stop."""
    n = len(actions)
    moving = np.abs(actions[:, :6]).max(1) > 0
    if keep_grip_wait:  # last resort: keep the idle frames in which the gripper switches (arm holds its pose)
        last = None
        for i in range(n):
            if moving[i]:
                last = actions[i, 6]
            elif last is not None and actions[i, 6] != last:
                moving[i] = True
    idx = np.flatnonzero(moving)
    if len(idx) == 0:  # the agent succeeded without moving the arm: hold the start pose until success
        z = np.zeros((target_len, 6))
        return (np.repeat(eef_pos[:1], target_len, 0), np.repeat(eef_quat[:1], target_len, 0),
                np.full(target_len, actions[0, 6]), z, dict(n_agent=int(n), n_moving=0, n_stop=int(n)))
    nxt = np.minimum(idx + 1, n - 1)  # pose reached after each moving step
    wp_pos = np.vstack([eef_pos[:1], eef_pos[nxt]])
    wp_quat = np.vstack([eef_quat[:1], eef_quat[nxt]])
    wp_grip = np.concatenate([[actions[idx[0], 6]], actions[idx, 6]])
    m = len(idx)
    s = (np.arange(1, target_len + 1)) * m / target_len  # path coordinate reached at the end of step j
    pos = np.stack([np.interp(s, np.arange(m + 1), wp_pos[:, i]) for i in range(3)], 1)
    quat = Slerp(np.arange(m + 1), R.from_quat(wp_quat))(s).as_quat()
    cum = np.vstack([np.zeros(6), np.cumsum(actions[idx, :6], 0)])
    cs = np.stack([np.interp(np.concatenate([[0.0], s]), np.arange(m + 1), cum[:, i]) for i in range(6)], 1)
    ff = np.diff(cs, axis=0)
    seg = np.ceil(s).astype(int).clip(1, m)  # waypoint segment travelled during step j
    grip = wp_grip[seg].copy()
    for j in np.flatnonzero(np.diff(grip) != 0) + 1:  # lead each switch
        grip[max(0, j - grip_lead):j] = grip[j]
    return pos, quat, grip, ff, dict(n_agent=int(n), n_moving=int(m), n_stop=int(n - m))


class TrackPolicy:
    """Feed-forward (the agent's own retimed command) + P feedback toward the retimed path."""

    def __init__(self, plan, gain=0.5, tail=60):
        self.pos, self.quat, self.grip, self.ff, _ = plan
        self.gain, self.tail = gain, tail

    def _servo(self, api, p, q, g, ff):
        dp = api.world_to_base(p - api.eef_pos()) / POS_SCALE
        rv = api.world_to_base((R.from_quat(q) * R.from_quat(api.eef_quat()).inv()).as_rotvec()) / ROT_SCALE
        api.step(ff[:3] + self.gain * dp, ff[3:6] + self.gain * rv, g)

    def run(self, api):
        for j in range(len(self.pos)):
            if api.done:
                return
            self._servo(api, self.pos[j], self.quat[j], self.grip[j], self.ff[j])
        for _ in range(self.tail):
            if api.done:
                return
            self._servo(api, self.pos[-1], self.quat[-1], self.grip[-1], np.zeros(6))


class ReplayPolicy:
    """Last resort (mode 2): open-loop replay of the agent's own non-idle commands, no retiming."""

    def __init__(self, actions):
        self.actions = actions[np.abs(actions[:, :6]).max(1) > 0]

    def run(self, api):
        for a in self.actions:
            if api.done:
                return
            api.step(a[:3], a[3:6], a[6])
        p, q = api.eef_pos(), api.eef_quat()  # then hold the final pose (P servo) briefly, like TrackPolicy's tail
        for _ in range(20):
            if api.done:
                return
            api.step(0.5 * api.world_to_base(p - api.eef_pos()) / POS_SCALE,
                     0.5 * api.world_to_base((R.from_quat(q) * R.from_quat(api.eef_quat()).inv()).as_rotvec()) / ROT_SCALE,
                     self.actions[-1, 6])


def load_agent(task):
    import h5py

    out = {}
    with h5py.File(S.AGENT_RAW / HUMAN50_TASKS[task][0] / HDF5_FILENAME, "r") as f:
        for d in f["data"]:
            g = f["data"][d]
            out[d] = (g["actions"][:], g["obs/robot0_eef_pos"][:], g["obs/robot0_eef_quat"][:])
    return out


def _worker(args):
    task, demos, gpu, record, variants, tail = args
    os.environ.setdefault("MUJOCO_EGL_DEVICE_ID", str(gpu))
    env = S.make_env(task, render=record)
    tex_index = S.load_texture_index(task)
    agent = load_agent(task)
    horizon = HUMAN50_TASKS[task][1]
    out = []
    for demo in demos:
        d = S.Demo(task, demo)
        tex = tex_index.get(demo, {}).get("tex") if record else None
        t0 = time.time()
        n_mov = int((np.abs(agent[demo][0][:, :6]).max(1) > 0).sum())
        tried = set()
        for att, (g, ld, fl, cl, kg) in enumerate(variants):  # first variant that reaches success
            # fl > 0: fallback for scenes where the agent's stop-free path is longer than the human demo and
            # compressing it to the human length saturates the commands; never compress below fl * n_moving
            tlen = max(d.human_len, int(np.ceil(fl * n_mov)))
            if cl > 0:  # last-resort fallback for scenes that fail when slowed down: stretch at most cl * n_moving
                tlen = min(tlen, max(1, int(np.ceil(cl * n_mov))))
            if (g, ld, tlen, kg) in tried:  # deterministic sim: same plan + gain = same outcome
                continue
            tried.add((g, ld, tlen, kg))
            plan = make_plan(*agent[demo], target_len=tlen, grip_lead=ld, keep_grip_wait=bool(kg))
            S.restore(env, d, tex)
            rec = Recorder(images=record)
            api = RobotAPI(env, horizon=horizon, recorder=rec)
            err = None
            try:
                (ReplayPolicy(agent[demo][0]) if kg == 2 else TrackPolicy(plan, g, tail)).run(api)
            except EpisodeDone:
                err = "horizon"
            except Exception:
                err = traceback.format_exc(limit=3)
            if api.done:
                break
        acts = np.stack(rec.actions) if rec.actions else np.zeros((0, 12))
        zero = int((np.abs(acts[:, :6]).max(1) == 0).sum()) if len(acts) else 0
        r = dict(demo=demo, success=api.done, success_t=api.success_t, steps=api.t, human_steps=d.human_len,
                 zero_frames=zero, err=err, sec=round(time.time() - t0, 1), attempt=att, gain=g, grip_lead=ld, len_floor=fl, len_ceil=cl, keep_grip_wait=int(kg), target_len=tlen,
                 noise=0.0, **plan[4])
        if record and api.done:
            ep = dict(d.ep_meta)
            ep["gen_textures"] = S.gen_textures(tex)
            r["traj"] = dict(actions=acts, states=np.stack(rec.states), obs={k: np.stack(v) for k, v in rec.obs.items()},
                             ep_meta=json.dumps(ep), model_file=d.model_file, tex=tex)
        out.append(r)
        print(json.dumps({k: v for k, v in r.items() if k != "traj"}), flush=True)
    env.close()
    return out


def _variant(v):
    x = v.split(":")
    return float(x[0]), int(x[1]), float(x[2]) if len(x) > 2 else 0.0, float(x[3]) if len(x) > 3 else 0.0, int(x[4]) if len(x) > 4 else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=list(HUMAN50_TASKS))
    ap.add_argument("--demos", nargs="*", default=None)
    ap.add_argument("--dev", action="store_true", help="no rendering, no output file")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--gpus", default="1")
    ap.add_argument("--variants", default="0.5:10,0.5:15,0.5:6,1.0:10,0.3:10,1.0:15,0.5:20,1.0:6",
                    help="(feedback gain:gripper lead[:min length[:max length]], lengths as fractions of the agent's moving steps) tried in order per scene until one succeeds")
    ap.add_argument("--tail", type=int, default=60)
    ap.add_argument("--append", action="store_true", help="merge the new successes into the existing output HDF5")
    a = ap.parse_args()
    demos = a.demos or S.human_demos(a.task)
    n = max(1, min(a.workers, len(demos)))
    gpus = [int(g) for g in a.gpus.split(",")]
    jobs = [(a.task, demos[i::n], gpus[i % len(gpus)], not a.dev, [_variant(v) for v in a.variants.split(',')], a.tail) for i in range(n)]
    t0 = time.time()
    with mp.get_context("spawn").Pool(n) as pool:
        results = [r for rs in pool.map(_worker, jobs) for r in rs]
    ok = [r for r in results if r["success"]]
    dl = [r["steps"] - r["human_steps"] for r in ok]
    print(f"[{a.task}] success {len(ok)}/{len(results)} | len - human: mean {np.mean(dl) if dl else float('nan'):+.1f}, "
          f"max |.| {np.max(np.abs(dl)) if dl else float('nan'):.0f} | stops removed {np.mean([r['n_stop'] for r in results]):.1f}/demo"
          f" | zero frames {sum(r['zero_frames'] for r in ok)} | {time.time() - t0:.0f}s")
    for r in sorted(results, key=lambda r: int(r["demo"].split("_")[1])):
        if not r["success"]:
            print("  FAIL", r["demo"], (r["err"] or "path ended without success").strip().splitlines()[-1][:160])
    if not a.dev:
        out = OUT_RAW / HUMAN50_TASKS[a.task][0] / HDF5_FILENAME
        (append_hdf5 if a.append and out.exists() else write_hdf5)(a.task, results, Path(__file__).resolve(), out)
        print("wrote", out)


if __name__ == "__main__":
    main()
