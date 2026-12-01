"""Run an agent-written task policy on the exact Human-50 scenes and record the demos.

Dev loop (no rendering, fast; prints per-scene success and failure reasons):

    python -m examples.simBenchmarks.Robocasa_human50.agent_teleop.collect --task OpenDrawer --dev \
        [--demos demo_1 demo_10] [--workers 4] [--attempts 1]

Recording (renders the 3 cameras at 128x128 with the demo's textures/cameras, writes an HDF5
in the human `demo_gentex_im128_randcams.hdf5` layout so `convert_human50_to_lerobot.py`
converts it unchanged):

    MUJOCO_GL=egl python -m examples.simBenchmarks.Robocasa_human50.agent_teleop.collect --task OpenDrawer --workers 8

Output: `<AGENT50_RAW>/<human relative path>/demo_gentex_im128_randcams.hdf5`, one group per
human demo with the SAME name (demo_k <-> human demo_k: same scene, new actions); mask
`50_demos` lists the successful ones. A policy is `policies/<Task>.py` with `run(api)`;
it may use `api.rng` (seeded per attempt) to vary its behaviour across retries.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import multiprocessing as mp
import os
import time
import traceback
from pathlib import Path

import numpy as np

from examples.simBenchmarks.Robocasa_human50.agent_teleop import scene as S
from examples.simBenchmarks.Robocasa_human50.agent_teleop.api import EpisodeDone, RobotAPI
from examples.simBenchmarks.Robocasa_human50.human50_tasks import FILTER_KEY, HDF5_FILENAME, HUMAN50_TASKS

POLICY_DIR = Path(__file__).resolve().parent / "policies"
OBS_KEYS = ["robot0_base_pos", "robot0_base_quat", "robot0_base_to_eef_pos", "robot0_base_to_eef_quat",
            "robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos", "robot0_gripper_qvel",
            "robot0_joint_pos", "robot0_joint_pos_cos", "robot0_joint_pos_sin", "robot0_joint_vel", "object"]


class Recorder:
    def __init__(self, images: bool):
        self.images = images
        self.obs: dict[str, list] = {}
        self.actions, self.states = [], []

    def add(self, obs, action, state):
        for k in OBS_KEYS:
            if k in obs:
                self.obs.setdefault(k, []).append(np.array(obs[k]))
        if self.images:
            for c in S.CAMS:
                self.obs.setdefault(f"{c}_image", []).append(S.dataset_image(obs[f"{c}_image"]))
        self.actions.append(np.array(action))
        self.states.append(np.array(state))


def load_policy(path: Path):
    spec = importlib.util.spec_from_file_location(f"policy_{path.stem}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_episode(env, task, d: S.Demo, tex, policy, record: bool, seed: int, horizon: int, noise: float = 0.0):
    S.restore(env, d, tex)
    rec = Recorder(images=record) if record else Recorder(images=False)
    api = RobotAPI(env, horizon=horizon, recorder=rec)
    api.rng = np.random.default_rng(seed)
    api.noise, api.noise_rng = noise, np.random.default_rng(seed + 7)
    api.demo = d
    err = None
    try:
        policy.run(api)
    except EpisodeDone:
        err = "horizon"
    except Exception:  # policy bug: report it, count as failure
        err = traceback.format_exc(limit=3)
    try:
        api.finish()
    except EpisodeDone:
        pass
    return api, rec, err


def _worker(args):
    task, demos, gpu, record, attempts, policy_path, retry_noise = args
    os.environ.setdefault("MUJOCO_EGL_DEVICE_ID", str(gpu))
    policy = load_policy(Path(policy_path))
    env = S.make_env(task, render=record)
    tex_index = S.load_texture_index(task)
    horizon = HUMAN50_TASKS[task][1]
    out = []
    for demo in demos:
        d = S.Demo(task, demo)
        tex = tex_index.get(demo, {}).get("tex") if record else None
        if record and tex is None:
            raise RuntimeError(f"{task} {demo}: no texture index; run match_textures.py first")
        for att in range(attempts):
            t0 = time.time()
            api, rec, err = run_episode(env, task, d, tex, policy, record, seed=1000 * att + int(demo.split("_")[1]), horizon=horizon,
                                        noise=retry_noise if att > 0 else 0.0)
            r = dict(demo=demo, attempt=att, noise=api.noise, success=api.done, success_t=api.success_t, steps=api.t,
                     human_steps=d.human_len, err=err, sec=round(time.time() - t0, 1))
            if record and api.done:
                ep = dict(d.ep_meta)
                ep["gen_textures"] = S.gen_textures(tex)
                r["traj"] = dict(actions=np.stack(rec.actions), states=np.stack(rec.states),
                                 obs={k: np.stack(v) for k, v in rec.obs.items()}, ep_meta=json.dumps(ep),
                                 model_file=d.model_file, tex=tex)
            out.append(r)
            print(json.dumps({k: v for k, v in r.items() if k != "traj"}), flush=True)
            if api.done:
                break
    env.close()
    return out


def append_hdf5(task: str, results: list[dict], policy_path: Path, path: Path):
    """Add newly recorded successful demos to an existing agent HDF5 (other demos untouched)."""
    import h5py

    new = [r for r in results if r.get("traj") is not None]
    if not new:
        return
    sha = hashlib.sha256(policy_path.read_bytes()).hexdigest()[:12]
    with h5py.File(path, "a") as f:
        for r in new:
            t = r["traj"]
            if r["demo"] in f["data"]:
                del f["data"][r["demo"]]
            g = f["data"].create_group(r["demo"])
            g.create_dataset("actions", data=t["actions"])
            g.create_dataset("states", data=t["states"])
            for k, v in t["obs"].items():
                g.create_dataset(f"obs/{k}", data=v, compression="gzip" if k.endswith("_image") else None)
            n = len(t["actions"])
            g.create_dataset("dones", data=np.eye(1, n, n - 1, dtype=np.int64)[0])
            g.create_dataset("rewards", data=np.zeros(n))
            g.attrs.update(ep_meta=t["ep_meta"], model_file=t["model_file"], num_samples=n, source="agent",
                           policy_sha=sha, attempt=r["attempt"], success_t=r["success_t"], tex_ind=t["tex"],
                           retry_noise=r.get("noise", 0.0))
        names = sorted(f["data"].keys(), key=lambda d: int(d.split("_")[1]))
        del f[f"mask/{FILTER_KEY}"]
        f.create_dataset(f"mask/{FILTER_KEY}", data=np.array([d.encode() for d in names]))
        f["data"].attrs["total"] = int(sum(f["data"][d]["actions"].shape[0] for d in names))
        meta = json.loads(f["data"].attrs["agent_meta"])
        meta.update(n_success=len(names), appended=sorted(set(meta.get("appended", [])) | {r["demo"] for r in new}))
        f["data"].attrs["agent_meta"] = json.dumps(meta)


def write_hdf5(task: str, results: list[dict], policy_path: Path, path: Path):
    import h5py

    path.parent.mkdir(parents=True, exist_ok=True)
    em = S.env_args(task)
    ok = sorted((r for r in results if r.get("traj") is not None), key=lambda r: int(r["demo"].split("_")[1]))
    sha = hashlib.sha256(policy_path.read_bytes()).hexdigest()[:12]
    tmp = path.with_suffix(".tmp.hdf5")
    with h5py.File(tmp, "w") as f:
        g0 = f.create_group("data")
        g0.attrs["env_args"] = json.dumps(em)
        total = 0
        for r in ok:
            t = r["traj"]
            g = g0.create_group(r["demo"])
            g.create_dataset("actions", data=t["actions"])
            g.create_dataset("states", data=t["states"])
            for k, v in t["obs"].items():
                g.create_dataset(f"obs/{k}", data=v, compression="gzip" if k.endswith("_image") else None)
            n = len(t["actions"])
            g.create_dataset("dones", data=np.eye(1, n, n - 1, dtype=np.int64)[0])
            g.create_dataset("rewards", data=np.zeros(n))
            g.attrs.update(ep_meta=t["ep_meta"], model_file=t["model_file"], num_samples=n, source="agent",
                           policy_sha=sha, attempt=r["attempt"], success_t=r["success_t"], tex_ind=t["tex"],
                           retry_noise=r.get("noise", 0.0))
            total += n
        g0.attrs["total"] = total
        names = np.array([r["demo"].encode() for r in ok])
        f.create_dataset(f"mask/{FILTER_KEY}", data=names)
        f["data"].attrs["agent_meta"] = json.dumps(dict(policy=policy_path.name, policy_sha=sha, n_success=len(ok)))
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=list(HUMAN50_TASKS))
    ap.add_argument("--policy", type=Path, default=None)
    ap.add_argument("--demos", nargs="*", default=None)
    ap.add_argument("--dev", action="store_true", help="no rendering, no output file")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--attempts", type=int, default=1, help="retries per scene (api.rng reseeded)")
    ap.add_argument("--gpus", default="0,1")
    ap.add_argument("--append", action="store_true", help="merge the recorded demos into the existing HDF5")
    ap.add_argument("--retry-noise", type=float, default=0.0,
                    help="std of Gaussian noise added to the normalized arm command on retries (attempt > 0)")
    a = ap.parse_args()
    policy_path = (a.policy or POLICY_DIR / f"{a.task}.py").resolve()
    demos = a.demos or S.human_demos(a.task)
    n = max(1, min(a.workers, len(demos)))
    gpus = [int(g) for g in a.gpus.split(",")]
    jobs = [(a.task, demos[i::n], gpus[i % len(gpus)], not a.dev, a.attempts, str(policy_path), a.retry_noise) for i in range(n)]
    t0 = time.time()
    with mp.get_context("spawn").Pool(n) as pool:
        results = [r for rs in pool.map(_worker, jobs) for r in rs]
    final = {}
    for r in results:
        if r["demo"] not in final or r["success"]:
            final[r["demo"]] = r
    succ = [r for r in final.values() if r["success"]]
    steps = [r["steps"] for r in succ]
    hs = [r["human_steps"] for r in final.values()]
    print(f"[{a.task}] success {len(succ)}/{len(final)} | agent steps mean {np.mean(steps) if steps else float('nan'):.0f}"
          f" | human steps mean {np.mean(hs):.0f} | {time.time() - t0:.0f}s")
    fails = sorted((r for r in final.values() if not r["success"]), key=lambda r: int(r["demo"].split("_")[1]))
    for r in fails:
        print("  FAIL", r["demo"], (r["err"] or "no success before policy returned").strip().splitlines()[-1][:200])
    if not a.dev:
        out = S.AGENT_RAW / HUMAN50_TASKS[a.task][0] / HDF5_FILENAME
        (append_hdf5 if a.append and out.exists() else write_hdf5)(a.task, results, policy_path, out)
        print("wrote", out)


if __name__ == "__main__":
    main()
