"""Recover the generative-texture index (0..99) each Human-50 demo was rendered with.

`ep_meta["gen_textures"]` is empty in the human HDF5s (the textures were sampled at render
time), so for every demo we restore its first frame once and then swap the four generative
textures (cabinet / counter / floor / wall, all 1024x1024) for each of the 100 candidates
directly in the compiled model's texture buffer (no recompilation), render the three
cameras and keep the index with the smallest mean |pixel| error against the stored image.
The winner is then verified with a full restore (recompiled XML).

    MUJOCO_GL=egl python -m examples.simBenchmarks.Robocasa_human50.agent_teleop.match_textures \
        --tasks OpenDrawer --workers 8

Writes `<AGENT50_RAW>/scene_index/<Task>/<demo>.json`: {"tex": ind, "err": e, "err2": second, "verify": e_full}.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
from xml.etree import ElementTree as ET

import numpy as np
from PIL import Image

from examples.simBenchmarks.Robocasa_human50.agent_teleop import scene as S

KEYS = ["cab_tex", "counter_tex", "floor_tex", "wall_tex"]


def _img_err(obs, d) -> float:
    return float(np.mean([np.abs(S.dataset_image(obs[f"{c}_image"]).astype(np.int16) - d.first_images[c]).mean() for c in S.CAMS]))


def _tex_ids_by_file(env) -> dict[str, list[int]]:
    """texture file path -> mujoco texture ids, from the currently loaded XML."""
    import mujoco

    root = ET.fromstring(env.sim.model.get_xml())
    m = env.sim.model._model
    out: dict[str, list[int]] = {}
    for t in root.iter("texture"):
        f, n = t.get("file"), t.get("name")
        if f and n and "generative_textures" in f:
            out.setdefault(os.path.basename(f), []).append(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_TEXTURE, n))
    return out


def _load_rgb(path: str) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)


def match_demo(env, task: str, demo: str) -> dict:
    import mujoco

    d = S.Demo(task, demo, with_images=True)
    S.restore(env, d, 0)
    m = env.sim.model._model
    ids = _tex_ids_by_file(env)
    base = S.gen_textures(0)
    slots = []  # (texid list, key)
    for k in KEYS:
        tids = ids.get(os.path.basename(base[k]), [])
        slots.append((tids, k))
    # orientation of mujoco's buffer vs. the PNG (checked on candidate 0)
    tid0 = next(t for tids, _ in slots for t in tids)
    adr, h, w = m.tex_adr[tid0], m.tex_height[tid0], m.tex_width[tid0]
    buf0 = m.tex_data[adr: adr + h * w * 3].reshape(h, w, 3)
    png0 = _load_rgb(base[[k for tids, k in slots if tid0 in tids][0]])
    flip = not np.array_equal(buf0, png0)
    if flip:
        assert np.array_equal(buf0, png0[::-1]), "unexpected texture layout"

    ctx = env.sim._render_context_offscreen
    errs = []
    for ind in range(100):
        tex = S.gen_textures(ind)
        for tids, k in slots:
            img = _load_rgb(tex[k])
            img = img[::-1] if flip else img
            for t in tids:
                a = m.tex_adr[t]
                m.tex_data[a: a + img.size] = img.reshape(-1)
                mujoco.mjr_uploadTexture(m, ctx.con, t)
        obs = env._get_observations(force_update=True)
        errs.append(_img_err(obs, d))
    order = np.argsort(errs)
    best = int(order[0])
    verify = _img_err(S.restore(env, d, best), d)
    return {"tex": best, "err": round(errs[best], 2), "err2": round(errs[int(order[1])], 2), "verify": round(verify, 2),
            "n_slots": {k: len(t) for t, k in slots}}


def _worker(args):
    """Matches its demos and writes one JSON per demo, so a crashed worker loses only its current demo."""
    task, demos, gpu = args
    os.environ.setdefault("MUJOCO_EGL_DEVICE_ID", str(gpu))
    env = S.make_env(task)
    for demo in demos:
        t0 = time.time()
        try:
            r = match_demo(env, task, demo)
        except Exception as exc:  # noqa: BLE001  (report, keep going)
            print(task, demo, "FAILED", repr(exc)[:200], flush=True)
            continue
        S.save_texture_result(task, demo, r)
        print(task, demo, r, f"{time.time() - t0:.0f}s", flush=True)
    env.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=S.POC_TASKS)
    ap.add_argument("--demos", nargs="*", default=None, help="subset (default: all Human-50 demos)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--demos-per-job", type=int, default=4)
    ap.add_argument("--gpus", default="0,1")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    gpus = [int(g) for g in a.gpus.split(",")]
    jobs = []
    for task in a.tasks:
        done = {} if a.overwrite else S.load_texture_index(task)
        demos = [x for x in (a.demos or S.human_demos(task)) if x not in done]
        for i in range(0, len(demos), a.demos_per_job):
            jobs.append((task, demos[i:i + a.demos_per_job], gpus[len(jobs) % len(gpus)]))
    print(f"{len(jobs)} jobs", flush=True)
    with mp.get_context("spawn").Pool(a.workers, maxtasksperchild=1) as pool:
        for _ in pool.imap_unordered(_worker, jobs):
            pass
    for task in a.tasks:
        v = [r["verify"] for r in S.load_texture_index(task).values()]
        print(f"[{task}] {len(v)} demos, verify err mean {np.mean(v):.2f} max {np.max(v):.2f}" if v else f"[{task}] 0 demos")


if __name__ == "__main__":
    main()
