"""Restore the exact scene of a Human-50 demo (robocasa v0.2 env, `robocasa` conda env).

The human HDF5 stores per demo the MJCF (`model_file`), `ep_meta` (layout/style, object and
fixture refs, randomized camera poses in `cam_configs`) and the flattened sim states. The
generative textures that were used when the images were rendered (`--generative_textures`,
one index 0..99 selects cabinet/counter/floor/wall together) were *not* stored
(`ep_meta["gen_textures"] == {}`); `match_textures.py` recovers that index per demo by
rendering the first frame and comparing it with the stored image.
"""
from __future__ import annotations

import ast
import json
import os
from pathlib import Path

import h5py
import numpy as np

from examples.simBenchmarks.Robocasa_human50.human50_tasks import HDF5_FILENAME, FILTER_KEY, HUMAN50_TASKS

CAMS = ["robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand"]
REPO = Path(__file__).resolve().parents[4]
HUMAN_RAW = Path(os.environ.get("HUMAN50_RAW", REPO / "playground/Datasets/robocasa_human50_raw"))
AGENT_RAW = Path(os.environ.get("AGENT50_RAW", REPO / "playground/Datasets/robocasa_agent50_raw"))

# PoC scope: every Human-50 task except the 8 pick-and-place (PnP*) tasks.
POC_TASKS = [t for t in HUMAN50_TASKS if not t.startswith("PnP")]


def human_hdf5(task: str) -> Path:
    return HUMAN_RAW / HUMAN50_TASKS[task][0] / HDF5_FILENAME


def human_demos(task: str) -> list[str]:
    with h5py.File(human_hdf5(task), "r") as f:
        return sorted((d.decode() for d in f["mask"][FILTER_KEY][:]), key=lambda s: int(s.split("_")[1]))


def gen_textures(ind: int) -> dict:
    from robocasa.utils import texture_swap as TS
    return dict(
        cab_tex=os.path.join(TS.TEXTURES_DIR, "cabinet", TS.CABINET_TEX_NAMES[ind]),
        counter_tex=os.path.join(TS.TEXTURES_DIR, "counter", TS.COUNTER_TOP_TEX_NAMES[ind]),
        floor_tex=os.path.join(TS.TEXTURES_DIR, "floor", TS.FLOOR_TEX_NAMES[ind]),
        wall_tex=os.path.join(TS.TEXTURES_DIR, "wall", TS.WALL_TEX_NAMES[ind]),
    )


def env_args(task: str) -> dict:
    with h5py.File(human_hdf5(task), "r") as f:
        return json.loads(f["data"].attrs["env_args"])


def make_env(task: str, render: bool = True):
    """Env with the human dataset's kwargs; camera noise and textures come from the demo instead."""
    import robocasa  # noqa: F401  (registers the kitchen envs)
    import robosuite

    em = env_args(task)
    kw = dict(em["env_kwargs"])
    kw.update(has_renderer=False, has_offscreen_renderer=render, use_camera_obs=render, randomize_cameras=False)
    if not render:
        kw["generative_textures"] = None
    return robosuite.make(env_name=em["env_name"], **kw)


class Demo:
    """Scene record of one human demo (read once, the HDF5 is closed afterwards)."""

    def __init__(self, task: str, demo: str, with_images: bool = False):
        self.task, self.demo = task, demo
        with h5py.File(human_hdf5(task), "r") as f:
            g = f["data"][demo]
            self.model_file = g.attrs["model_file"]
            self.ep_meta = json.loads(g.attrs["ep_meta"])
            self.state0 = g["states"][0]
            self.human_len = len(g["actions"])
            self.first_images = {c: g["obs"][f"{c}_image"][0] for c in CAMS} if with_images else None
        cc = self.ep_meta["cam_configs"]
        self.cam_configs = ast.literal_eval(cc) if isinstance(cc, str) else cc
        self.lang = self.ep_meta["lang"]


def restore(env, d: Demo, tex_ind: int | None):
    """Reset `env` to the first state of demo `d` with the demo's cameras and texture index."""
    ep = dict(d.ep_meta)
    tex = gen_textures(tex_ind) if tex_ind is not None else None
    ep["gen_textures"] = tex or {}
    env.set_ep_meta(ep)
    env.reset()  # rebuilds the kitchen from ep_meta (layout/style, objects, fixture refs)
    env._cam_configs = d.cam_configs
    env._curr_gen_fixtures = tex
    env.reset_from_xml_string(env.edit_model_xml(d.model_file))
    env.sim.reset()
    env.sim.set_state_from_flattened(d.state0)
    env.sim.forward()
    # keep ep_meta consistent for anything that reads it later (e.g. the recorder)
    env.set_ep_meta(ep)
    return env._get_observations(force_update=True)


def dataset_image(obs_img: np.ndarray) -> np.ndarray:
    """robosuite renders OpenGL-style (bottom-up); the HDF5 images are top-down."""
    return np.ascontiguousarray(obs_img[::-1])


def texture_index_dir(task: str) -> Path:
    return AGENT_RAW / "scene_index" / task


def save_texture_result(task: str, demo: str, r: dict) -> None:
    d = texture_index_dir(task)
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / f".{demo}.json.tmp"
    tmp.write_text(json.dumps(r))
    tmp.replace(d / f"{demo}.json")


def load_texture_index(task: str) -> dict:
    """{demo: {"tex": ind, "err": .., "err2": .., "verify": ..}} from scene_index/<task>/<demo>.json."""
    d = texture_index_dir(task)
    return {p.stem: json.loads(p.read_text()) for p in sorted(d.glob("demo_*.json"))} if d.is_dir() else {}
