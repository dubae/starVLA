"""RoboCasa (v0.x) Human-50 (PandaOmron, 24 atomic tasks) — data config and mixtures.

Loaded automatically by ``starVLA.dataloader.gr00t_lerobot.registry.discover_and_merge``.

Datasets are produced by ``convert_human50_to_lerobot.py`` from the official
``human_im`` HDF5 files (``50_demos`` filter key, 128x128 renders, 20 fps):

* observation.state (16d): base_position(3) + base_rotation(4) + eef_pos_rel(3) + eef_rot_rel(4) + gripper_qpos(2)
* action (12d, native ``env.step()`` order): eef_pos(3) + eef_rot(3) + gripper_close(1) + base_motion(4) + control_mode(1)
* 3 cameras: robot0_agentview_left, robot0_agentview_right, robot0_eye_in_hand

The state/action key names match ``Robocasa_365`` (same PandaOmron convention), but a
separate robot type is used so that normalization statistics are never shared with
RoboCasa365 checkpoints.
"""

import importlib.util
import os
from pathlib import Path

import torch

from starVLA.dataloader.gr00t_lerobot.datasets import ModalityConfig
from starVLA.dataloader.gr00t_lerobot.embodiment_tags import EmbodimentTag
from starVLA.dataloader.gr00t_lerobot.transform.base import ComposedModalityTransform, ModalityTransform
from starVLA.dataloader.gr00t_lerobot.transform.state_action import (
    StateActionSinCosTransform,
    StateActionToTensor,
    StateActionTransform,
)

# Shared task table (pure Python), loaded by path because this file is itself loaded by path.
_TASKS_FILE = Path(__file__).resolve().parents[2] / "human50_tasks.py"
_spec = importlib.util.spec_from_file_location("_robocasa_human50_tasks", _TASKS_FILE)
_tasks = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_tasks)


# exp/action_diffusability: SpaceMouse lattice of the Human-50 arm commands (raw env.step units).
# Position commands are multiples of 1/140, rotation commands multiples of 1/350 (clipped to [-1, 1]).
HUMAN_LATTICE = {"action.end_effector_position": 1.0 / 140, "action.end_effector_rotation": 1.0 / 350}


class ActionDequantize(ModalityTransform):
    """Uniform dequantization of lattice-valued arm commands (training only, fresh noise per sample).

    Adds U(-w*q/2, w*q/2) to every arm command (q = lattice step, w = ``width``), so the exact zeros and
    the lattice become a continuous density with the same cell means. Runs on raw values, before
    min-max normalization. Enabled by STARVLA_DEQUANT=<width> (exp/action_diffusability, E2).
    """

    lattice: dict[str, float]
    width: float = 1.0

    def apply(self, data):
        if not self.training:
            return data
        for key in self.apply_to:
            if key in data:
                x = data[key]
                q = self.lattice[key] * self.width
                data[key] = (x + (torch.rand(x.shape, dtype=x.dtype) - 0.5) * q).clamp(-1.0, 1.0)
        return data


class PandaOmronRoboCasaHuman50DataConfig:
    """Single-arm PandaOmron used by RoboCasa v0.x (recorded as ``PandaMobile``)."""

    embodiment_tag = EmbodimentTag.NEW_EMBODIMENT
    video_keys = [f"video.{cam}" for cam in _tasks.CAMERA_NAMES]
    state_keys = [f"state.{key}" for key, _, _ in _tasks.STATE_LAYOUT]
    action_keys = [f"action.{key}" for key, _, _ in _tasks.ACTION_LAYOUT]
    # Per-key dims for PolicyNormProcessor
    action_key_dims = {f"action.{key}": end - start for key, start, end in _tasks.ACTION_LAYOUT}
    state_key_dims = {f"state.{key}": dim for key, _, dim in _tasks.STATE_LAYOUT}
    language_keys = ["annotation.human.task_description"]

    observation_indices = [0]
    action_indices = list(range(16))

    def modality_config(self):
        return {
            "video": ModalityConfig(delta_indices=self.observation_indices, modality_keys=self.video_keys),
            "state": ModalityConfig(delta_indices=self.observation_indices, modality_keys=self.state_keys),
            "action": ModalityConfig(delta_indices=self.action_indices, modality_keys=self.action_keys),
            "language": ModalityConfig(delta_indices=self.observation_indices, modality_keys=self.language_keys),
        }

    def transform(self):
        return ComposedModalityTransform(transforms=[
            StateActionToTensor(apply_to=self.state_keys),
            StateActionSinCosTransform(apply_to=self.state_keys),
            StateActionToTensor(apply_to=self.action_keys),
            *([ActionDequantize(apply_to=list(HUMAN_LATTICE), lattice=HUMAN_LATTICE,
                                width=float(os.environ["STARVLA_DEQUANT"]))] if os.environ.get("STARVLA_DEQUANT") else []),
            StateActionTransform(
                apply_to=self.action_keys,
                normalization_modes={key: "min_max" for key in self.action_keys},
            ),
        ])


class PandaOmronRoboCasaHuman50Chunk50DataConfig(PandaOmronRoboCasaHuman50DataConfig):
    """Same data with 50-step action chunks (SmolVLA / LeRobot default ``chunk_size``)."""

    action_indices = list(range(50))


_ROBOT_TAG = "panda_omron_robocasa_human50"
_ROBOT_TAG_CHUNK50 = "panda_omron_robocasa_human50_chunk50"

ROBOT_TYPE_CONFIG_MAP = {
    _ROBOT_TAG: PandaOmronRoboCasaHuman50DataConfig(),
    _ROBOT_TAG_CHUNK50: PandaOmronRoboCasaHuman50Chunk50DataConfig(),
}


def _entries(tasks, robot_tag=_ROBOT_TAG):
    return [(_tasks.lerobot_relpath(t), 1.0, robot_tag) for t in tasks]


_PNP = [t for t in _tasks.HUMAN50_TASKS if t.startswith("PnP")]

DATASET_NAMED_MIXTURES = {
    # Standard Human-50 multi-task setting: all 24 atomic tasks, equal per-task sampling.
    "robocasa_human50_all": _entries(_tasks.HUMAN50_TASKS),
    # 50-step action chunks (framework.action_model.action_horizon: 50)
    "robocasa_human50_all_chunk50": _entries(_tasks.HUMAN50_TASKS, _ROBOT_TAG_CHUNK50),
    "robocasa_human50_pnp": _entries(_PNP),
    "robocasa_human50_non_pnp": _entries(t for t in _tasks.HUMAN50_TASKS if t not in _PNP),
    # exp/robocasa_agent: the 16 non-PnP tasks with 50-step chunks. The same mixture serves the
    # human and the agent datasets (same relative paths under different data_root_dir).
    "robocasa_human50_non_pnp_chunk50": _entries((t for t in _tasks.HUMAN50_TASKS if t not in _PNP), _ROBOT_TAG_CHUNK50),
    "robocasa_agent_poc_chunk50": _entries(_tasks.AGENT_POC_TASKS, _ROBOT_TAG_CHUNK50),
    # exp/action_diffusability chunk-16 rerun: same tasks, 16-step chunks (framework.action_model.action_horizon: 16)
    "robocasa_agent_poc_chunk16": _entries(_tasks.AGENT_POC_TASKS),
    # human + agent demos of the same scenes (data_root_dir with human/ and agent/ subtrees), equal weight per dataset
    "robocasa_agent_poc_mix_chunk50": [(f"{src}/{rel}", w, tag) for src in ("human", "agent")
                                       for rel, w, tag in _entries(_tasks.AGENT_POC_TASKS, _ROBOT_TAG_CHUNK50)],
    # Single-task mixtures, e.g. ``robocasa_human50_OpenDrawer`` (smoke tests / per-task baselines).
    **{f"robocasa_human50_{t}": _entries([t]) for t in _tasks.HUMAN50_TASKS},
}
