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
import json
from pathlib import Path

from starVLA.dataloader.gr00t_lerobot.datasets import ModalityConfig
from starVLA.dataloader.gr00t_lerobot.embodiment_tags import EmbodimentTag
from starVLA.dataloader.gr00t_lerobot.transform.base import ComposedModalityTransform
from starVLA.dataloader.gr00t_lerobot.transform.interval_sum import ActionIntervalSumTransform
from starVLA.dataloader.gr00t_lerobot.transform.rel_pose import ActionRelPoseTransform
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
            StateActionTransform(
                apply_to=self.action_keys,
                normalization_modes={key: "min_max" for key in self.action_keys},
            ),
        ])


class PandaOmronRoboCasaHuman50Chunk50DataConfig(PandaOmronRoboCasaHuman50DataConfig):
    """Same data with 50-step action chunks (SmolVLA / LeRobot default ``chunk_size``)."""

    action_indices = list(range(50))


_INTERVAL_SUM_STATS = Path(__file__).resolve().parent / "human50_interval_sum_stats.json"


class PandaOmronRoboCasaHuman50Chunk50IntervalSumDataConfig(PandaOmronRoboCasaHuman50Chunk50DataConfig):
    """exp/interval-sum: the arm command (eef position + rotation) is predicted as per-slot normalized
    interval sums S_i = sum(a[t..t+i]) (see ``ActionIntervalSumTransform`` and
    ``compute_interval_sum_stats.py``); gripper / base / control mode stay min-max normalized raw actions.
    Train with ``drop_incomplete_action_chunks: true`` (the stats come from complete chunks)."""

    def transform(self):
        stats = json.loads(_INTERVAL_SUM_STATS.read_text())
        assert stats["horizon"] == len(self.action_indices), "stats horizon != action chunk"
        arm_keys = list(stats["keys"])
        return ComposedModalityTransform(transforms=[
            StateActionToTensor(apply_to=self.state_keys),
            StateActionSinCosTransform(apply_to=self.state_keys),
            StateActionToTensor(apply_to=self.action_keys),
            ActionIntervalSumTransform(
                apply_to=arm_keys, key_slices=stats["keys"],
                mean=stats["mean"], std=stats["std"], scale=stats["scale"],
            ),
            StateActionTransform(
                apply_to=[k for k in self.action_keys if k not in arm_keys],
                normalization_modes={k: "min_max" for k in self.action_keys if k not in arm_keys},
            ),
        ])


_RELPOSE_STATS = Path(__file__).resolve().parent / "human50_relpose_stats.json"
_TRACK_KEYS = ["action.eef_track_position", "action.eef_track_rotation"]


class PandaOmronRoboCasaHuman50Chunk50RelPoseDataConfig(PandaOmronRoboCasaHuman50Chunk50DataConfig):
    """exp/interval-sum variant 3 (relpose): A-pad's 12-D command target plus the recorded eef pose
    trajectory relative to the chunk start (D_i = p_{t+i} - p_t, Q_i = q_{t+i} q_t^-1, base frame;
    per-slot standardized, see ``ActionRelPoseTransform``), i.e. a 19-D action. The eval client sends
    the first 12 dims to the env and can use D / Q as the reference of a tracking controller.
    Needs the dataset view from ``make_relpose_dataset.py`` (adds the two track keys)."""

    action_keys = PandaOmronRoboCasaHuman50Chunk50DataConfig.action_keys + _TRACK_KEYS
    action_key_dims = {**PandaOmronRoboCasaHuman50Chunk50DataConfig.action_key_dims,
                       "action.eef_track_position": 3, "action.eef_track_rotation": 4}

    def transform(self):
        stats = json.loads(_RELPOSE_STATS.read_text())
        assert stats["horizon"] == len(self.action_indices), "stats horizon != action chunk"
        cmd_keys = [k for k in self.action_keys if k not in _TRACK_KEYS]
        return ComposedModalityTransform(transforms=[
            StateActionToTensor(apply_to=self.state_keys),
            StateActionSinCosTransform(apply_to=self.state_keys),
            StateActionToTensor(apply_to=self.action_keys),
            ActionRelPoseTransform(apply_to=_TRACK_KEYS, mean=stats["mean"], std=stats["std"], scale=stats["scale"]),
            StateActionTransform(apply_to=cmd_keys, normalization_modes={k: "min_max" for k in cmd_keys}),
        ])


_ROBOT_TAG = "panda_omron_robocasa_human50"
_ROBOT_TAG_CHUNK50 = "panda_omron_robocasa_human50_chunk50"
_ROBOT_TAG_CHUNK50_ISUM = "panda_omron_robocasa_human50_chunk50_isum"
_ROBOT_TAG_CHUNK50_RELPOSE = "panda_omron_robocasa_human50_chunk50_relpose"

ROBOT_TYPE_CONFIG_MAP = {
    _ROBOT_TAG: PandaOmronRoboCasaHuman50DataConfig(),
    _ROBOT_TAG_CHUNK50: PandaOmronRoboCasaHuman50Chunk50DataConfig(),
    _ROBOT_TAG_CHUNK50_ISUM: PandaOmronRoboCasaHuman50Chunk50IntervalSumDataConfig(),
    _ROBOT_TAG_CHUNK50_RELPOSE: PandaOmronRoboCasaHuman50Chunk50RelPoseDataConfig(),
}


def _entries(tasks, robot_tag=_ROBOT_TAG):
    return [(_tasks.lerobot_relpath(t), 1.0, robot_tag) for t in tasks]


_PNP = [t for t in _tasks.HUMAN50_TASKS if t.startswith("PnP")]

DATASET_NAMED_MIXTURES = {
    # Standard Human-50 multi-task setting: all 24 atomic tasks, equal per-task sampling.
    "robocasa_human50_all": _entries(_tasks.HUMAN50_TASKS),
    # 50-step action chunks (framework.action_model.action_horizon: 50)
    "robocasa_human50_all_chunk50": _entries(_tasks.HUMAN50_TASKS, _ROBOT_TAG_CHUNK50),
    # exp/interval-sum: arm command as per-slot normalized interval sums (decoded back in the server)
    "robocasa_human50_all_chunk50_isum": _entries(_tasks.HUMAN50_TASKS, _ROBOT_TAG_CHUNK50_ISUM),
    # exp/interval-sum variant 3: + recorded relative eef pose trajectory (data root robocasa_human50_relpose)
    "robocasa_human50_all_chunk50_relpose": _entries(_tasks.HUMAN50_TASKS, _ROBOT_TAG_CHUNK50_RELPOSE),
    "robocasa_human50_pnp": _entries(_PNP),
    "robocasa_human50_non_pnp": _entries(t for t in _tasks.HUMAN50_TASKS if t not in _PNP),
    # Single-task mixtures, e.g. ``robocasa_human50_OpenDrawer`` (smoke tests / per-task baselines).
    **{f"robocasa_human50_{t}": _entries([t]) for t in _tasks.HUMAN50_TASKS},
}
