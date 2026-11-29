"""exp/interval-sum variant 3 (relpose): relative eef pose trajectory target.

- ``ActionRelPoseTransform`` round-trips (apply -> unapply gives D_i = p_i - p_0 and Q_i = q_i q_0^-1);
- the relpose pipeline (dataset view + ``robocasa_human50_all_chunk50_relpose``) yields 19-D float32
  targets of complete chunks, and the server-side inverse returns the raw 12-D commands of the parquet
  file plus the recorded relative pose trajectory.
"""
import importlib.util
import json
import unittest
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation as R

from starVLA.dataloader.gr00t_lerobot.transform.rel_pose import ActionRelPoseTransform, relative_pose

ROOT = Path(__file__).resolve().parents[1]
REG = ROOT / "examples/simBenchmarks/Robocasa_human50/train_files/data_registry"
STATS = json.loads((REG / "human50_relpose_stats.json").read_text())
DATA = ROOT / "playground/Datasets/robocasa_human50_relpose"
KP, KQ = "action.eef_track_position", "action.eef_track_rotation"


def _transform():
    return ActionRelPoseTransform(apply_to=[KP, KQ], mean=STATS["mean"], std=STATS["std"], scale=STATS["scale"])


class TestTransform(unittest.TestCase):
    def test_roundtrip(self):
        rng = np.random.default_rng(0)
        p = np.cumsum(rng.normal(0, 0.01, (2, 50, 3)), 1)
        q = R.from_rotvec(np.cumsum(rng.normal(0, 0.02, (100, 3)), 0)).as_quat().reshape(2, 50, 4)
        t = _transform()
        out = t.unapply(t.apply({KP: torch.tensor(p), KQ: torch.tensor(q)}))
        D, Q = relative_pose(p, q)
        np.testing.assert_allclose(out[KP].numpy(), D, atol=1e-9)
        np.testing.assert_allclose(out[KQ].numpy(), Q, atol=1e-9)
        # Q_i is the base-frame rotation R_i R_0^T
        expect = (R.from_quat(q[0]) * R.from_quat(q[0, 0]).inv()).as_quat()
        expect *= np.sign(expect[:, 3:4])
        np.testing.assert_allclose(Q[0], expect, atol=1e-9)


@unittest.skipUnless(DATA.exists(), "relpose dataset view not created")
class TestPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import os
        from omegaconf import OmegaConf

        os.chdir(ROOT)
        from starVLA.dataloader.lerobot_datasets import get_vla_dataset

        cfg = OmegaConf.load(ROOT / "examples/simBenchmarks/Robocasa_human50/train_files/starvla_smolvla_relpose_robocasa_human50.yaml")
        cls.ds = get_vla_dataset(data_cfg=cfg.datasets.vla_data)
        spec = importlib.util.spec_from_file_location("dc", REG / "data_config.py")
        dc = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(dc)
        cls.cfg = dc.ROBOT_TYPE_CONFIG_MAP["panda_omron_robocasa_human50_chunk50_relpose"]
        cls.server_tf = cls.cfg.transform()

    def test_samples_decode(self):
        ds, d0 = self.ds, self.ds.datasets[0]
        # the server un-normalizes with the per-tag merged statistics (dataset_statistics.json)
        self.server_tf.set_metadata(ds.merged_metadata[d0.tag])
        self.server_tf.eval()
        keys = list(self.cfg.action_keys)
        dims = [self.cfg.action_key_dims[k] for k in keys]
        self.assertEqual(sum(dims), 19)
        for i in range(12):
            dataset, traj, base = ds.sample_step(i)
            L = int(dataset.trajectory_lengths[list(dataset.trajectory_ids).index(traj)])
            self.assertLessEqual(base + 50, L, "incomplete chunk sampled")
            sample = ds[i]
            self.assertEqual(sample["action"].shape, (50, 19))
            self.assertEqual(sample["action"].dtype, np.float32)
            parts, c = {}, 0
            for k, d in zip(keys, dims):
                parts[k] = torch.from_numpy(sample["action"][:, c:c + d].astype(np.float64)); c += d
            out = self.server_tf.unapply(parts)
            dec = np.concatenate([np.asarray(out[k]) for k in keys], 1)
            dataset.curr_traj_data = dataset.get_trajectory_data(traj)
            raw = np.stack(dataset.curr_traj_data["action"])[base:base + 50]
            st = np.stack(dataset.curr_traj_data["observation.state"])[base:base + 50]
            np.testing.assert_allclose(dec[:, :12], raw, atol=2e-4)
            D, Q = relative_pose(st[:, 7:10], st[:, 10:14])
            np.testing.assert_allclose(dec[:, 12:15], D, atol=1e-5)
            np.testing.assert_allclose(dec[:, 15:19], Q, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
