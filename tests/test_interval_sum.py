"""exp/interval-sum: interval-sum action target for RoboCasa Human-50.

- ``ActionIntervalSumTransform`` round-trips exactly (apply -> unapply), on single chunks and batches;
- with the shipped stats, the target of every slot has mean ~0 and std ~scale over the training chunks;
- the full training pipeline (``robocasa_human50_all_chunk50_isum`` + ``drop_incomplete_action_chunks``)
  only samples complete chunks, and the server-side inverse (``data_config.transform().unapply``) turns
  a sample's target back into the raw 12-D actions of the parquet file.

The integration test needs the converted dataset under ``playground/Datasets/robocasa_human50``.
"""

import importlib.util
import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from starVLA.dataloader.gr00t_lerobot.transform.interval_sum import ActionIntervalSumTransform

ROOT = Path(__file__).resolve().parents[1]
REG = ROOT / "examples/simBenchmarks/Robocasa_human50/train_files/data_registry"
STATS = json.loads((REG / "human50_interval_sum_stats.json").read_text())
DATA = ROOT / "playground/Datasets/robocasa_human50"
POS, ROT = "action.end_effector_position", "action.end_effector_rotation"


def _transform():
    return ActionIntervalSumTransform(apply_to=[POS, ROT], key_slices=STATS["keys"],
                                      mean=STATS["mean"], std=STATS["std"], scale=STATS["scale"])


def _episodes(n_tasks=3):
    spec = importlib.util.spec_from_file_location("t", ROOT / "examples/simBenchmarks/Robocasa_human50/human50_tasks.py")
    tasks = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tasks)
    for task in list(tasks.HUMAN50_TASKS)[:n_tasks]:
        for f in sorted((DATA / tasks.lerobot_relpath(task) / "data/chunk-000").glob("*.parquet"))[:10]:
            yield np.stack(pd.read_parquet(f, columns=["action"])["action"])


class TestTransform(unittest.TestCase):
    def test_roundtrip_random(self):
        t = _transform()
        x = torch.randn(4, 50, 3, dtype=torch.float64)
        r = torch.randn(4, 50, 3, dtype=torch.float64)
        out = t.unapply(t.apply({POS: x.clone(), ROT: r.clone()}))
        self.assertTrue(torch.allclose(out[POS], x, atol=1e-9))
        self.assertTrue(torch.allclose(out[ROT], r, atol=1e-9))

    def test_unapply_numpy_and_short_chunk(self):
        t = _transform()
        x = torch.randn(20, 3, dtype=torch.float64)
        y = t.apply({POS: x.clone()})[POS].numpy()
        back = t.unapply({POS: y})[POS]
        self.assertIsInstance(back, np.ndarray)
        np.testing.assert_allclose(back, x.numpy(), atol=1e-9)

    def test_matches_definition(self):
        t = _transform()
        a = torch.randn(50, 3, dtype=torch.float64)
        y = t.apply({POS: a.clone()})[POS]
        m, s, k = (np.array(STATS[n]) for n in ("mean", "std", "scale"))
        expect = (np.cumsum(a.numpy(), 0) - m[:, :3]) / s[:, :3] * k[:3]
        np.testing.assert_allclose(y.numpy(), expect, atol=1e-9)

    @unittest.skipUnless(DATA.exists(), "dataset not converted")
    def test_target_scale_on_data(self):
        t = _transform()
        ys = []
        for a in _episodes():
            for s in range(0, len(a) - 50 + 1, 5):
                ys.append(t.apply({POS: torch.from_numpy(a[s:s + 50, 0:3].copy())})[POS].numpy())
        ys = np.array(ys)
        # a subset of tasks: loose bounds, but a wrong axis / slot would be far off
        self.assertLess(np.abs(ys.mean(0)).max(), 1.0)
        ratio = ys.std(0) / np.array(STATS["scale"][:3])
        self.assertTrue(np.all((ratio > 0.3) & (ratio < 3.0)), ratio.min())


@unittest.skipUnless(DATA.exists(), "dataset not converted")
class TestPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import os
        from omegaconf import OmegaConf

        os.chdir(ROOT)
        from starVLA.dataloader.lerobot_datasets import get_vla_dataset

        cfg = OmegaConf.load(ROOT / "examples/simBenchmarks/Robocasa_human50/train_files/starvla_smolvla_isum_robocasa_human50.yaml")
        cls.ds = get_vla_dataset(data_cfg=cfg.datasets.vla_data)
        spec = importlib.util.spec_from_file_location("dc", REG / "data_config.py")
        dc = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(dc)
        cls.server_tf = dc.ROBOT_TYPE_CONFIG_MAP["panda_omron_robocasa_human50_chunk50_isum"].transform()

    def test_samples_decode_to_raw_actions(self):
        ds = self.ds
        d0 = ds.datasets[0]
        self.server_tf.set_metadata(d0.metadata)
        self.server_tf.eval()
        keys = list(d0.modality_keys["action"])
        dims = [d0.metadata.modalities.action[k.split(".", 1)[1]].shape[0] for k in keys]
        for i in range(12):
            dataset, traj, base = ds.sample_step(i)
            L = int(dataset.trajectory_lengths[list(dataset.trajectory_ids).index(traj)])
            self.assertLessEqual(base + 50, L, "incomplete chunk sampled")
            sample = ds[i]
            self.assertEqual(sample["action"].dtype, np.float32)
            parts, c = {}, 0
            for k, d in zip(keys, dims):
                parts[k] = torch.from_numpy(sample["action"][:, c:c + d].astype(np.float64))
                c += d
            out = self.server_tf.unapply(parts)
            decoded = np.concatenate([np.asarray(out[k]) for k in keys], 1)
            dataset.curr_traj_data = dataset.get_trajectory_data(traj)
            raw = np.stack(dataset.curr_traj_data["action"])[base:base + 50]
            np.testing.assert_allclose(decoded, raw, atol=2e-4)


if __name__ == "__main__":
    unittest.main()
