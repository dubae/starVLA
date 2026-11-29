"""exp/interval-sum variant 3 (relpose): a view of the converted Human-50 LeRobot dataset whose
``modality.json`` adds two action keys that read the recorded eef pose (robot-base frame) from
``observation.state``:
    action.eef_track_position  <- observation.state[7:10]   (robot0_base_to_eef_pos)
    action.eef_track_rotation  <- observation.state[10:14]  (robot0_base_to_eef_quat, xyzw)
so a 50-step action chunk also carries the poses p_{t..t+49}. ``data/`` and ``videos/`` are symlinks
to the source dataset (nothing is copied but ``meta/``).

    python examples/simBenchmarks/Robocasa_human50/train_files/make_relpose_dataset.py \
        --src playground/Datasets/robocasa_human50 --dst playground/Datasets/robocasa_human50_relpose
"""
import argparse
import importlib.util
import json
import shutil
from pathlib import Path

_spec = importlib.util.spec_from_file_location("_t", Path(__file__).resolve().parents[1] / "human50_tasks.py")
_tasks = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_tasks)

EXTRA_ACTION_KEYS = {
    "eef_track_position": {"original_key": "observation.state", "start": 7, "end": 10},
    "eef_track_rotation": {"original_key": "observation.state", "start": 10, "end": 14},
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", default="playground/Datasets/robocasa_human50")
    p.add_argument("--dst", default="playground/Datasets/robocasa_human50_relpose")
    args = p.parse_args()
    for task in _tasks.HUMAN50_TASKS:
        src = (Path(args.src) / _tasks.lerobot_relpath(task)).resolve()
        dst = Path(args.dst) / _tasks.lerobot_relpath(task)
        (dst / "meta").mkdir(parents=True, exist_ok=True)
        for sub in ("data", "videos"):
            if not (dst / sub).exists():
                (dst / sub).symlink_to(src / sub)
        for f in (src / "meta").iterdir():
            if f.name != "modality.json":
                shutil.copy2(f, dst / "meta" / f.name)
        modality = json.loads((src / "meta/modality.json").read_text())
        modality["action"].update(EXTRA_ACTION_KEYS)
        (dst / "meta/modality.json").write_text(json.dumps(modality, indent=4))
        print(task, "->", dst)


if __name__ == "__main__":
    main()
