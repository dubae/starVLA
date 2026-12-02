"""Attach the 4-suite LIBERO eval of a run (eval_all.sh) to its training run on the team W&B as eval_egl/...
summary keys (suite = category), a per-task table, the protocol and the raw result JSONs as an artifact.

    python -m examples.experiments.libero_lowpass.eval_to_wandb --run libero4_raw_smolvla_20k [--note "..."]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
BRANCH = "exp/libero_lowpass"
SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
PROTOCOL = ("LIBERO 4 suites (spatial/object/goal/10) x 10 tasks x 50 fixed initial states = 2000 episodes; "
            "N_ACT=10 (of 50-step chunk), seed 7, EGL renderer, Euler NFE 10, bench_forget libero_eval client")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    import wandb
    from starVLA.training.trainer_utils import team_wandb as team

    env = team._read_env_file(REPO / ".env") if (REPO / ".env").exists() else {}
    if not env:
        common = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--path-format=absolute", "--git-common-dir"],
                                capture_output=True, text=True).stdout.strip()
        if common:
            env = team._read_env_file(Path(common).parent / ".env")
    if not os.environ.get("WANDB_API_KEY") and (env.get("WANDB_API_KEY") or env.get("WANDB_KEY")):
        os.environ["WANDB_API_KEY"] = env.get("WANDB_API_KEY") or env.get("WANDB_KEY")
    team.setup_team_wandb_env()

    base = REPO / "playground/Checkpoints" / a.run / "final_model/pytorch_model.eval"
    rows, files = [], []
    for s in SUITES:
        for f in sorted((base / s).glob("task_*.json")):
            r = json.loads(f.read_text())
            rows.append([s, r["task_id"], r["task"], r["success_rate"], r["num_success"], r["num_episodes"]])
            files.append((s, f))
    assert len(rows) == 40 and all(r[5] == 50 for r in rows), (len(rows), "incomplete eval")
    cats = {s: sum(r[4] for r in rows if r[0] == s) / sum(r[5] for r in rows if r[0] == s) for s in SUITES}
    sr = sum(cats.values()) / len(cats)

    name = f"{BRANCH}_{a.run}"
    runs = [r for r in wandb.Api(timeout=60).runs(f"{team.TEAM_WANDB_ENTITY}/{team.TEAM_WANDB_PROJECT}")
            if r.name == name and "failed" not in r.tags]
    assert len(runs) == 1, (name, len(runs))
    run = wandb.init(entity=team.TEAM_WANDB_ENTITY, project=team.TEAM_WANDB_PROJECT, id=runs[0].id, resume="must")
    k = "eval_egl"
    run.summary.update({f"{k}/success_rate": sr, f"{k}/protocol": PROTOCOL + (f". {a.note}" if a.note else ""),
                        **{f"{k}/category/{c}": v for c, v in cats.items()},
                        **{f"{k}/task/{r[0]}/{r[1]:02d}": r[3] for r in rows}})
    run.log({f"{k}/table": wandb.Table(columns=["suite", "task_id", "task", "success_rate", "num_success",
                                                "num_episodes"], data=rows)})
    art = wandb.Artifact(f"eval_results_{a.run}", type="eval_results", description=PROTOCOL)
    for s, f in files:
        art.add_file(str(f), name=f"{k}/{s}/{f.name}")
    run.log_artifact(art, aliases=["latest"])
    print(f"{name}: {100 * sr:.1f}%", {c: round(100 * v, 1) for c, v in cats.items()})
    print(run.url)
    run.finish()


if __name__ == "__main__":
    main()
