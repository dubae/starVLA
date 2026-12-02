"""Attach the inference-time ablation evals of a run (run_ablation_eval.sh) to its training run on the
team W&B as eval_osmesa_<ablation>/... summary keys (+ protocol, table, raw JSONs).

    python -m examples.simBenchmarks.Robocasa_human50.agent_teleop.analysis.ablations_to_wandb [--run human_smolvla_30k]
"""
from __future__ import annotations

import argparse
import os
import subprocess

from examples.simBenchmarks.Robocasa_human50.agent_teleop.eval_to_wandb import BRANCH, CK, PROTOCOL, REPO, summarize

ABL = {"traj": "baseline rerun with trajectory logging (same settings)",
       "abl_noise0": "initial flow noise scaled to 0 (STARVLA_FLOW_NOISE_SCALE=0, deterministic sampling)",
       "abl_nfe50": "NFE=50 Euler steps instead of 10",
       "abl_deadzone": "arm commands with |a|<0.01 snapped to 0 before env.step (STARVLA_DEADZONE=0.01)",
       "abl_nact25": "N_ACT=25: execute half of each 50-step chunk, then replan"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="human_smolvla_30k")
    a = ap.parse_args()
    import wandb
    from starVLA.training.trainer_utils import team_wandb as team

    env = team._read_env_file(REPO / ".env") if (REPO / ".env").exists() else {}
    common = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--path-format=absolute", "--git-common-dir"],
                            capture_output=True, text=True).stdout.strip()
    if common and not env:
        env = team._read_env_file(__import__("pathlib").Path(common).parent / ".env")
    if not os.environ.get("WANDB_API_KEY") and (env.get("WANDB_API_KEY") or env.get("WANDB_KEY")):
        os.environ["WANDB_API_KEY"] = env.get("WANDB_API_KEY") or env.get("WANDB_KEY")
    team.setup_team_wandb_env()
    name = f"{BRANCH}_{a.run}"
    runs = [r for r in wandb.Api(timeout=60).runs(f"{team.TEAM_WANDB_ENTITY}/{team.TEAM_WANDB_PROJECT}")
            if r.name == name and "failed" not in r.tags]
    assert len(runs) == 1, (name, len(runs))
    base = CK / a.run / "final_model/pytorch_model.eval"
    run = wandb.init(entity=team.TEAM_WANDB_ENTITY, project=team.TEAM_WANDB_PROJECT, id=runs[0].id, resume="must")
    art = wandb.Artifact(f"eval_results_{a.run}_ablations", type="eval_results", description="inference-time ablation evals")
    for suffix, what in ABL.items():
        d = base / f"robocasa_human50_osmesa_{suffix}"
        rows, files = load_eval_dir(d)
        sr, cats = summarize(rows)
        k = f"eval_osmesa_{suffix.replace('abl_', '')}"
        run.summary.update({f"{k}/success_rate": sr, f"{k}/protocol": f"{PROTOCOL}. Ablation: {what}",
                            **{f"{k}/category/{c}": v for c, v in cats.items()}, **{f"{k}/task/{r[0]}": r[2] for r in rows}})
        run.log({f"{k}/table": wandb.Table(columns=["task", "category", "success_rate", "num_success", "num_episodes"], data=rows)})
        for f in files:
            art.add_file(str(f), name=f"{k}/{f.name}")
        print(f"{k}: {100 * sr:.1f}%")
    run.log_artifact(art, aliases=["latest"])
    url = run.url
    run.finish()
    print(url)


def load_eval_dir(d):
    import json
    from examples.simBenchmarks.Robocasa_human50.agent_teleop.eval_to_wandb import AGENT_POC_TASKS, TASK_CAT
    rows, files = [], []
    for t in AGENT_POC_TASKS:
        f = d / f"{t}.json"
        r = json.loads(f.read_text())
        rows.append([t, TASK_CAT[t], r["success_rate"], r["num_success"], r["num_episodes"]])
        files.append(f)
    return rows, files


if __name__ == "__main__":
    main()
