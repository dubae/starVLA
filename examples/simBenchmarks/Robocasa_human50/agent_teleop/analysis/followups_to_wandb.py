"""Attach the OSMesa eval of the human-data follow-up runs (human_lp5, human_seed7) to their training runs.

    python -m examples.simBenchmarks.Robocasa_human50.agent_teleop.analysis.followups_to_wandb
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

from examples.simBenchmarks.Robocasa_human50.agent_teleop.eval_to_wandb import BRANCH, CK, PROTOCOL, REPO, load_eval, summarize

RUNS = {"human_lp5_smolvla_30k": ("human_lp5", "Human-50 matched demos with the arm commands (dims 0:6) low-passed by a centred "
                                  "5-step moving average per episode (analysis/make_lp_dataset.py); gripper/base/state/videos unchanged"),
        "human_seed7_smolvla_30k": ("human_seed7", "same data and recipe as human_smolvla_30k, training seed 7 instead of 42 "
                                    "(run-to-run variance reference)")}


def main():
    import wandb
    from starVLA.training.trainer_utils import team_wandb as team

    env = team._read_env_file(REPO / ".env") if (REPO / ".env").exists() else {}
    common = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--path-format=absolute", "--git-common-dir"],
                            capture_output=True, text=True).stdout.strip()
    if common and not env:
        env = team._read_env_file(Path(common).parent / ".env")
    if not os.environ.get("WANDB_API_KEY") and (env.get("WANDB_API_KEY") or env.get("WANDB_KEY")):
        os.environ["WANDB_API_KEY"] = env.get("WANDB_API_KEY") or env.get("WANDB_KEY")
    team.setup_team_wandb_env()
    api = wandb.Api(timeout=60)
    hs, _ = summarize(load_eval(CK / "human_smolvla_30k")[0])
    for run_id, (tag, what) in RUNS.items():
        rows, files = load_eval(CK / run_id)
        sr, cats = summarize(rows)
        name = f"{BRANCH}_{run_id}"
        runs = [r for r in api.runs(f"{team.TEAM_WANDB_ENTITY}/{team.TEAM_WANDB_PROJECT}") if r.name == name and "failed" not in r.tags]
        assert len(runs) == 1, (name, len(runs))
        run = wandb.init(entity=team.TEAM_WANDB_ENTITY, project=team.TEAM_WANDB_PROJECT, id=runs[0].id, resume="must")
        run.summary.update({"eval_osmesa/success_rate": sr, "eval_osmesa/protocol": PROTOCOL,
                            "eval_osmesa/num_episodes": sum(r[4] for r in rows),
                            **{f"eval_osmesa/category/{c}": v for c, v in cats.items()},
                            **{f"eval_osmesa/task/{r[0]}": r[2] for r in rows},
                            "eval_osmesa/ref_human_success_rate": hs, "data/source": what})
        run.log({"eval_osmesa/table": wandb.Table(columns=["task", "category", "success_rate", "num_success", "num_episodes"], data=rows)})
        art = wandb.Artifact(f"eval_results_{run_id}", type="eval_results", description=f"raw evaluation result JSONs of {name}")
        for f in files:
            art.add_file(str(f), name=f"eval_osmesa/{f.name}")
        run.log_artifact(art, aliases=["latest"])
        run.tags = tuple(sorted(set(runs[0].tags) | {"robocasa_agent", f"data_{tag}", "smolvla", "human_analysis"}))
        run.notes = f"{what}. Eval: {PROTOCOL}."
        print(f"{name}: {100 * sr:.1f}% -> {run.url}")
        run.finish()


if __name__ == "__main__":
    main()
