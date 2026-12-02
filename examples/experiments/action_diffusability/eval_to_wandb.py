"""Attach an exp/action_diffusability run's RoboCasa eval (eval_osmesa/...) and its flow-loss probe (probe/loss_t/<t>)
to its training run on the team W&B.

    python -m examples.experiments.action_diffusability.eval_to_wandb --kind human_dequant
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

import numpy as np

from examples.simBenchmarks.Robocasa_human50.agent_teleop.eval_to_wandb import CK, PROTOCOL, REPO, load_eval, summarize

BRANCH = "exp/action_diffusability"
PROBE = Path("/mnt/nvme/duhoekim/logs/action_diff/probe")
WHAT = {"human_dequant": "human data, arm targets dequantized during training (uniform noise of one lattice cell: "
                         "pos 1/140, rot 1/350; STARVLA_DEQUANT=1); eval without it",
        "human_tunif": "human data, training t ~ Uniform(0,1) instead of Beta(1.5,1) (STARVLA_TIME_BETA=1,1)",
        "agent_hqdz": "agent data with human texture: sigma-delta quantized to the human lattice + per-axis deadzone fitted "
                      "to the human exact-zero shares (robocasa_agent50_hqdz)",
        "agent_hq": "agent data sigma-delta quantized to the human lattice, no deadzone (robocasa_agent50_hq)"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True, choices=list(WHAT))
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

    run_id = f"{a.kind}_smolvla_30k"
    rows, files = load_eval(CK / run_id)
    sr, cats = summarize(rows)
    probes = sorted(PROBE.glob(f"probe_{run_id}_on_*.jsonl"))
    summ = {"eval_osmesa/success_rate": sr, "eval_osmesa/protocol": f"{PROTOCOL}. Run: {WHAT[a.kind]}",
            **{f"eval_osmesa/category/{c}": v for c, v in cats.items()}, **{f"eval_osmesa/task/{r[0]}": r[2] for r in rows}}
    for p in probes:
        R = [json.loads(l) for l in p.open()]
        for t in R[0]["loss_t"]:
            summ[f"probe/loss_t/{t}"] = float(np.mean([r["loss_t"][t] for r in R]))
        summ["probe/straightness_err"] = float(np.mean([r["straightness_err"] for r in R]))
        summ["probe/n_frames"] = len(R)
        summ["probe/protocol"] = (f"{p.stem}: flow-matching loss at fixed t on the model's own training frames "
                                  "(model_probe.py --nfe 1,10 --tag fast), arm+gripper dims, normalized space")

    name = f"{BRANCH}_{run_id}"
    runs = [r for r in wandb.Api(timeout=60).runs(f"{team.TEAM_WANDB_ENTITY}/{team.TEAM_WANDB_PROJECT}")
            if r.name == name and "failed" not in r.tags]
    assert len(runs) == 1, (name, len(runs))
    run = wandb.init(entity=team.TEAM_WANDB_ENTITY, project=team.TEAM_WANDB_PROJECT, id=runs[0].id, resume="must")
    run.summary.update(summ)
    run.log({"eval_osmesa/table": wandb.Table(columns=["task", "category", "success_rate", "num_success", "num_episodes"], data=rows)})
    art = wandb.Artifact(f"eval_results_{run_id}", type="eval_results", description=PROTOCOL)
    for f in files:
        art.add_file(str(f), name=f"eval_osmesa/{f.name}")
    for p in probes:
        art.add_file(str(p), name=f"probe/{p.name}")
    run.log_artifact(art, aliases=["latest"])
    print(f"{name}: {100 * sr:.1f}%", {c: round(100 * v, 1) for c, v in cats.items()}, run.url)
    run.finish()


if __name__ == "__main__":
    main()
