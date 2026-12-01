"""Attach the exp/robocasa_agent evaluations to the two training runs on the team W&B and print
the human-vs-agent comparison.

    python -m examples.simBenchmarks.Robocasa_human50.agent_teleop.eval_to_wandb [--steps 30] [--dry-run]

Per run: summary keys eval_osmesa/success_rate, eval_osmesa/category/<C>, eval_osmesa/task/<T>,
eval_osmesa/protocol, data/*; a per-task table; the raw result JSONs as an `eval_results` artifact.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
CK = REPO / "playground/Checkpoints"
DS = REPO / "playground/Datasets"
BRANCH = "exp/robocasa_agent"

from examples.simBenchmarks.Robocasa_human50.human50_tasks import AGENT_POC_TASKS, HUMAN50_TASKS  # noqa: E402

CAT = {"kitchen_doors": "Doors", "kitchen_drawer": "Drawers", "kitchen_sink": "Sink", "kitchen_stove": "Stove",
       "kitchen_coffee": "Coffee", "kitchen_microwave": "Microwave", "kitchen_pnp": "Pick-and-place"}
TASK_CAT = {t: CAT[p.split("/")[2]] for t, (p, _) in HUMAN50_TASKS.items()}
PROTOCOL = ("RoboCasa Human-50 (v0.2) official eval split (obj_instance_split B, layout/style (1,1),(2,2),(4,4),(6,9),(7,10)), "
            f"{len(AGENT_POC_TASKS)} non-PnP tasks without CoffeeSetupMug x 50 episodes, registry horizons, N_ACT=50, env seed 0 "
            "(2 episode shards per task), policy server bf16, NFE=10 Euler steps, renderer OSMesa (CPU)")
DATA = {"human": ("robocasa_human50_matched", "Human-50 teleoperation demos (the official 50_demos of each task)"),
        "agent": ("robocasa_agent50", "agent teleoperation: same 50 scenes per task (layout/style, objects, initial state, "
                                      "randomized cameras, generative textures restored exactly), actions from LLM-written "
                                      "scripted policies (Claude Opus subagents), arm + gripper only"),
        "mix": (("robocasa_human50_matched", "robocasa_agent50"), "human + agent teleoperation demos of the same 750 scenes "
                "(1500 demos, equal weight), same recipe and step count as the single-source runs"),
        "retimed": ("robocasa_agent50_retimed", "agent demos re-executed in the restored scenes with idle (all-zero arm) frames "
                    "removed and the stop-free path resampled to the human demo length (retime.py; fallbacks per scene logged)")}


def data_stats(names):
    eps = frames = 0
    for p in (q for n in ([names] if isinstance(names, str) else names) for q in (DS / n).glob("v0.1/single_stage/*/*/*/lerobot/meta/info.json")):
        i = json.loads(p.read_text()); eps += i["total_episodes"]; frames += i["total_frames"]
    return eps, frames


def load_eval(run_dir: Path):
    d = run_dir / "final_model/pytorch_model.eval/robocasa_human50_osmesa"
    rows, files = [], []
    for t in AGENT_POC_TASKS:
        p = d / f"{t}.json"
        if not p.is_file():
            raise FileNotFoundError(f"missing eval result {p}")
        r = json.loads(p.read_text())
        rows.append([t, TASK_CAT[t], r["success_rate"], r["num_success"], r["num_episodes"]])
        files.append(p)
    return rows, files


def summarize(rows):
    sr = sum(r[2] for r in rows) / len(rows)
    cats = {}
    for r in rows:
        cats.setdefault(r[1], []).append(r[2])
    return sr, {c: sum(v) / len(v) for c, v in cats.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=30, help="run id suffix in thousands (agent_smolvla_<N>k)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--upload", nargs="+", default=["human", "agent"], choices=list(DATA), help="runs to attach the eval to")
    a = ap.parse_args()
    res = {}
    for kind in dict.fromkeys(["human", "agent", *a.upload]):
        run_id = f"{kind}_smolvla_{a.steps}k"
        rows, files = load_eval(CK / run_id)
        res[kind] = (run_id, rows, files)

    hr, ar = {r[0]: r for r in res["human"][1]}, {r[0]: r for r in res["agent"][1]}
    print(f"{'task':20s} {'category':10s} {'human':>7s} {'agent':>7s} {'diff':>7s}")
    for t in AGENT_POC_TASKS:
        print(f"{t:20s} {TASK_CAT[t]:10s} {100 * hr[t][2]:6.1f}% {100 * ar[t][2]:6.1f}% {100 * (ar[t][2] - hr[t][2]):+6.1f}")
    hs, hc = summarize(res["human"][1]); as_, ac = summarize(res["agent"][1])
    for c in hc:
        print(f"{'  ' + c:31s} {100 * hc[c]:6.1f}% {100 * ac[c]:6.1f}% {100 * (ac[c] - hc[c]):+6.1f}")
    print(f"{'AVERAGE':31s} {100 * hs:6.1f}% {100 * as_:6.1f}% {100 * (as_ - hs):+6.1f}")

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
    for k in res:
        if k not in ("human", "agent"):
            ks, kc = summarize(res[k][1])
            print(f"{k:31s} {100 * ks:6.1f}%  " + "  ".join(f"{c} {100 * v:.1f}" for c, v in kc.items()))
    if a.dry_run:
        return
    for kind, (run_id, rows, files) in res.items():
        if kind not in a.upload:
            continue
        name = f"{BRANCH}_{run_id}"
        runs = [r for r in api.runs(f"{team.TEAM_WANDB_ENTITY}/{team.TEAM_WANDB_PROJECT}") if r.name == name and "failed" not in r.tags]
        assert len(runs) == 1, f"expected one active run named {name}, got {len(runs)}"
        run = wandb.init(entity=team.TEAM_WANDB_ENTITY, project=team.TEAM_WANDB_PROJECT, id=runs[0].id, resume="must")
        sr, cats = summarize(rows)
        eps, frames = data_stats(DATA[kind][0])
        run.summary.update({"eval_osmesa/success_rate": sr, "eval_osmesa/protocol": PROTOCOL,
                            "eval_osmesa/num_episodes": sum(r[4] for r in rows),
                            **{f"eval_osmesa/category/{c}": v for c, v in cats.items()},
                            **{f"eval_osmesa/task/{r[0]}": r[2] for r in rows},
                            **{f"eval_osmesa/ref_{k}_success_rate": v for k, v in {"human": hs, "agent": as_}.items() if k != kind},
                            "data/source": DATA[kind][1], "data/num_episodes": eps, "data/num_frames": frames})
        run.log({"eval_osmesa/table": wandb.Table(columns=["task", "category", "success_rate", "num_success", "num_episodes"], data=rows)})
        art = wandb.Artifact(f"eval_results_{run_id}", type="eval_results", description=f"raw evaluation result JSONs of {name}")
        for f in files:
            art.add_file(str(f), name=f"eval_osmesa/{f.name}")
        run.log_artifact(art, aliases=["latest"])
        tags = set(runs[0].tags) | {"robocasa_agent", f"data_{kind}", "smolvla"}
        run.tags = tuple(sorted(tags))
        run.notes = f"{DATA[kind][1]}. {eps} episodes / {frames} frames, 15 tasks x {50 * (2 if kind == 'mix' else 1)}. Eval: {PROTOCOL}."
        url = run.url
        run.finish()
        print(f"{name}: {100 * sr:.1f}% -> {url}")


if __name__ == "__main__":
    main()
