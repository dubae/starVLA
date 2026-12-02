"""Do rollouts copy training chunks? Distance from each executed 50-step arm chunk of a policy's eval rollouts to the
nearest 50-step chunk (any offset) of the same task's training demos, vs the same distance for held-out human demos
(natural novelty) and for training chunks themselves (leave-one-demo-out). Raw action units, arm dims 0:6, RMS per entry."""
import glob, json, sys
import numpy as np, pyarrow.parquet as pq, torch
torch.set_num_threads(8)
DS = "/mnt/nvme/duhoekim/wt_robocasa_agent/playground/Datasets/"
CK = "/mnt/nvme/duhoekim/wt_robocasa_agent/playground/Checkpoints/"
sys.path.insert(0, "/mnt/nvme/duhoekim/wt_action_diff")
from examples.simBenchmarks.Robocasa_human50.human50_tasks import AGENT_POC_TASKS

def eps(name, task):
    fs = sorted(glob.glob(f"{DS}{name}/**/{task}/**/data/chunk-*/episode_*.parquet", recursive=True))
    return [np.stack(pq.read_table(f, columns=["action"]).column("action").to_pylist()).astype(np.float32)[:, :6] for f in fs]

def chunks(E, stride):
    C, ep = [], []
    for i, a in enumerate(E):
        for s in range(0, len(a) - 49, stride): C.append(a[s:s + 50].ravel()); ep.append(i)
    return torch.tensor(np.stack(C)), np.array(ep)

def nn(Q, B, qep=None, bep=None):
    d = torch.cdist(Q, B) / np.sqrt(300)
    if qep is not None: d[torch.tensor(qep[:, None] == bep[None])] = float("inf")
    return d.min(1).values.numpy()

run = sys.argv[1] if len(sys.argv) > 1 else "human_smolvla_30k"
train_src = "robocasa_human50_matched" if run.startswith("human") else "robocasa_agent50"
res = {"rollout_succ": [], "rollout_fail": [], "heldout": [], "train_lodo": []}
for task in AGENT_POC_TASKS:
    B, bep = chunks(eps(train_src, task), 1)
    H, _ = chunks(eps("robocasa_human50_heldout", task), 10)
    T, tep = chunks(eps(train_src, task), 10)
    res["heldout"] += nn(H, B).tolist(); res["train_lodo"] += nn(T, B, tep, bep).tolist()
    for f in sorted(glob.glob(f"{CK}{run}/final_model/pytorch_model.eval/robocasa_human50_osmesa_traj/traj/{task}_ep*.npz")):
        z = np.load(f); a = z["action"][:, :6].astype(np.float32); nc = z["new_chunk"]
        st = [s for s in np.flatnonzero(np.diff(np.concatenate([[-1], nc])) != 0) if s + 50 <= len(a)]
        if not st: continue
        R = torch.tensor(np.stack([a[s:s + 50].ravel() for s in st]))
        res["rollout_succ" if bool(z["success"]) else "rollout_fail"] += nn(R, B).tolist()
out = {k: dict(n=len(v), median=float(np.median(v)), q25=float(np.quantile(v, .25)), q75=float(np.quantile(v, .75))) for k, v in res.items()}
print(run, json.dumps(out, indent=1))
json.dump({k: v for k, v in res.items()}, open(f"/mnt/nvme/duhoekim/logs/action_diff/analysis/rollout_nn_{run}.json", "w"))
