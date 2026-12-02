"""Idea A: local intrinsic dimension (TwoNN across demos, 50-step chunks) after removing the timing of each demo."""
import glob, json, sys
from collections import defaultdict
import numpy as np, pyarrow.parquet as pq, torch
sys.path.insert(0, "/mnt/nvme/duhoekim/wt_action_diff")
from examples.experiments.action_diffusability.timing import retime, mean_speed
torch.set_num_threads(4)
DS = "/mnt/nvme/duhoekim/wt_robocasa_agent/playground/Datasets/"
OUT = "/mnt/nvme/duhoekim/logs/action_diff/analysis/"
rng = np.random.default_rng(0)

def load(name):
    E, T = [], []
    for f in sorted(glob.glob(DS + name + "/**/data/chunk-*/episode_*.parquet", recursive=True)):
        E.append(np.stack(pq.read_table(f, columns=["action"]).column("action").to_pylist()).astype(np.float64))
        T.append(f.split("/single_stage/")[1].split("/")[1])
    return E, T

def twonn(X, ep):
    X = torch.from_numpy(X).float(); ep = torch.from_numpy(ep); r1s, r2s = [], []
    for i in range(0, len(X), 2048):
        d = torch.cdist(X[i:i + 2048], X); d[d < 1e-9] = float("inf"); d[ep[i:i + 2048, None] == ep[None]] = float("inf")
        v, _ = d.topk(2, largest=False); r1s.append(v[:, 0]); r2s.append(v[:, 1])
    r1, r2 = torch.cat(r1s).numpy(), torch.cat(r2s).numpy(); ok = np.isfinite(r2) & (r1 > 0)
    mu = np.sort(r2[ok] / r1[ok])[: int(0.9 * ok.sum())]
    return float(len(mu) / np.log(mu).sum()), float(np.median(r1[ok]) / np.sqrt(X.shape[1]))

res = {}
for name, lab in [("robocasa_human50_matched", "human"), ("robocasa_agent50", "agent")]:
    E, T = load(name)
    sp = defaultdict(list)
    for e, t in zip(E, T): sp[t].append(mean_speed(e))
    sp = {t: float(np.mean(v)) for t, v in sp.items()}
    for mode in ["raw", "A1", "A2", "A3"]:
        El = [e[:, :6] if mode == "raw" else retime(e, mode, sp[t])[:, :6] for e, t in zip(E, T)]
        F = np.concatenate(El); lo, hi = F.min(0), F.max(0)
        C = np.stack([(2 * (e[s:s + 50] - lo) / (hi - lo) - 1).ravel() for e in El for s in range(0, len(e) - 49, 10)])
        EP = np.array([i for i, e in enumerate(El) for s in range(0, len(e) - 49, 10)])
        ix = rng.choice(len(C), min(20000, len(C)), replace=False)
        d, r1 = twonn(C[ix], EP[ix])
        L0 = np.mean([len(e) for e in E]); L1 = np.mean([len(e) for e in El])
        res[f"{lab}|{mode}"] = dict(twonn=d, nn_rms=r1, n_chunks=len(C), mean_len=L1, len_ratio=L1 / L0)
        print(f"{lab:6s} {mode:4s} TwoNN d = {d:5.1f}  NN RMS/entry {r1:.4f}  mean episode length {L1:6.1f} ({100*L1/L0:5.1f}%)  chunks {len(C)}", flush=True)
json.dump(res, open(OUT + "geom_timing.json", "w"), indent=1)
