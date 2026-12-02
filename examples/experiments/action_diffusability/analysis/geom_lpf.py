"""Does high-frequency content raise the local intrinsic dimension? TwoNN (across demos) of 50-step arm chunks after
an episode-level DCT low-pass at several cutoffs; normalization fixed to the unfiltered data's per-axis min/max."""
import glob, json
import numpy as np, pyarrow.parquet as pq, torch
from scipy.fft import dct, idct
torch.set_num_threads(4)
DS = "/mnt/nvme/duhoekim/wt_robocasa_agent/playground/Datasets/"
OUT = "/mnt/nvme/duhoekim/logs/action_diff/analysis/"
rng = np.random.default_rng(0)

def load(name):
    return [np.stack(pq.read_table(f, columns=["action"]).column("action").to_pylist()).astype(np.float64)[:, :6]
            for f in sorted(glob.glob(DS + name + "/**/data/chunk-*/episode_*.parquet", recursive=True))]

def lp(x, f):
    if f is None: return x
    n = len(x); C = dct(x, axis=0, norm="ortho"); C[np.arange(n) * 20 / (2 * n) >= f] = 0
    return idct(C, axis=0, norm="ortho")

def twonn(X, ep):
    X = torch.from_numpy(X).float(); ep = torch.from_numpy(ep); r1s, r2s = [], []
    for i in range(0, len(X), 2048):
        d = torch.cdist(X[i:i + 2048], X); d[d < 1e-9] = float("inf"); d[ep[i:i + 2048, None] == ep[None]] = float("inf")
        v, _ = d.topk(2, largest=False); r1s.append(v[:, 0]); r2s.append(v[:, 1])
    r1, r2 = torch.cat(r1s).numpy(), torch.cat(r2s).numpy(); ok = np.isfinite(r2) & (r1 > 0)
    mu = np.sort(r2[ok] / r1[ok])[: int(0.9 * ok.sum())]
    return float(len(mu) / np.log(mu).sum()), float(np.median(r1[ok]))

res = {}
for name in ["robocasa_human50_matched", "robocasa_agent50"]:
    E = load(name); F = np.concatenate(E); lo, hi = F.min(0), F.max(0)
    for f in [None, 6, 3, 2, 1, 0.5]:
        El = [lp(e, f) for e in E]
        C = np.stack([2 * (e[s:s + 50] - lo) / (hi - lo) - 1 for e in El for s in range(0, len(e) - 49, 10)]).reshape(-1, 300)
        EP = np.array([i for i, e in enumerate(El) for s in range(0, len(e) - 49, 10)])
        ix = rng.choice(len(C), min(20000, len(C)), replace=False)
        d, r1 = twonn(C[ix], EP[ix])
        kept = float(sum(((e - e.mean(0)) ** 2).sum() for e in El) / sum(((e - e.mean(0)) ** 2).sum() for e in E))
        res[f"{name}|{f}"] = dict(twonn=d, nn_median=r1, energy_kept=kept)
        print(f"{name:26s} cutoff {str(f):>4s} Hz  energy kept {100*kept:6.2f}%  TwoNN d = {d:5.1f}  NN median {r1:.3f}", flush=True)
json.dump(res, open(OUT + "geom_lpf.json", "w"), indent=1)
