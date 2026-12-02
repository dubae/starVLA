"""Local intrinsic dimension (TwoNN, across demos) of arm-action chunks as a function of chunk length H."""
import glob, json
import numpy as np, pyarrow.parquet as pq, torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
torch.set_num_threads(4)
DS = "/mnt/nvme/duhoekim/wt_robocasa_agent/playground/Datasets/"
OUT = "/mnt/nvme/duhoekim/logs/action_diff/analysis/"
HS = [1, 2, 3, 5, 10, 20, 30, 50, 75, 100]
rng = np.random.default_rng(0)

def load(name):
    return [np.stack(pq.read_table(f, columns=["action"]).column("action").to_pylist()).astype(np.float64)[:, :6]
            for f in sorted(glob.glob(DS + name + "/**/data/chunk-*/episode_*.parquet", recursive=True))]

def twonn(X, ep):
    X = torch.from_numpy(X).float(); ep = torch.from_numpy(ep); r1s, r2s = [], []
    for i in range(0, len(X), 2048):
        d = torch.cdist(X[i:i + 2048], X); d[d < 1e-9] = float("inf"); d[ep[i:i + 2048, None] == ep[None]] = float("inf")
        v, _ = d.topk(2, largest=False); r1s.append(v[:, 0]); r2s.append(v[:, 1])
    r1, r2 = torch.cat(r1s).numpy(), torch.cat(r2s).numpy(); ok = np.isfinite(r2) & (r1 > 0)
    mu = np.sort(r2[ok] / r1[ok])[: int(0.9 * ok.sum())]
    return float(len(mu) / np.log(mu).sum()), float(np.median(r1[ok]) / np.sqrt(X.shape[1]))

import os
res = json.load(open(OUT + "geom_horizon.json")) if os.environ.get("REPLOT") else {}
for name, lab in ([] if os.environ.get("REPLOT") else
                  [("robocasa_human50_matched", "human"), ("robocasa_agent50", "agent"), ("robocasa_human50_lp5", "human LP5")]):
    E = load(name); F = np.concatenate(E); lo, hi = F.min(0), F.max(0)
    En = [2 * (e - lo) / (hi - lo) - 1 for e in E]
    res[lab] = {}
    for H in HS:
        C = np.stack([e[s:s + H].ravel() for e in En for s in range(0, len(e) - H + 1, 10)])
        EP = np.array([i for i, e in enumerate(En) for s in range(0, len(e) - H + 1, 10)])
        ix = rng.choice(len(C), min(20000, len(C)), replace=False)
        d, r1 = twonn(C[ix], EP[ix])
        res[lab][H] = dict(twonn=d, nn_rms=r1, n=len(ix))
        print(f"{lab:10s} H={H:3d} ({6*H:3d}-D)  TwoNN d = {d:5.1f}   NN dist RMS/entry {r1:.4f}  n={len(ix)}", flush=True)
if not os.environ.get("REPLOT"): json.dump(res, open(OUT + "geom_horizon.json", "w"), indent=1)

plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#bbbbbb",
                     "axes.titleweight": "bold", "axes.titlesize": 12, "axes.titlelocation": "left", "figure.dpi": 150})
fig, axs = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw=dict(wspace=0.28))
col = {"human": "#f47230", "agent": "#257de0", "human LP5": "#00b894"}
for lab, r in res.items():
    hs = sorted(r, key=int); d = [r[h]["twonn"] for h in hs]; nn = [r[h]["nn_rms"] for h in hs]
    axs[0].plot([int(h) for h in hs], d, color=col[lab], marker="o", lw=2, label=lab)
    axs[1].plot([int(h) for h in hs], nn, color=col[lab], marker="o", lw=2, label=lab)
    axs[0].annotate(f"{d[-1]:.1f}", (int(hs[-1]), d[-1]), textcoords="offset points", xytext=(6, -3), fontsize=9)
axs[0].plot(HS, [6 * h for h in HS], color="#bbbbbb", lw=0.8, ls=":"); axs[0].text(1.55, 13.5, "ambient dim = 6H", fontsize=8.5, color="#888", rotation=58)
axs[0].set_ylim(0, 30)
axs[0].axvline(50, color="#9c9c9c", lw=0.8, ls="--"); axs[0].text(51, 1, "training chunk = 50", fontsize=8.5, color="#666")
axs[0].set(xscale="log", xlabel="chunk length H (steps, 20 Hz)", ylabel="local intrinsic dimension (TwoNN)",
           title="(a) Intrinsic dimension vs chunk length"); axs[0].legend(frameon=False)
axs[1].axvline(50, color="#9c9c9c", lw=0.8, ls="--")
axs[1].set(xscale="log", xlabel="chunk length H (steps)", ylabel="nearest other-demo chunk, RMS per entry",
           title="(b) Distance to nearest other demo"); axs[1].legend(frameon=False)
fig.savefig(OUT + "fig6_dim_vs_horizon.png", bbox_inches="tight", facecolor="white")
