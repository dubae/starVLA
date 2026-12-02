"""Spectral bias of the trained policies: per-frequency reconstruction of 50-step arm-action chunks.

Paired (same observation): NFE-10 samples vs the recorded chunk on training frames (model_probe --save-samples).
Unpaired: chunks the policy executed in its eval rollouts (STARVLA_LOG_TRAJ=1, N_ACT=50 -> one chunk per query)
vs the training chunks. Transform: DCT-II (ortho) over the 50 steps of each arm axis after removing the chunk mean;
index k -> k * 20 / (2 * 50) = 0.2 k Hz at 20 Hz control.
"""
import glob, json, os
import numpy as np, pyarrow.parquet as pq
from scipy.fft import dct
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.environ.get("SPEC_OUT", "/mnt/nvme/duhoekim/logs/action_diff/analysis/")
DS = "/mnt/nvme/duhoekim/wt_robocasa_agent/playground/Datasets/"
CK = "/mnt/nvme/duhoekim/wt_robocasa_agent/playground/Checkpoints/"
SAMPLES = {"human": "/mnt/nvme/duhoekim/logs/robocasa_agent/analysis/samples_human_smolvla_30k_on_human_dense.npz",
           "agent": "/mnt/nvme/duhoekim/logs/action_diff/probe/samples_agent_smolvla_30k_on_agent_spec.npz"}
DATA = {"human": "robocasa_human50_matched", "agent": "robocasa_agent50"}
COL = {"human": "#f47230", "agent": "#257de0"}
HZ = np.arange(50) * 0.2
BANDS = [(1, 5, "0.2–0.8 Hz"), (5, 15, "1–2.8 Hz"), (15, 30, "3–5.8 Hz"), (30, 50, "6–9.8 Hz")]


def spec(x):  # x [..., 50, A] -> DCT coefficients [..., 50, A] of the mean-removed chunk
    return dct(x - x.mean(-2, keepdims=True), axis=-2, norm="ortho")


def train_chunks(name, stride=10):
    C = []
    for f in sorted(glob.glob(DS + name + "/**/data/chunk-*/episode_*.parquet", recursive=True)):
        a = np.stack(pq.read_table(f, columns=["action"]).column("action").to_pylist()).astype(np.float64)[:, :6]
        C += [a[s:s + 50] for s in range(0, len(a) - 49, stride)]
    return np.stack(C)


def rollout_chunks(run):
    C = []
    for f in sorted(glob.glob(CK + run + "/final_model/pytorch_model.eval/robocasa_human50_osmesa_traj/traj/*.npz")):
        z = np.load(f); a, nc = z["action"][:, :6].astype(np.float64), z["new_chunk"]
        for s in np.flatnonzero(np.diff(np.concatenate([[-1], nc])) != 0):  # new_chunk = running query count
            if s + 50 <= len(a): C.append(a[s:s + 50])
    return np.stack(C) if C else None


res = {}
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#bbbbbb",
                     "axes.titleweight": "bold", "axes.titlesize": 12, "axes.titlelocation": "left", "figure.dpi": 150})
fig, axs = plt.subplots(2, 3, figsize=(16, 9), gridspec_kw=dict(hspace=0.45, wspace=0.3))
for src in ["human", "agent"]:
    r = {}
    if os.path.exists(SAMPLES[src]):
        z = np.load(SAMPLES[src])
        gt = z["gt"][:, :, :6].astype(np.float64); sm = z["samples"][:, :, :, :6].astype(np.float64)  # [N,50,6], [N,S,50,6]
        G, Sx = spec(gt), spec(sm); M = spec(sm.mean(1))
        Pg = (G ** 2).mean((0, 2)); Ps = (Sx ** 2).mean((0, 1, 3)); Pm = (M ** 2).mean((0, 2))
        err_s = ((Sx - G[:, None]) ** 2).mean((0, 1, 3)) / Pg      # one sample vs recorded
        err_m = ((M - G) ** 2).mean((0, 2)) / Pg                    # sample mean vs recorded
        spread = Sx.var(1).mean((0, 2)) / Pg                        # sample-to-sample variance
        corr = np.array([np.corrcoef(M[:, k].ravel(), G[:, k].ravel())[0, 1] for k in range(50)])
        r.update(n_frames=len(gt), n_samples=sm.shape[1], P_gt=Pg, P_sample=Ps, P_mean=Pm, relerr_sample=err_s,
                 relerr_mean=err_m, spread=spread, corr_mean=corr)
        k = np.arange(1, 50)
        axs[0, 0].loglog(HZ[k], Pg[k], color=COL[src], lw=2, label=f"{src} data (recorded)")
        axs[0, 0].loglog(HZ[k], Ps[k], color=COL[src], lw=1.3, ls="--", label=f"{src} model, one sample")
        axs[0, 1].semilogx(HZ[k], Ps[k] / Pg[k], color=COL[src], lw=2, label=f"{src}: one sample")
        axs[0, 1].semilogx(HZ[k], Pm[k] / Pg[k], color=COL[src], lw=1.2, ls=":", label=f"{src}: mean of {sm.shape[1]} samples")
        axs[0, 2].semilogx(HZ[k], err_s[k], color=COL[src], lw=2, label=f"{src}: one sample")
        axs[0, 2].semilogx(HZ[k], err_m[k], color=COL[src], lw=1.2, ls=":", label=f"{src}: sample mean")
        axs[1, 0].semilogx(HZ[k], corr[k], color=COL[src], lw=2, label=src)
    T = train_chunks(DATA[src]); R = rollout_chunks(f"{src}_smolvla_30k")
    Pt = (spec(T) ** 2).mean((0, 2)); r.update(P_train_raw=Pt, n_train_chunks=len(T))
    k = np.arange(1, 50)
    axs[1, 1].loglog(HZ[k], Pt[k], color=COL[src], lw=2, label=f"{src} training chunks")
    if R is not None:
        Pr = (spec(R) ** 2).mean((0, 2)); r.update(P_rollout_raw=Pr, n_rollout_chunks=len(R))
        axs[1, 1].loglog(HZ[k], Pr[k], color=COL[src], lw=1.3, ls="--", label=f"{src} policy in rollouts")
        axs[1, 2].semilogx(HZ[k], Pr[k] / Pt[k], color=COL[src], lw=2, label=src)
    r["bands"] = {}
    for lo, hi, lab in BANDS:
        b = {"train_vs_rollout_power": float(r["P_rollout_raw"][lo:hi].sum() / Pt[lo:hi].sum()) if "P_rollout_raw" in r else None}
        if "P_gt" in r:
            b.update(sample_power=float(r["P_sample"][lo:hi].sum() / r["P_gt"][lo:hi].sum()),
                     relerr_sample=float((r["relerr_sample"][lo:hi] * r["P_gt"][lo:hi]).sum() / r["P_gt"][lo:hi].sum()),
                     relerr_mean=float((r["relerr_mean"][lo:hi] * r["P_gt"][lo:hi]).sum() / r["P_gt"][lo:hi].sum()))
        r["bands"][lab] = b
    res[src] = {k2: (v.tolist() if isinstance(v, np.ndarray) else v) for k2, v in r.items()}
    print(src, {k2: v for k2, v in r.items() if k2.startswith("n_")}, json.dumps(r["bands"]))

for ax in axs.flat: ax.set_xlabel("frequency (Hz, 20 Hz control; DCT over 50 steps)")
axs[0, 0].set(ylabel="power per DCT coefficient", title="(a) Paired: power spectrum, data vs model")
axs[0, 1].axhline(1, color="#9c9c9c", lw=0.8); axs[0, 1].set(ylabel="model power / data power", title="(b) Power recovered per frequency", ylim=(0, 2))
axs[0, 2].axhline(1, color="#9c9c9c", lw=0.8); axs[0, 2].set(ylabel="|model − data|² / |data|²", title="(c) Relative error per frequency", ylim=(0, 2.2))
axs[0, 2].text(0.03, 0.9, "1 = no better than predicting 0;\n2 = independent signal of equal power", transform=axs[0, 2].transAxes, fontsize=8.5, color="#666")
axs[1, 0].axhline(0, color="#9c9c9c", lw=0.8); axs[1, 0].set(ylabel="corr(sample mean, data)", title="(d) Correlation with the recorded chunk", ylim=(-0.1, 1))
axs[1, 1].set(ylabel="power (raw action units)", title="(e) Unpaired: rollouts vs training chunks")
axs[1, 2].axhline(1, color="#9c9c9c", lw=0.8); axs[1, 2].set(ylabel="rollout power / training power", title="(f) Rollout power relative to data")
for ax in axs.flat: ax.legend(frameon=False, fontsize=8.5)
fig.savefig(OUT + "fig4_spectral_bias.png", bbox_inches="tight", facecolor="white")
json.dump(res, open(OUT + "spec_bias.json", "w"))
