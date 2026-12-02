"""Figures for 'human action values are concentrated' and 'flow loss near the data end' (real values)."""
import glob, json
import numpy as np, pyarrow.parquet as pq
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DS = "/mnt/nvme/duhoekim/wt_robocasa_agent/playground/Datasets/"
CK = "/mnt/nvme/duhoekim/wt_robocasa_agent/playground/Checkpoints/"
A = "/mnt/nvme/duhoekim/logs/robocasa_agent/analysis/"
OUT = "/mnt/nvme/duhoekim/logs/action_diff/analysis/"
HUM, AGT, GRY, AQU = "#f47230", "#257de0", "#9c9c9c", "#00b894"
INK, INK2 = "#1a1a1a", "#666666"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#bbbbbb",
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.titleweight": "bold",
                     "axes.titlesize": 12, "axes.titlelocation": "left", "figure.dpi": 150, "font.family": "DejaVu Sans"})
STEP = 1 / 140  # position lattice step (action units); x 0.05 m = 0.357 mm per control step


def load(name, split_eps=False):
    E = [np.stack(pq.read_table(f, columns=["action"]).column("action").to_pylist()).astype(np.float64)[:, :6]
         for f in sorted(glob.glob(DS + name + "/**/data/chunk-*/episode_*.parquet", recursive=True))]
    return E if split_eps else np.concatenate(E)


Eh, Ea = load("robocasa_human50_matched", True), load("robocasa_agent50", True)
H, G = np.concatenate(Eh), np.concatenate(Ea)
# executed arm commands of the human-trained policy in its eval rollouts (traj logging rerun)
P = np.concatenate([np.load(f)["action"][:, :6] for f in
                    sorted(glob.glob(CK + "human_smolvla_30k/final_model/pytorch_model.eval/robocasa_human50_osmesa_traj/traj/*.npz"))])
stats = {"human_zero": (H == 0).mean(0).tolist(), "agent_zero": (G == 0).mean(0).tolist(), "policy_zero": (P == 0).mean(0).tolist(),
         "policy_absl_1e-3": (np.abs(P) < 1e-3).mean(0).tolist(),
         **{f"{k}_half": (np.abs(X) < np.array([STEP / 2] * 3 + [1 / 700] * 3)).mean(0).tolist() for k, X in (("human", H), ("agent", G), ("policy", P))}, "n_human": len(H), "n_agent": len(G), "n_policy": len(P),
         "human_uniq_dim0": int(len(np.unique(H[:, 0]))), "agent_uniq_dim0": int(len(np.unique(G[:, 0]))),
         "human_on_lattice_dim0": float(np.mean(np.abs(H[:, 0] * 140 - np.round(H[:, 0] * 140)) < 1e-4)),
         "policy_on_lattice_dim0": float(np.mean(np.abs(P[:, 0] * 140 - np.round(P[:, 0] * 140)) < 1e-2))}

# ---------------- Figure 1: value concentration ----------------
fig = plt.figure(figsize=(13, 8.2))
gs = fig.add_gridspec(2, 3, height_ratios=[1.05, 1], hspace=0.45, wspace=0.28)
ax = fig.add_subplot(gs[0, :])
lo, hi, w = -0.15, 0.15, STEP / 10
bins = np.arange(lo, hi + w, w) - w / 2
for X, c, lab in [(G, AGT, "agent data (scripted planner)"), (H, HUM, "human teleop data")]:
    h, e = np.histogram(X[:, 0], bins=bins)
    ax.step(e[:-1] + w / 2, h / len(X) * 100, where="mid", color=c, lw=1.3, label=lab)
ax.set_xlim(lo, hi); ax.set_yscale("log"); ax.set_ylim(1e-3, 40)
ax.set_xlabel("x-axis position command a  (action units; 1.0 = 5 cm per control step)")
ax.set_ylabel("% of frames per bin (log)")
ax.set_title("(a) Value histogram of one arm axis, bin = 1/10 lattice step")
ax.annotate(f"a = 0 exactly:\n{100 * stats['human_zero'][0]:.1f}% of human frames", xy=(0, 100 * stats['human_zero'][0]),
            xytext=(0.035, 14), color=INK, fontsize=10, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
ax.annotate("spikes only at multiples of 1/140 = 0.00714\n(one lattice step = 0.357 mm per step)", xy=(-3 * STEP, 0.33),
            xytext=(-0.145, 6), color=INK, fontsize=10, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1, 0.8))
sec = ax.secondary_xaxis("top", functions=(lambda x: x * 50, lambda x: x / 50)); sec.set_xlabel("mm per control step (20 Hz)", color=INK2)

# (b) zoom: [-5,5] steps, human vs agent vs policy
ax = fig.add_subplot(gs[1, 0])
lo, hi, w = -5.5 * STEP, 5.5 * STEP, STEP / 20
bins = np.arange(lo, hi + w, w)
for X, c, lab in [(G, AGT, "agent data"), (P, GRY, "human-trained policy output"), (H, HUM, "human data")]:
    h, e = np.histogram(X[:, 0], bins=bins); ax.step(e[:-1] / STEP, h / len(X) * 100, where="post", color=c, lw=1.2, label=lab)
ax.set_yscale("log"); ax.set_ylim(1e-3, 40); ax.set_xlim(-5.5, 5.5)
ax.set_xticks(range(-5, 6)); ax.set_xlabel("a / (1/140)   [lattice steps]"); ax.set_ylabel("% of frames per bin (log)")
ax.set_title("(b) Zoom: ±5 lattice steps"); ax.legend(frameon=False, fontsize=9, loc="upper right")

# (c) time series
ax = fig.add_subplot(gs[1, 1])
eh = max(Eh, key=lambda e: (len(e) > 200) * (e[:, 0] == 0).mean() * (np.abs(e[:, 0]) > 0.05).mean())
ea = Ea[int(np.argmin([abs(len(e) - len(eh)) for e in Ea]))]
s = slice(60, 180)
ax.plot(np.arange(120), eh[s, 0], drawstyle="steps-post", color=HUM, lw=1.3, label="human episode")
ax.plot(np.arange(120), ea[s, 0], color=AGT, lw=1.3, label="agent episode")
ax.axhline(0, color=GRY, lw=0.6)
ax.set_xlabel("control step (20 Hz)"); ax.set_ylabel("x-axis command a"); ax.set_title("(c) One episode, 120 steps")
ax.legend(frameon=False, fontsize=9)

# (d) exact-zero fraction per axis
ax = fig.add_subplot(gs[1, 2])
names = ["x", "y", "z", "roll", "pitch", "yaw"]; xx = np.arange(6); bw = 0.27
for k, (key, c, lab) in enumerate([("human_half", HUM, "human data"), ("policy_half", GRY, "human-trained policy output"),
                                   ("agent_half", AGT, "agent data")]):
    ax.bar(xx + (k - 1) * bw, 100 * np.array(stats[key]), bw - 0.03, color=c, label=lab)
    if key == "policy_half":
        for xi, v in zip(xx, stats[key]): ax.text(xi + (k - 1) * bw, 100 * v + 0.8, f"{100 * v:.0f}", ha="center", fontsize=8, color=INK)
ax.set_xticks(xx, names); ax.set_ylabel("% of frames that round to 0\n(|a| < half a lattice step)"); ax.set_title("(d) Share of 'axis at rest' per axis"); ax.set_ylim(0, 60)
ax.legend(frameon=False, fontsize=9, loc="upper left")
fig.savefig(OUT + "fig1_concentration.png", bbox_inches="tight", facecolor="white")

# ---------------- Figure 2: loss by noise level ----------------
runs = [("human", "probe_human_smolvla_30k_on_human_main", HUM, "-"), ("human (seed 7)", "probe_human_seed7_smolvla_30k_on_human_fast", HUM, ":"),
        ("agent", "probe_agent_smolvla_30k_on_agent", AGT, "-"), ("agent retimed", "probe_retimed_smolvla_30k_on_retimed", AGT, ":"),
        ("human LP5", "probe_human_lp5_smolvla_30k_on_human_lp5_fast", AQU, "-")]
curves = {}
for nm, f, c, ls in runs:
    R = [json.loads(l) for l in open(A + f + ".jsonl")]
    ts = sorted(R[0]["loss_t"], key=float)
    L = np.array([[r["loss_t"][t] for t in ts] for r in R])
    m = L.mean(0); se = L.std(0) / np.sqrt(len(L))
    curves[nm] = dict(t=[float(t) for t in ts], loss=m.tolist(), se=se.tolist(), n=len(R))
stats["loss_t"] = curves

fig, axs = plt.subplots(1, 3, figsize=(13.5, 4.4), gridspec_kw=dict(wspace=0.32))
ax = axs[0]
for nm, f, c, ls in runs:
    d = curves[nm]; ax.errorbar(d["t"], d["loss"], yerr=2 * np.array(d["se"]), color=c, ls=ls, marker="o", ms=4, lw=1.5, capsize=2, label=nm)
ax.set_yscale("log"); ax.set_xlim(1.0, 0.0)
ax.set_xlabel("noise level t   (1 = pure noise  →  0 = data)"); ax.set_ylabel("flow-matching loss (MSE of velocity)")
ax.set_title("(a) Loss at a fixed noise level"); ax.legend(frameon=False, fontsize=9)
ax.text(0.5, 0.03, "each model on its own training frames,\n±2 SE over frames", transform=ax.transAxes, fontsize=8.5, color=INK2)

ax = axs[1]
t = np.array(curves["human"]["t"]); r = np.array(curves["human"]["loss"]) / np.array(curves["agent"]["loss"])
r2 = np.array(curves["human (seed 7)"]["loss"]) / np.array(curves["agent"]["loss"])
ax.axhline(1, color=GRY, lw=0.8)
ax.plot(t, r, color=HUM, marker="o", lw=1.8, label="human / agent")
ax.plot(t, r2, color=HUM, marker="o", lw=1.2, ls=":", label="human seed 7 / agent")
for ti, ri in zip(t, r):
    ax.annotate(f"{ri:.2f}×", (ti, ri), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9, color=INK)
ax.set_xlim(1.02, -0.02); ax.set_ylim(0, 2.0)
ax.set_xlabel("noise level t   (→ data)"); ax.set_ylabel("loss ratio"); ax.set_title("(b) Human loss relative to agent")
ax.legend(frameon=False, fontsize=9, loc="upper left")

ax = axs[2]
tt = np.linspace(0.001, 1, 400)
ax.fill_between(tt, 1.5 * np.sqrt((tt - 0.001) / 0.999) / 0.999, color=GRY, alpha=0.35, lw=0)
ax.plot(tt, 1.5 * np.sqrt((tt - 0.001) / 0.999) / 0.999, color=INK2, lw=1.2)
ax.axvspan(0, 0.1, color=HUM, alpha=0.12, lw=0)
ax.text(0.115, 1.25, "t < 0.1:\n3.2% of\ntraining\nsamples", fontsize=9, color=INK, ha="right")
ax.set_xlim(1.0, 0.0); ax.set_ylim(0, 1.6)
ax.set_xlabel("noise level t   (→ data)"); ax.set_ylabel("density"); ax.set_title("(c) Training t ~ Beta(1.5, 1)")
fig.savefig(OUT + "fig2_loss_by_t.png", bbox_inches="tight", facecolor="white")
json.dump(stats, open(OUT + "stats.json", "w"), indent=1)
print(json.dumps({k: v for k, v in stats.items() if k != "loss_t"}, indent=0))
for nm, d in curves.items():
    print(nm, d["n"], [round(x, 4) for x in d["loss"]])
