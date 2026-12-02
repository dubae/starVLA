"""G2 figure: flow loss by t on training vs held-out human demos (from g2.json, written by the G2 aggregation)."""
import json, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
OUT = "/mnt/nvme/duhoekim/logs/action_diff/analysis/"
g = json.load(open(OUT + "g2.json"))
C = {"human (seed 42)": ("#f47230", "-"), "human (seed 7)": ("#f47230", ":"), "human_dequant": ("#d28e05", "--"), "agent (control)": ("#257de0", "-")}
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#bbbbbb",
                     "axes.titleweight": "bold", "axes.titlesize": 12, "axes.titlelocation": "left", "figure.dpi": 150})
fig, axs = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw=dict(wspace=0.28))
ax = axs[0]
for nm in ["human (seed 42)", "agent (control)"]:
    d = g[nm]; t = [float(x) for x in d["t"]]; c, _ = C[nm]
    ax.plot(t, d["train"], color=c, lw=2, marker="o", ms=4, label=f"{nm}: training demos (n={d['n'][0]})")
    ax.plot(t, d["held"], color=c, lw=2, marker="s", ms=4, ls="--", label=f"{nm}: held-out demos (n={d['n'][1]})")
ax.set_yscale("log"); ax.set_xlim(1, 0); ax.set_xlabel("noise level t  (→ data)"); ax.set_ylabel("flow-matching loss")
ax.set_title("(a) Loss on human demos: seen vs unseen"); ax.legend(frameon=False, fontsize=8.5, loc="center left")
ax = axs[1]
for nm, (c, ls) in C.items():
    d = g[nm]; t = [float(x) for x in d["t"]]; r = np.exp(d["gap"]); lo = np.exp(np.array(d["gap"]) - d["se"]); hi = np.exp(np.array(d["gap"]) + d["se"])
    ax.plot(t, r, color=c, ls=ls, lw=2, marker="o", ms=4, label=nm); ax.fill_between(t, lo, hi, color=c, alpha=0.12, lw=0)
ax.axhline(1, color="#9c9c9c", lw=0.8); ax.set_xlim(1, 0); ax.set_ylim(0, 7)
ax.set_xlabel("noise level t  (→ data)"); ax.set_ylabel("held-out / training loss (geo-mean, ±2 SE)")
ax.set_title("(b) Generalization gap"); ax.legend(frameon=False, fontsize=9, loc="upper left")
fig.savefig(OUT + "fig5_g2_heldout.png", bbox_inches="tight", facecolor="white")
