import json, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "/mnt/nvme/duhoekim/logs/action_diff/analysis/"
A = "/mnt/nvme/duhoekim/logs/robocasa_agent/analysis/"
g = json.load(open(OUT + "geom.json"))
HUM, AGT, GRY, AQU, YEL = "#f47230", "#257de0", "#9c9c9c", "#00b894", "#d28e05"
INK, INK2 = "#1a1a1a", "#666666"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#bbbbbb",
                     "xtick.color": INK2, "ytick.color": INK2, "axes.titleweight": "bold", "axes.titlesize": 12,
                     "axes.titlelocation": "left", "figure.dpi": 150})
S = [("robocasa_human50_matched", "human", HUM, "-"), ("robocasa_human50_lp5", "human LP5", AQU, "-"),
     ("robocasa_agent50", "agent", AGT, "-"), ("robocasa_agent50_hqdz", "agent hqdz (E1)", YEL, "--")]

fig = plt.figure(figsize=(16, 9.2))
gs = fig.add_gridspec(2, 3, hspace=0.55, wspace=0.42)

ax = fig.add_subplot(gs[0, 0]); bw = 0.2
for k, (d, lab, c, _) in enumerate([S[0], S[2], S[3]]):
    ax.bar(np.arange(7) + (k - 1) * bw, 100 * np.array(g[d]["active_axes_hist"]), bw - 0.02, color=c, label=lab)
ax.set_xticks(range(7)); ax.set_xlabel("number of arm axes moving in a frame (of 6)")
ax.set_ylabel("% of frames"); ax.set_title("(a) How many axes move at once"); ax.legend(frameon=False, fontsize=8.5, loc="upper left")
ax.text(0.02, 0.62, "all 6 axes moving: human 12%, agent 68%", transform=ax.transAxes, fontsize=9, color=INK)

ax = fig.add_subplot(gs[0, 1])
for d, lab, c, ls in S:
    p = np.array(g[d]["pca_spectrum"]); ax.plot(np.arange(1, len(p) + 1), 100 * np.cumsum(p), color=c, ls=ls, lw=1.8,
                                                label=f"{lab}: {g[d]['pca_n95']}")
ax.axhline(95, color=GRY, lw=0.6); ax.set_xlim(1, 60); ax.set_ylim(40, 100)
ax.set_xlabel("principal components of a 50-step chunk (300-D)"); ax.set_ylabel("cumulative variance %")
ax.set_title("(b) Global: PCA (legend: comps for 95%)"); ax.legend(frameon=False, fontsize=8.5, loc="lower right", bbox_to_anchor=(1.0, 0.02))

ax = fig.add_subplot(gs[0, 2])
e = np.linspace(-3, 1, 81); cen = (e[1:] + e[:-1]) / 2
for d, lab, c, ls in S:
    ax.plot(10 ** cen, 100 * np.array(g[d]["nn_dist_hist"]), color=c, ls=ls, lw=1.6,
            label=f"{lab}: median {g[d]['nn_dist_q'][2]:.2f}")
ax.set_xscale("log"); ax.set_xlabel("distance to nearest chunk of another demo\n(normalized units, 300-D)")
ax.set_ylabel("% of chunks per bin"); ax.set_title("(c) Coverage: nearest other demo")
ax.legend(frameon=False, fontsize=8.5, loc="upper left")

ax = fig.add_subplot(gs[1, 0])
names = [lab for _, lab, _, _ in S]; vals = [g[d]["twonn_dim"] for d, *_ in S]
ax.barh(range(4)[::-1], vals, color=[c for *_, c, _ in S], height=0.6)
for i, v in zip(range(4)[::-1], vals): ax.text(v + 0.3, i, f"{v:.1f}", va="center", fontsize=10, color=INK)
ax.set_yticks(range(4)[::-1], ["human", "human LP5", "agent", "agent hqdz"]); ax.set_xlabel("local intrinsic dimension (TwoNN, across demos)")
ax.set_title("(d) Local intrinsic dimension"); ax.set_xlim(0, 24)

ax = fig.add_subplot(gs[1, 1])
mets = [("boundary_frac_any", "axis clipped\nat ±1"), ("repeat_share", "step = previous\nstep (exact)"),
        ("pos_single_axis_share_of_moving", "position moves\non one axis")]
x = np.arange(len(mets)); bw = 0.2
for k, (d, lab, c, _) in enumerate(S):
    v = [np.mean(g[d][m]) for m, _ in mets]
    ax.bar(x + (k - 1.5) * bw, 100 * np.array(v), bw - 0.02, color=c, label=lab)
ax.set_xticks(x, [l for _, l in mets], fontsize=9); ax.set_ylabel("%"); ax.set_title("(e) Boundary / repeats / single-axis")
ax.legend(frameon=False, fontsize=8, loc="upper right")

ax = fig.add_subplot(gs[1, 2])
runs = [("human", "probe_human_smolvla_30k_on_human_main", HUM), ("human seed 7*", "probe_human_seed7_smolvla_30k_on_human_fast", HUM),
        ("human LP5*", "probe_human_lp5_smolvla_30k_on_human_lp5_fast", AQU), ("agent", "probe_agent_smolvla_30k_on_agent", AGT),
        ("agent retimed", "probe_retimed_smolvla_30k_on_retimed", AGT)]
st = []
for lab, f, c in runs:
    R = [json.loads(l) for l in open(A + f + ".jsonl")]
    v = np.array([r["straightness_err"] for r in R]); st.append((lab, v.mean(), 2 * v.std() / np.sqrt(len(v)), c))
for i, (lab, m, se, c) in enumerate(st[::-1]):
    ax.barh(i, m, xerr=se, color=c, height=0.6, capsize=2)
    ax.text(m + se + 0.0004, i, f"{m:.4f}", va="center", fontsize=9, color=INK)
ax.set_yticks(range(len(st)), [s[0] for s in st[::-1]]); ax.set_xlim(0, 0.018)
ax.set_xlabel("deviation from a straight path (NFE 50)\n* = smaller probe frame set")
ax.set_title("(f) Learned ODE path curvature")
fig.savefig(OUT + "fig3_geometry.png", bbox_inches="tight", facecolor="white")
for lab, m, se, c in st: print(lab, round(m, 4), round(se, 4))
