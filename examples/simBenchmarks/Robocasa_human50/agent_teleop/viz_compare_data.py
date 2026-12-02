"""Data files for the human-vs-agent comparison view of the "RoboCasa Human-50 action space" page.

Reads the Human-50 HDF5s (50_demos) and the agent HDF5s (same demo ids) of the PoC tasks and writes,
next to the page's existing files:

    cmp_meta.json        per-source summary stats, joint PCA, per-task table
    cmp_positions.json   [x, y, z, src, cat, task]  eef position (base frame, m), sampled
    cmp_events.json      [x, y, z, type, src, cat, task]  gripper close(1)/open(0) events, all
    cmp_pca.json         [pc1, pc2, pc3, src, cat, task]  joint PCA of the standardized 7-D arm+gripper action
    cmp_act.json         [dx, dy, dz, src, cat, task]
    cmp_rot.json         [drx, dry, drz, src, cat, task]
    scene_<Task>.json    the page's scene file with an "agent" entry (path, events, steps) per demo

src: 0 = human, 1 = agent. `task` indexes the page's meta.json task list, `cat` its category list.

    python -m examples.simBenchmarks.Robocasa_human50.agent_teleop.viz_compare_data --page-dir <dir with meta.json and scene_*.json> --out <dir>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

from examples.simBenchmarks.Robocasa_human50.agent_teleop import scene as S
from examples.simBenchmarks.Robocasa_human50.human50_tasks import AGENT_POC_TASKS, HDF5_FILENAME, HUMAN50_TASKS

N_SAMPLE = 12000  # per source


def cat_of(t):
    return 0 if t.startswith("PnP") else 1 if "Door" in t else 2 if "Drawer" in t else 3 if "Sink" in t else 4 if "Stove" in t else 5 if "Coffee" in t else 6


def load(path, demos):
    out = {}
    with h5py.File(path, "r") as f:
        for d in demos:
            g = f["data"][d]
            out[d] = (g["actions"][:, :7].astype(np.float64), g["obs/robot0_base_to_eef_pos"][:].astype(np.float64))
    return out


def events(a, p):
    g = np.sign(a[:, 6]); g[g == 0] = -1
    idx = np.where(np.diff(g) != 0)[0] + 1
    return [[*np.round(p[i], 4).tolist(), int(g[i] > 0)] for i in idx]


def rng3(x):
    return {k: {"min": round(float(x[:, i].min()), 3), "p1": round(float(np.percentile(x[:, i], 1)), 3),
                "p99": round(float(np.percentile(x[:, i], 99)), 3), "max": round(float(x[:, i].max()), 3)} for i, k in enumerate("xyz")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--page-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((a.page_dir / "meta.json").read_text())
    tidx = {t: i for i, t in enumerate(meta["tasks"])}
    data = {0: {}, 1: {}}
    for t in AGENT_POC_TASKS:
        demos = S.human_demos(t)
        data[0][t] = load(S.human_hdf5(t), demos)
        data[1][t] = load(S.AGENT_RAW / HUMAN50_TASKS[t][0] / HDF5_FILENAME, demos)

    rows = {k: [] for k in ("pos", "act", "rot", "ev")}
    allA = {0: [], 1: []}
    per_task, stats = {}, {}
    for src in (0, 1):
        A, P, E = [], [], []
        for t in AGENT_POC_TASKS:
            c, ti = cat_of(t), tidx[t]
            for d, (act, pos) in data[src][t].items():
                lab = np.tile([src, c, ti], (len(act), 1))
                A.append(np.hstack([act, lab])); P.append(np.hstack([pos, lab]))
                E += [e[:4] + [src, c, ti] for e in events(act, pos)]
        A, P = np.vstack(A), np.vstack(P)
        allA[src] = A
        arm = A[:, :6]
        ec = np.array([e[:3] for e in E if e[3] == 1]); eo = np.array([e[:3] for e in E if e[3] == 0])
        stats[src] = {
            "n_frames": int(len(A)), "n_episodes": int(sum(len(v) for v in data[src].values())),
            "n_close": int(len(ec)), "n_open": int(len(eo)),
            "pos_range": rng3(P[:, :3]), "act_range": rng3(arm[:, :3]), "rot_range": rng3(arm[:, 3:6]),
            "event_range": {"close": rng3(ec) if len(ec) else None, "open": rng3(eo) if len(eo) else None},
            "act_std": [round(float(v), 4) for v in A[:, :7].std(0)],
            "zero_frac": round(float((np.abs(arm[:, :3]).max(1) == 0).mean()), 4),
            "axis_zero": [round(float((arm[:, i] == 0).mean()), 4) for i in range(6)],
            "axis_sat": [round(float((np.abs(arm[:, i]) >= 0.999).mean()), 4) for i in range(6)],
        }
        rows["ev"] += E
        r = np.random.default_rng(src)
        pick = r.choice(len(A), size=min(N_SAMPLE, len(A)), replace=False)
        lab = A[pick, 7:10].astype(int).tolist()
        rows["pos"] += [[*np.round(P[i, :3], 4).tolist(), *l] for i, l in zip(pick, lab)]
        rows["act"] += [[*np.round(A[i, 0:3], 4).tolist(), *l] for i, l in zip(pick, lab)]
        rows["rot"] += [[*np.round(A[i, 3:6], 4).tolist(), *l] for i, l in zip(pick, lab)]
        stats[src]["_pick"] = pick

    # joint PCA on the pooled standardized 7-D actions
    X = np.vstack([allA[0][:, :7], allA[1][:, :7]])
    mu, sd = X.mean(0), X.std(0) + 1e-8
    Z = (X - mu) / sd
    w, V = np.linalg.eigh(np.cov(Z.T))
    order = np.argsort(w)[::-1]; w, V = w[order], V[:, order]
    for k in range(3):  # sign convention: largest |loading| positive
        if V[np.argmax(np.abs(V[:, k])), k] < 0:
            V[:, k] *= -1
    pca_rows = []
    for src in (0, 1):
        A = allA[src]; pick = stats[src].pop("_pick")
        pc = ((A[pick, :7] - mu) / sd) @ V[:, :3]
        pca_rows += [[*np.round(pc[j], 4).tolist(), *A[i, 7:10].astype(int).tolist()] for j, i in enumerate(pick)]

    # per-task comparison table
    for t in AGENT_POC_TASKS:
        per_task[t] = {}
        for src in (0, 1):
            L, smooth, path, nev, sat = [], [], [], [], []
            for act, pos in data[src][t].values():
                L.append(len(act))
                smooth.append(float(np.abs(np.diff(act[:, :6], axis=0)).mean()) if len(act) > 1 else 0.0)
                path.append(float(np.linalg.norm(np.diff(pos, axis=0), axis=1).sum()))
                nev.append(len(events(act, pos)))
                sat.append(float((np.abs(act[:, :6]) >= 0.999).any(1).mean()))
            per_task[t]["human" if src == 0 else "agent"] = {
                "len_mean": round(float(np.mean(L)), 1), "len_std": round(float(np.std(L)), 1),
                "smooth": round(float(np.mean(smooth)), 4), "path_m": round(float(np.mean(path)), 3),
                "grip_events": round(float(np.mean(nev)), 2), "sat_frac": round(float(np.mean(sat)), 4)}

    cmp_meta = {"tasks": AGENT_POC_TASKS, "task_index": [tidx[t] for t in AGENT_POC_TASKS], "n_sample": N_SAMPLE,
                "sources": ["사람 텔레옵", "에이전트 텔레옵"], "human": stats[0], "agent": stats[1],
                "pca_var": [round(float(v), 4) for v in (w / w.sum())],
                "pca_loadings": [[round(float(v), 3) for v in V[:, k]] for k in range(3)],
                "dims": ["dx", "dy", "dz", "drx", "dry", "drz", "gripper"], "per_task": per_task}
    (a.out / "cmp_meta.json").write_text(json.dumps(cmp_meta, ensure_ascii=False, indent=1))
    for name, r in (("cmp_positions", rows["pos"]), ("cmp_events", rows["ev"]), ("cmp_pca", pca_rows),
                    ("cmp_act", rows["act"]), ("cmp_rot", rows["rot"])):
        (a.out / f"{name}.json").write_text(json.dumps(r, separators=(",", ":")))

    # scene files: agent path/events for the same demos
    for t in AGENT_POC_TASKS:
        sc = json.loads((a.page_dir / f"scene_{t}.json").read_text())
        for d in sc["demos"]:
            act, pos = data[1][t][d["demo"]]
            d["agent"] = {"path": np.round(pos[::2], 3).tolist(), "events": events(act, pos), "steps": int(len(act))}
            d["human_steps"] = int(len(data[0][t][d["demo"]][0]))
        (a.out / f"scene_{t}.json").write_text(json.dumps(sc, ensure_ascii=False, separators=(",", ":")))
    print("wrote", sorted(p.name for p in a.out.iterdir()))
    print("frames human/agent", stats[0]["n_frames"], stats[1]["n_frames"], "pca var", cmp_meta["pca_var"][:3])


if __name__ == "__main__":
    main()
