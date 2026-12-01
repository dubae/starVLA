"""Human-teleop data from the flow-matching point of view: H1-H5 (see analysis README in the report).

Inputs (all under /mnt/nvme/duhoekim/logs/robocasa_agent/analysis unless noted):
  data_stats.json, embed_knn.json, emb_<src>_<task>.npz, probe_*.jsonl, samples_human_smolvla_30k_on_human.npz,
  human rollout logs  playground/Checkpoints/human_smolvla_30k/final_model/pytorch_model.eval/robocasa_human50_osmesa_traj/traj/
Output: human_report.json + figures fig_*.png in the same directory.

    python -m examples.simBenchmarks.Robocasa_human50.agent_teleop.analysis.human_report [--parts h1 h2 ...]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from examples.simBenchmarks.Robocasa_human50.human50_tasks import AGENT_POC_TASKS as TASKS, HUMAN50_TASKS

REPO = Path(__file__).resolve().parents[5]
DS = REPO / "playground/Datasets"
CK = REPO / "playground/Checkpoints"
A = Path("/mnt/nvme/duhoekim/logs/robocasa_agent/analysis")
SRC = {"human": "robocasa_human50_matched", "agent": "robocasa_agent50", "retimed": "robocasa_agent50_retimed"}
IDLE, H = 0.05, 50
CAT = {"kitchen_doors": "Doors", "kitchen_drawer": "Drawers", "kitchen_sink": "Sink", "kitchen_stove": "Stove",
       "kitchen_coffee": "Coffee", "kitchen_microwave": "Microwave"}
TCAT = {t: CAT[HUMAN50_TASKS[t][0].split("/")[2]] for t in TASKS}


def success(run):
    d = CK / run / "final_model/pytorch_model.eval/robocasa_human50_osmesa"
    return {t: json.loads((d / f"{t}.json").read_text())["success_rate"] for t in TASKS}


def load_demos(src, task):
    root = DS / SRC[src] / HUMAN50_TASKS[task][0] / "lerobot/data"
    out = {}
    for p in sorted(root.glob("chunk-*/episode_*.parquet")):
        df = pd.read_parquet(p, columns=["action", "observation.state"])
        out[int(p.stem.split("_")[1])] = (np.stack(df["action"].to_numpy()).astype(np.float64),
                                          np.stack(df["observation.state"].to_numpy()).astype(np.float64))
    return out


def runs(mask):
    m = np.concatenate([[0], mask.astype(int), [0]])
    d = np.diff(m)
    s, e = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    return list(zip(s, e - s))


# ---------------------------------------------------------------- H1 style heterogeneity
def demo_features(a, st):
    arm = a[:, :6]
    mag = np.abs(arm).max(1)
    mv = mag >= IDLE
    rr = [(s, l) for s, l in runs(~mv) if l >= 3]
    eef = st[:, 7:10]
    path = np.linalg.norm(np.diff(eef, axis=0), axis=1).sum()
    disp = np.linalg.norm(eef[-1] - eef[0])
    x = arm - arm.mean(0)
    p = np.abs(np.fft.rfft(x, axis=0)) ** 2
    f = np.fft.rfftfreq(len(x), 1 / 20.0)
    return dict(
        duration=len(a),
        speed=float(np.abs(arm[mv]).mean()) if mv.any() else 0.0,
        peak=float(np.percentile(mag, 95)),
        pauses=sum(1 for s, l in rr if s > 0 and s + l < len(a)),
        pause_frac=float(1 - mv.mean()),
        start_delay=rr[0][1] if rr and rr[0][0] == 0 else 0,
        active_axes=float((arm[mv] != 0).sum(1).mean()) if mv.any() else 0.0,
        hf_share=float(p[f > 2].sum() / max(p[1:].sum(), 1e-12)),
        path_ratio=float(path / max(disp, 1e-6)),
        grip_switches=int((np.diff(np.sign(a[:, 6])) != 0).sum()),
    )


def h1():
    from scipy.cluster.vq import kmeans2
    from scipy.spatial.distance import cdist

    def silhouette_score(Z, lab):
        D = cdist(Z, Z)
        s = []
        for i in range(len(Z)):
            same = lab == lab[i]
            if same.sum() <= 1:
                s.append(0.0)
                continue
            a = D[i, same].sum() / (same.sum() - 1)
            b = min(D[i, lab == c].mean() for c in np.unique(lab) if c != lab[i])
            s.append((b - a) / max(a, b))
        return float(np.mean(s))

    def kmeans_best(Z, k):
        best = None
        for seed in range(10):
            c, lab = kmeans2(Z, k, minit="++", seed=seed)
            inertia = ((Z - c[lab]) ** 2).sum()
            if len(np.unique(lab)) == k and (best is None or inertia < best[0]):
                best = (inertia, lab)
        return best[1]

    emb = json.loads((A / "embed_knn.json").read_text())
    res, rows = {}, []
    for t in TASKS:
        demos = load_demos("human", t)
        F = pd.DataFrame({e: demo_features(*v) for e, v in demos.items()}).T
        score = emb["human"][t]["demo_score"]
        F["consistency_R"] = [score.get(str(e), np.nan) for e in F.index]
        Z = (F.drop(columns=["consistency_R"]) - F.drop(columns=["consistency_R"]).mean()) / (F.drop(columns=["consistency_R"]).std() + 1e-9)
        Z = Z.fillna(0).values
        sil = {k: silhouette_score(Z, kmeans_best(Z, k)) for k in (2, 3, 4)}
        cv = (F.std() / F.mean().abs().clip(lower=1e-9)).to_dict()
        rho = {c: float(spearmanr(F[c], F["consistency_R"], nan_policy="omit").correlation)
               for c in F.columns if c != "consistency_R"}
        top = F.sort_values("consistency_R", ascending=False).head(3)
        res[t] = dict(cv=cv, silhouette=sil, rho_with_inconsistency=rho,
                      duration_ratio_p90_p10=float(np.percentile(F.duration, 90) / np.percentile(F.duration, 10)),
                      speed_ratio_p90_p10=float(np.percentile(F.speed, 90) / max(np.percentile(F.speed, 10), 1e-9)),
                      worst_demos=[dict(demo=int(i), **{k: float(v) for k, v in r.items()}) for i, r in top.iterrows()])
        Fz = F.copy()
        Fz["task"] = t
        rows.append(Fz)
    allF = pd.concat(rows)
    # pooled within-task rank correlation with the inconsistency score
    allF_r = allF.groupby("task").rank(pct=True)
    pooled = {c: float(spearmanr(allF_r[c], allF_r["consistency_R"], nan_policy="omit").correlation)
              for c in allF_r.columns if c != "consistency_R"}
    allF.to_csv(A / "h1_demo_features.csv")
    return dict(per_task=res, pooled_rank_rho_with_inconsistency=pooled)


# ---------------------------------------------------------------- H2 deadzone, H3 timing, H4 SNR (dense samples)
def chunk_category(g):
    """g: [H, 7] recorded chunk (normalized ~ raw for arm)."""
    mag = np.abs(g[:, :6]).max(1)
    idle = mag < IDLE
    grip_sw = (np.diff(np.sign(g[:, 6])) != 0).any()
    if grip_sw:
        return "gripper_switch"
    if idle[:5].all() and (~idle[5:]).sum() >= 10:
        return "onset"
    rr = [(s, l) for s, l in runs(idle) if l >= 5]
    if rr and (~idle).sum() >= 10:
        return "pause_in_chunk"
    if idle.mean() > 0.8:
        return "idle"
    return "steady_move"


def h234():
    d = np.load(A / "samples_human_smolvla_30k_on_human_dense.npz")
    st = json.loads((CK / "human_smolvla_30k/dataset_statistics.json").read_text())
    st = next(iter(st.values()))["action"]
    lo, hi = np.array(st["min"][:7], np.float32), np.array(st["max"][:7], np.float32)
    raw = lambda x: (x + 1) / 2 * (hi - lo) + lo  # min-max -> env units (exact zero of the teleop deadzone = 0)
    X = raw(d["samples"].astype(np.float32))  # [N, S, H, 7]
    G = raw(d["gt"].astype(np.float32))  # [N, H, 7]
    G[np.abs(G) < 1e-4] = 0.0  # float round-off of the recorded zeros
    N = len(G)
    # --- H2: deadzone reproduction (arm dims)
    gz = G[:, :, :6] == 0
    xs = np.abs(X[:, :, :, :6])
    h2 = dict(
        data_exact_zero_frac_per_axis=gz.mean((0, 1)).tolist(),
        sample_absmax_lt_0p005_frac_per_axis=(xs < 0.005).mean((0, 1, 2)).tolist(),
        sample_abs_where_gt_zero_median=float(np.median(xs.transpose(1, 0, 2, 3)[:, gz])),
        sample_abs_where_gt_zero_p90=float(np.percentile(xs.transpose(1, 0, 2, 3)[:, gz], 90)),
        sample_abs_where_gt_nonzero_median=float(np.median(xs.transpose(1, 0, 2, 3)[:, ~gz])),
    )
    # signed bias along a chunk where the recorded axis is zero for the whole chunk: integrated drift
    whole = gz.all(1)[:, :3]  # [N, 3] position axes recorded as exactly 0 for the whole chunk
    m = X[:, :, :, :3].mean(2)  # mean command over the chunk per sample [N, S, 3]
    drift = np.abs(m.transpose(1, 0, 2)[:, whole]) * H * 0.05 * 100  # cm commanded over one 50-step chunk (0.05 m/unit)
    h2["idle_axis_chunks"] = int(whole.sum())
    h2["drift_cm_per_chunk_on_zero_axes_median"] = float(np.median(drift))
    h2["drift_cm_per_chunk_on_zero_axes_p90"] = float(np.percentile(drift, 90))
    # histogram of |x| near zero for data vs samples (for the figure)
    bins = np.concatenate([[0], np.logspace(-4, 0, 41)])
    h2["hist_bins"] = bins.tolist()
    h2["hist_data"] = np.histogram(np.abs(G[:, :, :6]), bins=bins)[0].tolist()
    h2["hist_samples"] = np.histogram(xs[:, :4], bins=bins)[0].tolist()
    # --- H3: by chunk category
    cats = np.array([chunk_category(g) for g in G])
    Xa, Ga = X[..., :6], G[..., :6]
    err = np.sqrt(((Xa - Ga[:, None]) ** 2).mean((2, 3)))  # [N, S] arm only
    err_mean = err.mean(1)
    err_of_mean = np.sqrt(((Xa.mean(1) - Ga) ** 2).mean((1, 2)))
    spread = np.sqrt(Xa.var(1).mean((1, 2)))
    gm = np.sqrt((Ga ** 2).mean((1, 2)))
    gsw = np.sign(X[..., 6]) != np.sign(G[:, None, :, 6])  # gripper sign disagreement per step [N, S, H]
    grip_err = gsw.mean((1, 2))
    h3 = {}
    for c in np.unique(cats):
        k = cats == c
        h3[c] = dict(n=int(k.sum()), err_mean=float(err_mean[k].mean()), err_of_mean=float(err_of_mean[k].mean()),
                     spread=float(spread[k].mean()), gt_rms=float(gm[k].mean()),
                     rel_err=float((err_of_mean[k] / np.maximum(gm[k], 1e-3)).mean()),
                     grip_sign_err=float(grip_err[k].mean()))
    # onset timing: when does each sample start moving vs the recording
    on = cats == "onset"
    if on.any():
        def onset_idx(c):
            mv = np.abs(c[..., :6]).max(-1) >= IDLE
            return np.where(mv.any(-1), mv.argmax(-1), H)
        gi = onset_idx(G[on])
        si = onset_idx(X[on].reshape(-1, H, 7)).reshape(on.sum(), -1)
        h3["onset_timing"] = dict(gt_onset_mean=float(gi.mean()), sample_onset_mean=float(si.mean()),
                                  sample_onset_std_within_frame=float(si.std(1).mean()),
                                  abs_err_vs_gt=float(np.abs(si - gi[:, None]).mean()),
                                  samples_never_moving=float((si == H).mean()))
        # mean magnitude profile (ramp vs step)
        h3["onset_profile_gt"] = np.abs(G[on][:, :, :6]).max(-1).mean(0).tolist()
        h3["onset_profile_samples"] = np.abs(X[on][:, :, :, :6]).max(-1).mean((0, 1)).tolist()
    # --- H4: relative error vs command magnitude
    bins_m = [0, 0.05, 0.1, 0.2, 0.4, 1.01]
    am = np.abs(G[:, :, :6]).mean((1, 2))
    h4 = []
    for lo, hi in zip(bins_m[:-1], bins_m[1:]):
        k = (am >= lo) & (am < hi)
        if k.sum() >= 5:
            h4.append(dict(lo=lo, hi=hi, n=int(k.sum()), err_of_mean=float(err_of_mean[k].mean()),
                           rel_err=float((err_of_mean[k] / np.maximum(gm[k], 1e-3)).mean())))
    # per-task summary of the dense probe
    pt = {}
    for t in TASKS:
        k = d["task"] == t
        pt[t] = dict(err_mean=float(err_mean[k].mean()), spread=float(spread[k].mean()),
                     cat_share={c: float((cats[k] == c).mean()) for c in np.unique(cats)})
    return dict(h2=h2, h3=h3, h4=h4, per_task=pt)


# ---------------------------------------------------------------- probe summaries (NFE / straightness / loss vs t)
def probes():
    out = {}
    for name, f in (("human", "probe_human_smolvla_30k_on_human_main.jsonl"), ("agent", "probe_agent_smolvla_30k_on_agent.jsonl"),
                    ("retimed", "probe_retimed_smolvla_30k_on_retimed.jsonl"), ("mix", "probe_mix_smolvla_30k_on_mix.jsonl")):
        p = A / f
        if not p.exists():
            continue
        R = [json.loads(l) for l in open(p)]
        groups = {name: R} if name != "mix" else {f"mix@{s}": [r for r in R if r.get("part") == s] for s in ("human", "agent")}
        for g, rs in groups.items():
            if not rs:
                continue
            o = {}
            for n in (1, 2, 5, 10, 50):
                for k in ("err_mean", "err_best", "err_of_mean", "spread", "disc"):
                    o[f"{k}_{n}"] = float(np.mean([r[f"{k}_{n}"] for r in rs]))
            o["straightness_err"] = float(np.mean([r["straightness_err"] for r in rs]))
            o["loss_t"] = {t: float(np.mean([r["loss_t"][t] for r in rs])) for t in rs[0]["loss_t"]}
            o["per_task"] = {t: dict(err_mean_10=float(np.mean([r["err_mean_10"] for r in rs if r["task"] == t])),
                                     spread_10=float(np.mean([r["spread_10"] for r in rs if r["task"] == t])),
                                     disc_10=float(np.mean([r["disc_10"] for r in rs if r["task"] == t])),
                                     straight=float(np.mean([r["straightness_err"] for r in rs if r["task"] == t])),
                                     loss_t95=float(np.mean([r["loss_t"]["0.95"] for r in rs if r["task"] == t])))
                             for t in TASKS if any(r["task"] == t for r in rs)}
            o["n_frames"] = len(rs)
            out[g] = o
    return out


# ---------------------------------------------------------------- H5 rollouts
def h5(sub="robocasa_human50_osmesa_traj", save=True):
    d = CK / "human_smolvla_30k/final_model/pytorch_model.eval" / sub / "traj"
    rows = []
    for p in sorted(d.glob("*.npz")):
        z = np.load(p)
        a, x, q = z["action"], z["eef_pos"], z["new_chunk"]
        task = p.stem.rsplit("_ep", 1)[0]
        arm = a[:, :6]
        mag = np.abs(arm).max(1)
        idle = mag < IDLE
        rr = runs(idle)
        bnd = np.flatnonzero(np.diff(q) != 0) + 1  # first step of each new chunk
        da = np.abs(np.diff(arm, axis=0)).max(1)
        inside = np.setdiff1d(np.arange(1, len(a)), bnd)
        last = x[-150:] if len(x) > 150 else x
        rows.append(dict(
            task=task, ep=int(p.stem.rsplit("_ep", 1)[1]), success=bool(z["success"]), steps=len(a),
            idle_frac=float(idle.mean()), longest_idle=int(max([l for _, l in rr], default=0)),
            boundary_jump=float(da[bnd - 1].mean()) if len(bnd) else np.nan, inner_jump=float(da[inside - 1].mean()),
            last150_disp_cm=float(np.linalg.norm(last[-1] - last[0]) * 100),
            last150_path_cm=float(np.linalg.norm(np.diff(last, axis=0), axis=1).sum() * 100),
            small_nonzero_frac=float(((np.abs(arm) > 0) & (np.abs(arm) < 0.02)).mean()),
            sign_flip=float(((np.sign(arm[1:]) != np.sign(arm[:-1])) & (np.abs(arm[1:]) > IDLE) & (np.abs(arm[:-1]) > IDLE)).mean()),
        ))
    if not rows:
        return {}
    df = pd.DataFrame(rows)
    if save:
        df.to_csv(A / "h5_rollouts.csv", index=False)

    def mode(r):
        if r.success:
            return "success"
        if r.last150_path_cm < 3:
            return "stall"  # parked: almost no motion in the last 150 steps
        if r.last150_disp_cm < 0.25 * r.last150_path_cm:
            return "dither"  # moving but going back and forth
        return "wander"  # moving with net displacement but never succeeding
    df["mode"] = df.apply(mode, axis=1)
    out = dict(
        n=len(df), success_rate=float(df.success.mean()),
        by_outcome=df.groupby("success")[["idle_frac", "longest_idle", "boundary_jump", "inner_jump", "last150_path_cm",
                                          "small_nonzero_frac", "sign_flip", "steps"]].mean().to_dict(),
        failure_modes=df[~df.success]["mode"].value_counts().to_dict(),
        failure_modes_by_task={t: g["mode"].value_counts().to_dict() for t, g in df[~df.success].groupby("task")},
        boundary_to_inner_jump=float(df.boundary_jump.mean() / df.inner_jump.mean()),
        per_task_sr=df.groupby("task").success.mean().to_dict(),
    )
    return out


def ablations():
    base = CK / "human_smolvla_30k/final_model/pytorch_model.eval"
    out = {}
    for name, sub in [("baseline", "robocasa_human50_osmesa"), ("baseline (logged rerun)", "robocasa_human50_osmesa_traj")] + \
            [(p.name.replace("robocasa_human50_osmesa_abl_", ""), p.name) for p in sorted(base.glob("robocasa_human50_osmesa_abl_*"))]:
        sr = {t: json.loads((base / sub / f"{t}.json").read_text())["success_rate"] for t in TASKS if (base / sub / f"{t}.json").exists()}
        if len(sr) < len(TASKS):
            continue
        o = dict(avg=float(np.mean(list(sr.values()))), per_task=sr)
        if (base / sub / "traj").exists():
            r = h5(sub, save=False)
            o.update(boundary_jump=r["by_outcome"]["boundary_jump"], inner_jump=r["by_outcome"]["inner_jump"],
                     idle_frac=r["by_outcome"]["idle_frac"], small_nonzero=r["by_outcome"]["small_nonzero_frac"],
                     failure_modes=r["failure_modes"], boundary_to_inner=r["boundary_to_inner_jump"])
        out[name] = o
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", nargs="+", default=["h1", "h234", "probes", "h5"])
    a = ap.parse_args()
    p = A / "human_report.json"
    rep = json.loads(p.read_text()) if p.exists() else {}
    rep["success"] = {k: success(f"{k}_smolvla_30k") for k in ("human", "agent", "mix", "retimed")
                      if (CK / f"{k}_smolvla_30k/final_model/pytorch_model.eval/robocasa_human50_osmesa/{TASKS[-1]}.json").exists()}
    for part in a.parts:
        try:
            rep[part] = globals()[part]()
            print(f"[{part}] ok", flush=True)
        except FileNotFoundError as e:
            print(f"[{part}] skipped: {e}", flush=True)
    p.write_text(json.dumps(rep, indent=1, default=float))
    print("wrote", p)


if __name__ == "__main__":
    main()
