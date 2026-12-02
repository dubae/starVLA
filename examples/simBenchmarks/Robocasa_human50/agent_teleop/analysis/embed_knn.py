"""A (conditional spread) and G (per-demo consistency) with a neutral image encoder.

Every 5th frame of every demo: SigLIP features (vision tower of SmolVLM2-500M, not fine-tuned on either
source, mean-pooled per camera, 3 cameras) + proprio state (eef pose rel. to base, gripper qpos).
Within a task, each frame is matched to its k nearest frames of *other* demos (same scenes are shared
across demos only through the task, so neighbours are "similar situations" in other scenes).

  R    = E_i[ mean_nb |Y_i - Y_nb|^2 ] / E_{i,j}[ |Y_i - Y_j|^2 ]   (Y = 50x7 arm+gripper chunk)
         ~ unexplained fraction of the chunk variance given the observation (0 = deterministic, 1 = no info)
  R_lp = same with low-passed chunks (5-step moving average): what remains without jitter
  per-demo score = mean R_i over the demo's frames (DemInf-style consistency proxy; high = odd demo)

    python -m examples.simBenchmarks.Robocasa_human50.agent_teleop.analysis.embed_knn [--sources human agent retimed]
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import av
import numpy as np
import pandas as pd
import torch

from examples.simBenchmarks.Robocasa_human50.human50_tasks import AGENT_POC_TASKS, HUMAN50_TASKS

REPO = Path(__file__).resolve().parents[5]
DS = REPO / "playground/Datasets"
SOURCES = {"human": "robocasa_human50_matched", "agent": "robocasa_agent50", "retimed": "robocasa_agent50_retimed"}
OUT = Path("/mnt/nvme/duhoekim/logs/robocasa_agent/analysis")
CAMS = ["robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand"]
STRIDE, H, K = 5, 50, 10


def load_encoder():
    from transformers import AutoModelForImageTextToText

    p = glob.glob("/mnt/nvme/duhoekim/hf_home/hub/models--HuggingFaceTB--SmolVLM2-500M-Video-Instruct/snapshots/*/")[0]
    m = AutoModelForImageTextToText.from_pretrained(p, torch_dtype=torch.bfloat16)
    return m.model.vision_model.cuda().eval()


def frames(path, keep):
    out = []
    with av.open(str(path)) as c:
        for i, f in enumerate(c.decode(video=0)):
            if i in keep:
                out.append(f.to_ndarray(format="rgb24"))
    return np.stack(out)


@torch.no_grad()
def encode(enc, imgs):
    feats = []
    for s in range(0, len(imgs), 64):
        x = torch.from_numpy(imgs[s:s + 64]).cuda().permute(0, 3, 1, 2).float() / 255.0
        x = torch.nn.functional.interpolate(x, size=(512, 512), mode="bilinear", align_corners=False)
        x = (x - 0.5) / 0.5
        h = enc(pixel_values=x.to(torch.bfloat16)).last_hidden_state
        feats.append(h.float().mean(1).cpu().numpy())
    return np.concatenate(feats)


def extract(enc, src, task):
    root = DS / SOURCES[src] / HUMAN50_TASKS[task][0] / "lerobot"
    rec = dict(feat=[], state=[], chunk=[], demo=[], frame=[], prog=[])
    for p in sorted((root / "data").glob("chunk-*/episode_*.parquet")):
        ep = int(p.stem.split("_")[1])
        df = pd.read_parquet(p, columns=["action", "observation.state"])
        a = np.stack(df["action"].to_numpy())[:, :7].astype(np.float32)
        st = np.stack(df["observation.state"].to_numpy())[:, 7:16].astype(np.float32)
        n = len(a)
        keep = list(range(0, n, STRIDE))
        pad = np.concatenate([a, np.repeat(a[-1:], H - 1, 0)])
        f = [encode(enc, frames(root / f"videos/{p.parent.name}/observation.images.{c}/episode_{ep:06d}.mp4", set(keep)))
             for c in CAMS]
        rec["feat"].append(np.concatenate(f, 1).astype(np.float16))
        rec["state"].append(st[keep])
        rec["chunk"].append(np.stack([pad[t:t + H] for t in keep]))
        rec["demo"] += [ep] * len(keep)
        rec["frame"] += keep
        rec["prog"] += [t / n for t in keep]
    return {k: (np.concatenate(v) if k in ("feat", "state", "chunk") else np.asarray(v)) for k, v in rec.items()}


def lowpass(Y, w=5):
    k = np.ones(w) / w
    return np.apply_along_axis(lambda s: np.convolve(np.pad(s, (w // 2, w // 2), mode="edge"), k, "valid"), 1, Y)


def knn_metrics(d, rng):
    F = d["feat"].astype(np.float32)
    F = F - F.mean(0)
    U, S, _ = np.linalg.svd(F, full_matrices=False)
    Fi = U[:, :32] * S[:32]
    Fi = Fi / np.sqrt((Fi ** 2).sum(1).mean())
    St = (d["state"] - d["state"].mean(0)) / (d["state"].std(0) + 1e-6)
    St = St / np.sqrt((St ** 2).sum(1).mean())
    X = np.concatenate([Fi, St], 1)
    n = len(X)
    Y = d["chunk"].reshape(n, -1)
    Ylp = lowpass(d["chunk"]).reshape(n, -1)
    Xt = torch.from_numpy(X).cuda()
    dist = torch.cdist(Xt, Xt)
    demo = torch.from_numpy(d["demo"]).cuda()
    dist[demo[:, None] == demo[None, :]] = float("inf")
    nb = dist.topk(K, largest=False).indices.cpu().numpy()
    res = {}
    for name, Z in (("R", Y), ("R_lp", Ylp)):
        cond = ((Z[:, None, :] - Z[nb]) ** 2).sum(-1).mean(1)
        i, j = rng.integers(0, n, 20000), rng.integers(0, n, 20000)
        ok = d["demo"][i] != d["demo"][j]
        marg = ((Z[i[ok]] - Z[j[ok]]) ** 2).sum(-1).mean()
        res[name] = cond / marg
    # neighbour sanity: progress gap to neighbours (small = neighbours are the same phase)
    res["nb_prog_gap"] = np.abs(d["prog"][:, None] - d["prog"][nb]).mean(1)
    idle = np.abs(d["chunk"][:, 0, :6]).max(1) < 0.05
    return res, idle


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", nargs="+", default=list(SOURCES))
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    enc = load_encoder()
    rng = np.random.default_rng(0)
    summary = {}
    for src in a.sources:
        summary[src] = {}
        for t in AGENT_POC_TASKS:
            cache = OUT / f"emb_{src}_{t}.npz"
            if cache.exists():
                d = dict(np.load(cache))
            else:
                d = extract(enc, src, t)
                np.savez_compressed(cache, **d)
            m, idle = knn_metrics(d, rng)
            demo_score = {int(e): float(m["R"][d["demo"] == e].mean()) for e in np.unique(d["demo"])}
            summary[src][t] = dict(R=float(m["R"].mean()), R_lp=float(m["R_lp"].mean()),
                                   R_idle_start=float(m["R"][idle].mean()) if idle.any() else None,
                                   R_moving_start=float(m["R"][~idle].mean()),
                                   nb_prog_gap=float(m["nb_prog_gap"].mean()), n_frames=int(len(idle)),
                                   demo_score=demo_score,
                                   demo_score_cv=float(np.std(list(demo_score.values())) / np.mean(list(demo_score.values()))))
            s = summary[src][t]
            print(f"{src:8s} {t:18s} R {s['R']:.3f} R_lp {s['R_lp']:.3f} nb_prog_gap {s['nb_prog_gap']:.3f} "
                  f"demo_cv {s['demo_score_cv']:.3f}", flush=True)
    (OUT / "embed_knn.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
