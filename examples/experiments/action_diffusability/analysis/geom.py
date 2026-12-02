"""Geometry of the arm-action distribution (frames and 50-step chunks), human vs agent (+ variants)."""
import glob, json, hashlib
import numpy as np, pyarrow.parquet as pq, torch

torch.set_num_threads(8)
DS = "/mnt/nvme/duhoekim/wt_robocasa_agent/playground/Datasets/"
OUT = "/mnt/nvme/duhoekim/logs/action_diff/analysis/"
HALF = np.array([1 / 280] * 3 + [1 / 700] * 3)  # half a human lattice step per axis
H_CH, STRIDE = 50, 10
rng = np.random.default_rng(0)


def load(name):
    return [np.stack(pq.read_table(f, columns=["action"]).column("action").to_pylist()).astype(np.float64)[:, :6]
            for f in sorted(glob.glob(DS + name + "/**/data/chunk-*/episode_*.parquet", recursive=True))]


def twonn(X, ep):
    """TwoNN intrinsic dimension (Facco et al. 2017) on distinct points; returns d and r1 sample."""
    X = torch.from_numpy(X).float(); ep = torch.from_numpy(ep)
    r1s, r2s = [], []
    for i in range(0, len(X), 2048):
        d = torch.cdist(X[i:i + 2048], X)
        d[d < 1e-9] = float("inf")  # exact duplicates
        d[ep[i:i + 2048, None] == ep[None]] = float("inf")  # same episode (shifted windows of one demo)
        v, _ = d.topk(2, largest=False)
        r1s.append(v[:, 0]); r2s.append(v[:, 1])
    r1, r2 = torch.cat(r1s).numpy(), torch.cat(r2s).numpy()
    ok = np.isfinite(r2) & (r1 > 0)
    mu = np.sort(r2[ok] / r1[ok])[: int(0.9 * ok.sum())]  # drop top 10% (Facco's discard)
    return float(len(mu) / np.log(mu).sum()), r1[ok]


res = {}
for name in ["robocasa_human50_matched", "robocasa_agent50", "robocasa_human50_lp5", "robocasa_agent50_hqdz", "robocasa_agent50_hq"]:
    E = load(name); F = np.concatenate(E)
    lo, hi = F.min(0), F.max(0)
    norm = lambda a: 2 * (a - lo) / np.maximum(hi - lo, 1e-8) - 1
    r = {}
    act = np.abs(F) >= HALF
    r["active_axes_hist"] = np.bincount(act.sum(1), minlength=7) / len(F)
    pos = F[:, :3]; mv = (np.abs(pos) >= HALF[:3]).any(1)
    r["pos_single_axis_share_of_moving"] = float(((np.abs(pos[mv]) >= HALF[:3]).sum(1) == 1).mean())
    r["pos_dominance"] = float((np.abs(pos[mv]).max(1) / np.linalg.norm(pos[mv], axis=1)).mean())  # 1 = along an axis; 1/sqrt3 = diagonal
    r["boundary_frac_pos"] = float((np.abs(pos) >= 0.9999).any(1).mean())
    r["boundary_frac_any"] = float((np.abs(F) >= 0.9999).any(1).mean())
    Fn = norm(F)
    z = (Fn - Fn.mean(0)) / Fn.std(0)
    r["kurtosis"] = (z ** 4).mean(0) - 3
    # temporal: share of steps identical to the previous one (per axis), mean run length of constant segments
    same = np.concatenate([(e[1:] == e[:-1]) for e in E]); r["repeat_share"] = same.mean(0)
    # chunks
    C = np.stack([norm(e[s:s + H_CH]) for e in E for s in range(0, len(e) - H_CH + 1, STRIDE)]).reshape(-1, H_CH * 6)
    EP = np.array([i for i, e in enumerate(E) for s in range(0, len(e) - H_CH + 1, STRIDE)])
    r["n_chunks"] = len(C)
    hs = [hashlib.md5(c.tobytes()).hexdigest() for c in C]
    _, inv, cnt = np.unique(hs, return_inverse=True, return_counts=True)
    r["dup_chunk_share"] = float((cnt[inv] > 1).mean())
    zero_val = norm(np.zeros(6))
    r["still_chunk_share"] = float(np.all(np.abs(C.reshape(-1, H_CH, 6) - zero_val) < 1e-9, axis=(1, 2)).mean())
    Cc = C - C.mean(0); ev = np.linalg.eigvalsh(np.cov(Cc.T))[::-1]; ev = np.clip(ev, 0, None); p = ev / ev.sum()
    r["pca_eff_rank"] = float(np.exp(-(p[p > 0] * np.log(p[p > 0])).sum()))
    r["pca_n95"] = int(np.searchsorted(np.cumsum(p), 0.95) + 1); r["pca_n99"] = int(np.searchsorted(np.cumsum(p), 0.99) + 1)
    r["pca_spectrum"] = p[:60]
    ix = rng.choice(len(C), min(20000, len(C)), replace=False)
    r["twonn_dim"], r1 = twonn(C[ix], EP[ix])
    r["nn_dist_q"] = np.quantile(r1, [0.05, 0.25, 0.5, 0.75]).tolist()
    r["nn_dist_hist"] = np.histogram(np.log10(r1), bins=np.linspace(-3, 1, 81))[0] / len(r1)
    res[name] = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in r.items()}
    print(name, {k: (np.round(v, 3).tolist() if isinstance(v, (list, np.ndarray)) and k not in ("pca_spectrum", "nn_dist_hist") else (round(v, 4) if isinstance(v, float) else v))
                 for k, v in r.items() if k not in ("pca_spectrum", "nn_dist_hist")}, flush=True)
json.dump(res, open(OUT + "geom.json", "w"))
