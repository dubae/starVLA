"""Geometry of the *noised* training inputs x_t = t * eps + (1 - t) * a (SmolVLA flow matching), human vs agent.

The model never sees clean chunks; it sees x_t and must output E[eps - a | x_t, obs]. Per noise level t:
  twonn       TwoNN dimension of {x_t} (one noise draw per chunk, other-demo neighbours only)
  posterior   the exact posterior over the training chunks p(a_j | x_t) ∝ exp(-|x_t - (1-t) a_j|^2 / 2t^2)
              (the denoiser that minimizes the training loss without observations), queried at x_t made from
              training chunk q:
    own_demo    posterior mass on q's own demo (1 = x_t still identifies the demo -> optimum = memorize)
    eff_demos   exp(entropy) of the posterior aggregated per demo (how many demos the optimum averages)
    err_in      |E[a|x_t] - a_q|^2 / D with all chunks (training-set optimum)
    err_loo     same with q's demo removed (what a perfectly generalizing denoiser gets on an unseen demo)
    ideal_g2    err_loo / err_in  (cf. the model's held-out / train loss ratio, G2)
  *_task      the same restricted to demos of q's task (closer to conditioning on the observation)
Chunks: 50 steps x 7 dims (arm 6 + gripper), per-dim min-max to [-1, 1] (the 5 constant dims cancel in the posterior).

    python examples/experiments/action_diffusability/analysis/noisy_geom.py
"""
import glob, json, os
import numpy as np, pyarrow.parquet as pq, torch

DS = "/mnt/nvme/duhoekim/wt_robocasa_agent/playground/Datasets/"
OUT = "/mnt/nvme/duhoekim/logs/action_diff/analysis/"
H, STRIDE, NQ = int(os.environ.get("H", 50)), 10, 2000
TS = [0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
TS_TWONN = [0.0, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8]
dev = "cuda" if torch.cuda.is_available() else "cpu"


def load(name):
    E, T = [], []
    for f in sorted(glob.glob(DS + name + "/**/data/chunk-*/episode_*.parquet", recursive=True)):
        E.append(np.stack(pq.read_table(f, columns=["action"]).column("action").to_pylist()).astype(np.float64)[:, :7])
        T.append(f.split("/lerobot/")[0].split("/")[-2])
    return E, T


def twonn(X, ep):
    r1s, r2s = [], []
    for i in range(0, len(X), 2048):
        d = torch.cdist(X[i:i + 2048], X)
        d[ep[i:i + 2048, None] == ep[None]] = float("inf")
        v, _ = d.topk(2, largest=False); r1s.append(v[:, 0]); r2s.append(v[:, 1])
    r1, r2 = torch.cat(r1s).cpu().numpy(), torch.cat(r2s).cpu().numpy()
    ok = np.isfinite(r2) & (r1 > 0)
    mu = np.sort(r2[ok] / r1[ok])[: int(0.9 * ok.sum())]
    return float(len(mu) / np.log(mu).sum())


def post_stats(logit, A, aq, ep, epq, mask):
    """logit [Q, N]; mask [Q, N] bool (allowed chunks). Returns per-query own-demo mass, eff demos, error."""
    lg = logit.masked_fill(~mask, -float("inf"))
    w = torch.softmax(lg, 1)
    own = (w * (ep[None] == epq[:, None])).sum(1)
    ndemo = int(ep.max()) + 1
    wd = torch.zeros(len(w), ndemo, device=w.device).index_add_(1, ep, w)
    ent = -(wd.clamp_min(1e-30).log() * wd).sum(1)
    err = ((w @ A - aq) ** 2).mean(1)
    return own, ent.exp(), err


res = {}
for name, src in [("robocasa_human50_matched", "human"), ("robocasa_agent50", "agent")]:
    E, TK = load(name)
    F = np.concatenate(E); lo, hi = F.min(0), F.max(0)
    norm = lambda a: 2 * (a - lo) / np.maximum(hi - lo, 1e-8) - 1
    C, EP, TASK = [], [], []
    tasks = sorted(set(TK))
    for i, e in enumerate(E):
        for s in range(0, len(e) - H + 1, STRIDE):
            C.append(norm(e[s:s + H]).ravel()); EP.append(i); TASK.append(tasks.index(TK[i]))
    A = torch.tensor(np.stack(C), dtype=torch.float32, device=dev)
    ep = torch.tensor(EP, device=dev); tk = torch.tensor(TASK, device=dev)
    N, D = A.shape
    g = torch.Generator(device="cpu").manual_seed(0)
    q = torch.randperm(N, generator=g)[:NQ].to(dev)
    aq, epq, tkq = A[q], ep[q], tk[q]
    eps = torch.randn(NQ, D, generator=g).to(dev)
    same_demo = ep[None] == epq[:, None]; same_task = tk[None] == tkq[:, None]
    r = {"n_chunks": N, "n_demos": len(E), "D": D, "t": TS, "post": {}, "twonn": {}}
    for t in TS:
        xt = t * eps + (1 - t) * aq
        logit = -torch.cdist(xt, (1 - t) * A) ** 2 / (2 * t * t)
        allm = torch.ones_like(same_demo)
        o_in, n_in, e_in = post_stats(logit, A, aq, ep, epq, allm)
        _, n_loo, e_loo = post_stats(logit, A, aq, ep, epq, ~same_demo)
        o_tk, n_tk, e_tk = post_stats(logit, A, aq, ep, epq, same_task)
        _, _, e_tkloo = post_stats(logit, A, aq, ep, epq, same_task & ~same_demo)
        m = lambda x: float(x.mean())
        r["post"][str(t)] = dict(own_demo=m(o_in), eff_demos=m(n_in), eff_demos_median=float(n_in.median()),
                                 err_in=m(e_in), err_loo=m(e_loo), ideal_g2=m(e_loo) / max(m(e_in), 1e-12),
                                 own_demo_task=m(o_tk), eff_demos_task=m(n_tk), err_in_task=m(e_tk),
                                 err_loo_task=m(e_tkloo), ideal_g2_task=m(e_tkloo) / max(m(e_tk), 1e-12))
        p = r["post"][str(t)]
        print(f"{src} t={t:<4} own {p['own_demo']:.3f} effdemos {p['eff_demos']:7.1f} | err in {p['err_in']:.4f} "
              f"loo {p['err_loo']:.4f} g2 {p['ideal_g2']:6.2f} | task: own {p['own_demo_task']:.3f} "
              f"eff {p['eff_demos_task']:5.1f} g2 {p['ideal_g2_task']:6.2f}", flush=True)
    ix = torch.randperm(N, generator=g)[:20000].to(dev)
    for t in TS_TWONN:
        X = t * torch.randn(len(ix), D, generator=g).to(dev) + (1 - t) * A[ix]
        r["twonn"][str(t)] = twonn(X, ep[ix])
    print(src, "twonn", {k: round(v, 1) for k, v in r["twonn"].items()}, flush=True)
    res[src] = r
json.dump(res, open(OUT + f"noisy_geom_H{H}.json", "w"))
