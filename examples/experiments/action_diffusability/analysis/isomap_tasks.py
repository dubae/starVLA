"""Non-linear 2-D / 3-D view of the 50-step arm-action chunks of one task, human vs agent (same 50 scenes per task).

Isomap (k-NN graph in the 300-D chunk space + edges between consecutive chunks of the same demo -> graph geodesics ->
classical MDS), chunks every 5 steps of every demo. The k-NN graph alone falls apart for agent data (tight clusters of
near-identical segments across demos, far-apart strands elsewhere); its component count is reported as knn_components.
each source in its own min-max normalized space (as the model sees it). Also the Isomap residual variance
1 - corr(geodesic distance, embedding distance)^2 for embedding dimension 1..12, per task: how much of the
(non-linear) layout m dimensions capture.

    python examples/experiments/action_diffusability/analysis/isomap_tasks.py
"""
import glob, json
import numpy as np, pyarrow.parquet as pq
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, shortest_path
from scipy.spatial.distance import cdist

DS = "/mnt/nvme/duhoekim/wt_robocasa_agent/playground/Datasets/"
OUT = "/mnt/nvme/duhoekim/logs/action_diff/analysis/"
H, STRIDE, K, MMAX = 50, 5, 10, 12
SRC = {"human": "robocasa_human50_matched", "agent": "robocasa_agent50"}


def load(name):
    E = {}
    for f in sorted(glob.glob(DS + name + "/**/data/chunk-*/episode_*.parquet", recursive=True)):
        task = f.split("/lerobot/")[0].split("/")[-2]
        E.setdefault(task, []).append(np.stack(pq.read_table(f, columns=["action"]).column("action").to_pylist()).astype(np.float64)[:, :6])
    return E


def isomap(X, ep):
    D = cdist(X, X)
    nn = np.argsort(D, 1)[:, 1:K + 1]
    r = np.repeat(np.arange(len(X)), K)
    G = csr_matrix((D[r, nn.ravel()], (r, nn.ravel())), shape=D.shape)
    G = G.maximum(G.T)
    ncomp_knn = connected_components(G, directed=False)[0]
    i = np.flatnonzero(ep[1:] == ep[:-1])  # consecutive chunks of one demo
    T = csr_matrix((np.maximum(D[i, i + 1], 1e-9), (i, i + 1)), shape=D.shape)
    G = G.maximum(T).maximum(T.T)
    _, lab = connected_components(G, directed=False)
    keep = lab == np.bincount(lab).argmax()
    Gd = shortest_path(G[keep][:, keep], method="D", directed=False)
    n = len(Gd); J = np.eye(n) - 1 / n
    B = -0.5 * J @ (Gd ** 2) @ J
    w, V = np.linalg.eigh(B); w, V = w[::-1][:MMAX], V[:, ::-1][:, :MMAX]
    Y = V * np.sqrt(np.clip(w, 0, None))
    iu = np.triu_indices(n, 1); g = Gd[iu]
    rv = [float(1 - np.corrcoef(g, cdist(Y[:, :m], Y[:, :m])[iu])[0, 1] ** 2) for m in range(1, MMAX + 1)]
    return Y[:, :3], keep, rv, int(ncomp_knn)


res = {}
for src, name in SRC.items():
    E = load(name)
    F = np.concatenate([e for es in E.values() for e in es]); lo, hi = F.min(0), F.max(0)
    norm = lambda a: 2 * (a - lo) / np.maximum(hi - lo, 1e-8) - 1
    for task, es in sorted(E.items()):
        X, ep, prog = [], [], []
        for i, e in enumerate(es):
            for s in range(0, len(e) - H + 1, STRIDE):
                X.append(norm(e[s:s + H]).ravel()); ep.append(i); prog.append(s / max(len(e) - H, 1))
        X, ep, prog = np.stack(X), np.array(ep), np.array(prog)
        Y, keep, rv, nc = isomap(X, ep)
        res.setdefault(task, {})[src] = dict(Y=Y.tolist(), ep=ep[keep].tolist(), prog=prog[keep].tolist(),
                                             n=int(len(X)), kept=int(keep.sum()), resid_var=rv, knn_components=nc)
        print(f"{src:5s} {task:22s} n={len(X):5d} kept={keep.sum():5d} knn_comp={nc:4d} resid var m=1..4,8,12: "
              + " ".join(f"{rv[m - 1]:.3f}" for m in (1, 2, 3, 4, 8, 12)), flush=True)
json.dump(res, open(OUT + "isomap_tasks.json", "w"))
