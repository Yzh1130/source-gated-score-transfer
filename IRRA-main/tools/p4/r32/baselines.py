"""CPU inference on a fixed gallery. Scores and affinities are label-free."""
from tools.p4.r32.guard import allowed
import numpy as np

WALK = [(k, lam, tau) for k in (50, 75, 100) for lam in (0., .3, .5, .7, .9, .95) for tau in (.05, .1, .2)]
BRIDGE = [.1, .3, .5, .7, .9, .95, 1.]
GRIDS = {"GSRW": WALK, "GSRWir": WALK, "QE+GSRW": WALK, "MBSOS": BRIDGE, "MBSOS-cal": BRIDGE, "MBSOSir-cal": BRIDGE}
CUT = {"QE+M-k10": 10, "QE+M-k50": 50}
QE = ("QE+GP-same", "QE+GSRW", *CUT)
MIX = {"MR20": (98000, .2, 0), "MR80": (99000, .8, 0), "BD10": (100000, .4, .1),
       "BD20": (101000, .4, .2), "BD30": (102000, .4, .3)}


def mixture(name, n, seed):
    offset, p, q = MIX[name]
    u = np.random.default_rng(seed + offset).random(n)
    return np.where(u < p, "rgb_missing", np.where(u < p+q, "ir_missing", "clean"))


def solve_walk(y, sim, lam, tau):
    if len(y) < 2:
        return np.zeros_like(y)
    z = sim / tau
    np.fill_diagonal(z, -np.inf)
    w = np.exp(z - z.max(1, keepdims=True))
    w /= w.sum(1, keepdims=True)
    span = np.ptp(y)
    scaled = (y - y.min()) / span if span >= 1e-12 else np.zeros_like(y)
    return (1-lam)*np.linalg.solve(np.eye(len(y))-lam*w, scaled)


def walk(p, sim, cfg, order):
    k, lam, tau = cfg
    result = p.copy()
    for i, row in enumerate(order):
        ix = row[:k]
        result[i, ix] = 2.0 + solve_walk(p[i, ix], sim[np.ix_(ix, ix)], lam, tau)
    return result


def distance(sim):
    d = np.asarray(sim, dtype=np.float32) * np.float32(-2)
    d += 2
    return np.sqrt(np.maximum(d, 0, out=d), out=d)


def bridge(qg, gg, av, lam, limit=0, block=32):
    d = distance(qg)
    edges = distance(gg)
    np.fill_diagonal(edges, 0)
    edges[av[:, None] == av[None, :]] *= np.float32(lam)
    # Retain the direct edge also in the limited search.
    result = d.copy()
    for start in range(0, len(d), block):
        for i in range(start, min(start+block, len(d))):
            row = d[i]
            ids = np.argsort(row, kind="stable")[:limit] if limit else None
            count = len(ids) if limit else len(row)
            for j in range(0, count, block):
                ix = ids[j:j+block] if limit else slice(j, j+block)
                np.minimum(result[i], (row[ix, None]+edges[ix]).min(0), out=result[i])
    return -result


def infer(name, g, cfg, p, ir_affinity, order_rows, limit):
    if name in ("GSRWir", "MBSOSir-cal"):
        sim = ir_affinity(g)
    else:
        if "_joint32" not in g:
            g["_joint32"] = g["E"] @ g["E"].T
        sim = g["_joint32"]
    if name.startswith("MBSOS"):
        return bridge(g["S"], sim, g["av"], cfg, limit)
    key = "_rank32_qe" if name.startswith("QE+") else "_rank32"
    if key not in g:
        g[key] = order_rows(p, g["P"])
    return walk(p, sim, cfg, g[key])


def truncate(cf, gate, ka, k, softmax):
    mask = np.ones_like(cf, dtype=bool)
    if k < cf.shape[1]:
        mask.fill(False)
        idx = np.argsort(-cf, axis=1, kind="stable")[:, :k]
        np.put_along_axis(mask, idx, True, axis=1)
    return gate * softmax(ka*cf, mask)


def calibrate(build, q, items, pos, score, fit):
    fitted = {}
    for a, state in enumerate(("clean", "rgb_missing", "ir_missing")):
        gallery = build(q, items, np.full(len(items), state))
        fitted[a] = fit(score(gallery).astype(float).ravel(), pos.ravel().astype(float))
    return fitted
