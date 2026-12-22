"""Synthetic online timings. Each blocked matrix has at most block gallery rows."""
from pathlib import Path
import time
import tracemalloc
import numpy as np
from sklearn.linear_model import LogisticRegression
from tools.p4.r19.r19_judge import extract_function

SOURCE = Path(__file__).resolve().parents[1]/"transfer/r31_eval.py"
norm = extract_function(SOURCE, "l2n", {"np": np})
lda = extract_function(SOURCE, "lda_map", {"np": np, "l2n": norm})
softmax = extract_function(SOURCE, "softmax_rows", {"np": np})


def timed(fn):
    fn()
    times = []
    result = None
    for _ in range(5):
        result = None
        start = time.perf_counter()
        result = fn()
        times.append(1000*(time.perf_counter()-start))
    result = None
    tracemalloc.start()
    try:
        result = fn()
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    return result, dict(median_ms=float(np.median(times)), peak_alloc_bytes=peak, repeats=5)


def blocks(n, size):
    for i in range(0, n, size):
        yield slice(i, min(n, i+size))


def association(u, k, block):
    half = len(u)//2
    if not k:
        if len(u) > 10000:
            raise ValueError("Dense association outside timing range")
        cf = u[:half] @ u[half:].T
        return None, softmax(20*cf, np.ones_like(cf, bool))
    k = min(half, k)
    ids = np.empty((half, k), int)
    weights = np.empty((half, k))
    for s in blocks(half, block):
        cf = u[s] @ u[half:].T
        ids[s] = np.argpartition(-cf, k-1, axis=1)[:, :k]
        values = np.take_along_axis(cf, ids[s], 1)
        weights[s] = softmax(20*values, np.ones_like(values, bool))
    return ids, weights


def features(u, block):
    # Only columns 0 and 5 of gallery_struct enter src2N.
    m = len(u)//2
    f, i = np.empty(m), np.empty(m)
    for s in blocks(m, block):
        row = u[s] @ u.T
        row[np.arange(len(row)), np.arange(s.start, s.stop)] = -9
        f[s] = row[:, m:].max(1)
        i[s] = row[:, :m].max(1)
    p = (m-1)/(len(u)-1)
    ctx = ((i >= f).mean()-p)/max(1-p, .05)
    return np.column_stack((f, f-i, np.full(m, ctx), np.full(m, p)))


def transfer(p, ids, weights, block):
    m = len(weights)
    out = p.copy()
    out[:, :m] *= 1-weights.sum(1)
    if ids is None:
        out[:, :m] += p[:, m:] @ weights.T
    else:
        for s in blocks(m, block):
            out[:, s] += np.einsum("qik,ik->qi", p[:, m+ids[s]], weights[s])
    return out


def front(t, rgb, ir, block):
    m = len(ir)//2
    e = norm(np.vstack((ir[:m], rgb[m:]+ir[m:])))
    q = norm(t)
    def posterior(x):
        return 1/(1+np.exp(-(10*x-3)))
    p = posterior(q @ e.T)
    dba = np.empty_like(e)
    for s in blocks(len(e), block):
        cos = e[s] @ e.T
        ids = np.argpartition(-cos, 2, axis=1)[:, :3]
        w = np.maximum(np.take_along_axis(cos, ids, 1), 0)**3
        dba[s] = norm(np.einsum("ik,ikd->id", w, e[ids]))
    ids = np.argpartition(-p, 4, axis=1)[:, :5]
    w = np.take_along_axis(p, ids, 1)**3
    w /= w.sum(1, keepdims=True)
    expanded = norm(q + .3*np.einsum("ik,ikd->id", w, dba[ids]))
    return posterior(expanded @ dba.T)


def measure(n, dim=512, queries=100, block=128):
    rng = np.random.default_rng(7)
    ir, rgb, t = (rng.standard_normal((count, dim)) for count in (n, n, queries))
    train = norm(rng.standard_normal((128, dim)))
    proj = lda(train, np.repeat(np.arange(32), 4))
    x = rng.standard_normal((128, 4))
    model = LogisticRegression().fit(x, rng.integers(0, 2, len(x)))
    cached = norm(ir)
    stats = {}
    u, stats["projection"] = timed(lambda: proj(cached))
    gate, stats["gate"] = timed(lambda: model.predict_proba((features(u, block)-x.mean(0))/x.std(0))[:, 1])
    p, stats["frontend"] = timed(lambda: front(t, rgb, ir, block))
    for k in ([0] if n <= 10000 else [])+[10, 50]:
        suffix = str(k) if k else "full"
        (ids, a), stats["association_"+suffix] = timed(lambda: association(u, k, block))
        weights = np.minimum(gate, .999999)[:, None]*a
        _, stats["transfer_"+suffix] = timed(lambda: transfer(p, ids, weights, block))
        del a, weights
    return stats


def suite():
    return {str(n): measure(n) for n in (1000, 10000, 100000)}
