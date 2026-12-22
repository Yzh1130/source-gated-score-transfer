# -*- coding: utf-8 -*-
"""Paper 4, round-17 supplement (read-only): what fills the top-5 when R5 is lost, whether IR-only items are lifted by
same-identity complete items (donors), and B* R5/R10 on group B.

Reads only the saved outputs of round 17 (r17_const.py, frozen run 1028_104101):
  <r17_root>/s<seed>_f<fit>/r17_*_perq_ext.pkl     per query: top-10 items, their availability and positive flag (QE-DBA, QE+M, QE+Const)
  <r17_root>/s<seed>_f<fit>/r12_*_cells.csv         cell metrics (B* R5/R10)
  <r17_root>/s<seed>_f<fit>/r12_*_run_record.json   names and sha256 of the archives; only their identity label arrays are read
Computes no score and writes nothing except --out. Post-hoc descriptive statistics on group A; the readings are fixed before the run
(project doc of the round-17 supplement on the R5 losses) and printed mechanically at the end.

Definitions (group A mixtures, every fit and assignment seed; a "pair" is one query in one cell; X = QE+M or QE+Const):
  R5-loss pair     QE-DBA has a positive in its top-5 and X has none.
  new IR-only neg  an item in X's top-5 that is IR-only, not a positive, and not in QE-DBA's top-5.
  categories of R5-loss pairs (exclusive, in this order):
    (a1) some new IR-only negative has a COMPLETE item of its identity ranked above it in X's top-5 (donor type);
    (a2) otherwise, some new IR-only negative has an IR-only item of its identity above it (sibling type);
    (b)  new IR-only negatives exist, none has an item of its identity above it;   (c) no new IR-only negative.
  promoted vs passed over (all group-A pairs; QE-DBA ranks 6-10 as strata): an IR-only negative at QE-DBA rank 6-10 is promoted if it
    is in X's top-5, passed over otherwise; "match" = its identity has a complete negative in QE-DBA's top-5 (scores of complete items
    never change). Mantel-Haenszel risk ratio and difference of match, promoted versus passed over.
  5 highest negatives (descriptive): the first five non-positive items of the top-10 (rows with fewer than five are left out);
    distinct = number of identities among them, largest = size of the largest same-identity group; X minus QE-DBA per pair.
  95% intervals: identity-cluster bootstrap over query identities (--boot resamples, seed 7).
usage: python -B r17x_readout.py [--r17_root DIR] [--seeds 101 102 103] [--fits 7001 7002 7003] [--out JSON]
"""
import argparse, glob, hashlib, json, os, pickle, sys
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('--r17_root', default='/root/autodl-tmp/p4_r17_out/const')
ap.add_argument('--seeds', type=int, nargs='+', default=[101, 102, 103])
ap.add_argument('--fits', type=int, nargs='+', default=[7001, 7002, 7003])
ap.add_argument('--boot', type=int, default=4000)
ap.add_argument('--out', default=None)

A_GRP = ['M4', 'M6c', 'M1g', 'M4c60', 'M9']; B_GRP = ['M5e', 'M5f', 'M4id']
REF = 'QE-DBA'; XS = ('QE+M', 'QE+Const'); MAIN_X = 'QE+M'; CELL_METHODS = ('B*', 'QE-DBA', 'QE+M')
CATS = ('cat_a1', 'cat_a2', 'cat_b', 'cat_c')
CAT_NAMES = {'cat_a1': '(a1) complete same-identity item above', 'cat_a2': '(a2) only an IR-only same-identity item above',
             'cat_b': '(b) no same-identity item above', 'cat_c': '(c) no new IR-only negative'}
TRIL = np.tril(np.ones((5, 5), bool), -1)          # TRIL[t, u]: rank u is above rank t
PER_PAIR = ('pairs', 'loss') + CATS + ('loss_irpos_only', 'n_new', 'n_new_same', 'n_new_full', 'irneg_ref_loss', 'irneg_x_loss',
                                        'valid', 'dist_x', 'dist_ref', 'big_x', 'big_ref', 'ctx_x_den', 'ctx_x_num', 'ctx_x_full',
                                        'ctx_ref_den', 'ctx_ref_num', 'ctx_ref_full')


def P(*x): print(*x, flush=True)


def stop(msg): P('STOP: ' + msg); sys.exit(3)


def one(pattern):
    hits = sorted(glob.glob(pattern))
    if len(hits) != 1: stop(f'expected exactly one file for {pattern}, found {len(hits)}')
    return hits[0]


_SHA = {}
def sha256(path):
    if path not in _SHA:
        h = hashlib.sha256()
        with open(path, 'rb') as fh:
            for b in iter(lambda: fh.read(1 << 20), b''): h.update(b)
        _SHA[path] = h.hexdigest()
    return _SHA[path]


def item_identities(run_record, verify=True):
    """item index (development items first, then held-out items) -> raw identity, built as r17_const.py does in test mode"""
    ar = run_record['args']
    if not ar.get('test_npz'): stop('run record without test_npz (not a test-mode run)')
    pd_, pt_ = os.path.join(ar['feats'], ar['base'] + '.npz'), ar['test_npz']
    if verify:
        for p_ in (pd_, pt_):
            want = run_record.get('inputs', {}).get(os.path.basename(p_))
            if want is None or sha256(p_) != want: stop(f'archive {p_} differs from the one recorded by the run (or is not recorded)')
    zd = np.load(pd_); zt = np.load(pt_)
    off = int(max(zd['clean/txt_pids'].max(), zd['clean/img_pids'].max())) + 1
    tp = np.concatenate([zd['clean/txt_pids'], zt['clean/txt_pids'] + off])
    gp = np.concatenate([zd['clean/img_pids'], zt['clean/img_pids'] + off])
    qr = np.concatenate([zd['clean/query_raw_pids'], zt['clean/query_raw_pids']])
    t2r = dict(zip(tp.tolist(), qr.tolist()))
    return np.array([t2r[p] for p in gp.tolist()]), len(zd['clean/img_pids'])


def first5neg(ids, pos):
    """identities of the first five non-positive items of each top-10 row: (distinct count, largest group, row valid)"""
    neg = pos == 0
    ok = neg.sum(1) >= 5
    v = np.take_along_axis(ids, np.argsort(~neg, axis=1, kind='stable')[:, :5], 1)
    s = np.sort(v, 1)
    return 1 + (s[:, 1:] != s[:, :-1]).sum(1), (v[:, :, None] == v[:, None, :]).sum(2).max(1), ok


def pair_stats(ref, x, ids_ref, ids_x):
    """per query of one cell; ref/x hold top10, top10_av, top10_pos, R5; ids_* are the identities of the top-10 items.
    Returns per-pair values (PER_PAIR) and the promoted/passed-over table cc (n x 20: rank stratum k = 0..4, then
    [promoted, promoted & match, passed over, passed over & match])."""
    loss = (ref['R5'] == 1) & (x['R5'] == 0)
    t5x, t5r = x['top10'][:, :5], ref['top10'][:, :5]
    av5, pos5, id5 = x['top10_av'][:, :5], x['top10_pos'][:, :5], ids_x[:, :5]
    in_ref = (t5x[:, :, None] == t5r[:, None, :]).any(2)
    irneg = (av5 == 1) & (pos5 == 0)
    new = irneg & ~in_ref
    eq = id5[:, :, None] == id5[:, None, :]
    above = (eq & TRIL[None]).any(2)
    above_full = (eq & TRIL[None] & (av5[:, None, :] == 0)).any(2)
    a1 = (new & above_full).any(1); a_any = (new & above).any(1); has_new = new.any(1)
    avr, posr, idr = ref['top10_av'][:, :5], ref['top10_pos'][:, :5], ids_ref[:, :5]
    irneg_r = (avr == 1) & (posr == 0)
    eqr = idr[:, :, None] == idr[:, None, :]
    above_r = (eqr & TRIL[None]).any(2); above_r_full = (eqr & TRIL[None] & (avr[:, None, :] == 0)).any(2)
    irpos_only = ~((posr == 1) & (avr == 0)).any(1)          # every positive in QE-DBA's top-5 is IR-only
    dx, gx, okx = first5neg(ids_x, x['top10_pos']); dr, gr, okr = first5neg(ids_ref, ref['top10_pos'])
    valid = loss & okx & okr
    # promoted versus passed over: IR-only negatives at QE-DBA ranks 6-10
    cand = (ref['top10_av'][:, 5:] == 1) & (ref['top10_pos'][:, 5:] == 0)
    prom = (ref['top10'][:, 5:, None] == t5x[:, None, :]).any(2)
    anchor = (avr == 0) & (posr == 0)
    match = ((ids_ref[:, 5:, None] == idr[:, None, :]) & anchor[:, None, :]).any(2)
    cc = np.stack([cand & prom, cand & prom & match, cand & ~prom, cand & ~prom & match], 2).reshape(len(loss), 20).astype(np.float64)
    f = lambda b: b.astype(np.float64)
    st = dict(pairs=np.ones(len(loss)), loss=f(loss), cat_a1=f(loss & a1), cat_a2=f(loss & ~a1 & a_any), cat_b=f(loss & has_new & ~a_any),
              cat_c=f(loss & ~has_new), loss_irpos_only=f(loss & irpos_only), n_new=f(new.sum(1) * loss),
              n_new_same=f((new & above).sum(1) * loss), n_new_full=f((new & above_full).sum(1) * loss),
              irneg_ref_loss=f(irneg_r.sum(1) * loss), irneg_x_loss=f(irneg.sum(1) * loss),
              valid=f(valid), dist_x=f(dx * valid), dist_ref=f(dr * valid), big_x=f(gx * valid), big_ref=f(gr * valid),
              ctx_x_den=f(irneg.sum(1)), ctx_x_num=f((irneg & above).sum(1)), ctx_x_full=f((irneg & above_full).sum(1)),
              ctx_ref_den=f(irneg_r.sum(1)), ctx_ref_num=f((irneg_r & above_r).sum(1)), ctx_ref_full=f((irneg_r & above_r_full).sum(1)))
    return st, cc


def mh(T):
    """T: (..., 5, 4) counts per stratum [promoted, promoted & match, passed over, passed over & match] -> Mantel-Haenszel
    (risk ratio, risk difference) of match, promoted versus passed over; strata without both groups carry no weight"""
    pc, pm, oc, om = T[..., 0], T[..., 1], T[..., 2], T[..., 3]
    n = pc + oc; ok = (pc > 0) & (oc > 0); nn = np.where(ok, n, 1.0)
    rr_num = np.where(ok, pm * oc / nn, 0.0).sum(-1); rr_den = np.where(ok, om * pc / nn, 0.0).sum(-1)
    rd_num = np.where(ok, (pm * oc - om * pc) / nn, 0.0).sum(-1); rd_den = np.where(ok, pc * oc / nn, 0.0).sum(-1)
    with np.errstate(divide='ignore', invalid='ignore'):
        rr = np.where(rr_den > 0, rr_num / np.where(rr_den > 0, rr_den, 1.0), np.where(rr_num > 0, np.inf, np.nan))
        rd = np.where(rd_den > 0, rd_num / np.where(rd_den > 0, rd_den, 1.0), np.nan)
    return rr, rd


def check_record(r, ids, n_dev_items, what):
    for k in ('q', 'qid', 'R5', 'top10', 'top10_av', 'top10_pos'):
        if k not in r: stop(f'{what}: record has no {k}')
    n = len(r['q'])
    if r['top10'].shape != (n, 10) or r['top10_av'].shape != (n, 10) or r['top10_pos'].shape != (n, 10): stop(f'{what}: top-10 shape')
    if (r['top10'] < n_dev_items).any() or (r['top10'] >= len(ids)).any(): stop(f'{what}: top-10 item outside the held-out archive')
    if not np.array_equal(ids[r['top10']] == np.asarray(r['qid'])[:, None], r['top10_pos'] == 1): stop(f'{what}: identities disagree with positive flags')
    if not np.array_equal(r['R5'] == 1, (r['top10_pos'][:, :5] == 1).any(1)): stop(f'{what}: R5 flag disagrees with the top-5')


def pct(b):
    """2.5 and 97.5 percentiles of the finite bootstrap values (infinite values count as very large); NaN if none"""
    b = np.where(np.isposinf(b), 1e12, b); b = b[np.isfinite(b)]
    return [float('nan')] * 2 if b.size == 0 else [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def ratio_ci(num, den, W):
    """point = sum(num) / sum(den); interval from the identity resample counts W (boot x identities); NaN if sum(den) = 0"""
    d = den.sum()
    if d == 0: return [float('nan')] * 3
    bd = W @ den; bn = W @ num; ok = bd > 0
    return [float(num.sum() / d)] + pct(bn[ok] / bd[ok])


def mh_ci(C, W):
    """C: identities x 20 promoted/passed-over counts -> point and interval of the MH risk ratio and risk difference"""
    rr, rd = mh(C.sum(0).reshape(5, 4)); Tb = (W @ C).reshape(-1, 5, 4); rrb, rdb = mh(Tb)
    return [float(rr)] + pct(rrb), [float(rd)] + pct(rdb)


def fmt(v, pct_=False, sign=False):
    p, lo, hi = v
    if np.isnan(p): return 'n/a'
    if np.isinf(p): return 'inf'
    k = 100.0 if pct_ else 1.0
    s = '%+.2f' if sign else '%.2f'
    return f'{s % (p * k)}{"%" if pct_ else ""} [{s % (lo * k)}, {s % (hi * k)}]'


def reading_categories(sh):
    """W1. sh: {seed: shares of (a1, a2, b, c)}; rule fixed before the run"""
    if any(np.isnan(v).any() for v in sh.values()): return 'NOT ESTIMABLE'
    for i, c in enumerate(CATS):
        if all(v[i] > 0.5 for v in sh.values()): return f'MAJORITY {CAT_NAMES[c]}'
    tops = set()
    for v in sh.values():
        m = max(v)
        if sum(1 for x in v if x == m) > 1: return 'INCONSISTENT ACROSS SEEDS (report shares only)'
        tops.add(int(np.argmax(v)))
    if len(tops) == 1: return f'MOST COMMON, NOT A MAJORITY {CAT_NAMES[CATS[tops.pop()]]}'
    return 'INCONSISTENT ACROSS SEEDS (report shares only)'


def reading_donor(rr):
    """W2. rr: {seed: (point, lo, hi)} of the MH risk ratio; rule fixed before the run"""
    if any(np.isnan(v[0]) or np.isnan(v[1]) for v in rr.values()): return 'NOT ESTIMABLE'
    if all(v[1] > 1 and v[0] >= 2 for v in rr.values()): return 'DONOR-DEPENDENT (every interval above 1 and every ratio at least 2)'
    if all(v[2] < 1 for v in rr.values()): return 'REVERSED (every interval below 1)'
    return 'NO CONSISTENT DEPENDENCE'


def verdict(w1, w2):
    major_a1 = w1 == f'MAJORITY {CAT_NAMES["cat_a1"]}'; donor = w2.startswith('DONOR-DEPENDENT')
    if w1 == 'NOT ESTIMABLE' or w2 == 'NOT ESTIMABLE': return 'NOT ESTIMABLE'
    if donor and major_a1: return 'SUPPORTED: lifting by same-identity complete items is present and accounts for most R5 losses'
    if donor: return 'PARTLY SUPPORTED: lifting by same-identity complete items is present but accounts for only part of the R5 losses'
    if major_a1: return 'CONFLICTING: most R5-loss pairs are of type (a1), but promotion does not depend on a same-identity complete item'
    if w1 == f'MAJORITY {CAT_NAMES["cat_b"]}': return 'NOT SUPPORTED: most crowding IR-only negatives have no item of their identity above them'
    if w1 == f'MAJORITY {CAT_NAMES["cat_c"]}': return 'NOT SUPPORTED: most R5 losses have no new IR-only negative in the top-5'
    return 'NOT SUPPORTED'


def main():
    a = ap.parse_args()
    sha = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()
    REPORT = dict(script_sha256=sha, args=vars(a), seeds={})
    P(f'r17x_readout.py sha256 {sha}')
    P(f'r17_root {a.r17_root}; seeds {a.seeds}; fits {a.fits}; group A {A_GRP}; reference {REF}; methods {list(XS)} (verdict on {MAIN_X})')
    cells_all = {}
    for s in a.seeds:
        acc = {X: {k: None for k in PER_PAIR} for X in XS}; cca = {X: None for X in XS}; ccl = {X: None for X in XS}
        uq = None; nchk = 0; cells_s = []
        for fit in a.fits:
            d = os.path.join(a.r17_root, f's{s}_f{fit}')
            if not os.path.isdir(d): stop(f'missing directory {d}')
            pre = one(os.path.join(d, 'r12_*_summary.csv'))[:-len('summary.csv')]
            rec = json.load(open(pre + 'run_record.json'))
            ids, n_dev = item_identities(rec)
            c = pd.read_csv(pre + 'cells.csv'); cells_s.append(c[c['evalset'].astype(str) == 'test'])
            pq = pickle.load(open(one(os.path.join(d, 'r17_*_perq_ext.pkl')), 'rb')); R = pq['records']
            missing = sorted(set(A_GRP) - set(pq['meta']['mixes']))
            if missing: stop(f'{d}: group A mixtures missing: {missing}')
            for mx in A_GRP:
                for asd in [int(v) for v in pq['meta']['assign_seeds']]:
                    kr = (fit, 'test', mx, asd, REF)
                    if kr not in R: stop(f'{d}: no record {kr}')
                    rr = R[kr]; check_record(rr, ids, n_dev, str(kr)); nchk += 1
                    ids_r = ids[rr['top10']]
                    if uq is None: uq = np.unique(rr['qid'])
                    qi = np.searchsorted(uq, rr['qid'])
                    if (qi >= len(uq)).any() or not np.array_equal(uq[np.minimum(qi, len(uq) - 1)], rr['qid']): stop(f'{kr}: query identities differ between cells')
                    for X in XS:
                        kx = (fit, 'test', mx, asd, X)
                        if kx not in R: stop(f'{d}: no record {kx}')
                        rx = R[kx]; check_record(rx, ids, n_dev, str(kx)); nchk += 1
                        if not np.array_equal(rx['q'], rr['q']): stop(f'{kx}: query order differs from {REF}')
                        st, cc = pair_stats(rr, rx, ids_r, ids[rx['top10']])
                        for k in PER_PAIR:
                            b = np.bincount(qi, weights=st[k], minlength=len(uq))
                            acc[X][k] = b if acc[X][k] is None else acc[X][k] + b
                        ca = np.stack([np.bincount(qi, weights=cc[:, j], minlength=len(uq)) for j in range(20)], 1)
                        cl = np.stack([np.bincount(qi, weights=cc[:, j] * st['loss'], minlength=len(uq)) for j in range(20)], 1)
                        cca[X] = ca if cca[X] is None else cca[X] + ca; ccl[X] = cl if ccl[X] is None else ccl[X] + cl
            del pq, R
        cells_all[s] = pd.concat(cells_s)
        U = len(uq); Rix = np.random.default_rng(7).integers(0, U, (a.boot, U))
        W = np.bincount((Rix + np.arange(a.boot)[:, None] * U).ravel(), minlength=a.boot * U).reshape(a.boot, U).astype(np.float64)
        out = {}
        for X in XS:
            A = acc[X]; o = {}
            o['pairs'] = int(A['pairs'].sum()); o['loss_pairs'] = int(A['loss'].sum()); o['loss_share'] = ratio_ci(A['loss'], A['pairs'], W)
            for k in CATS: o[k] = ratio_ci(A[k], A['loss'], W)
            o['loss_irpos_only'] = ratio_ci(A['loss_irpos_only'], A['loss'], W)
            o['new_per_loss_pair'] = ratio_ci(A['n_new'], A['loss'], W)
            o['irneg_top5_on_loss'] = [ratio_ci(A['irneg_ref_loss'], A['loss'], W)[0], ratio_ci(A['irneg_x_loss'], A['loss'], W)[0]]
            o['new_same'] = ratio_ci(A['n_new_same'], A['n_new'], W); o['new_same_full'] = ratio_ci(A['n_new_full'], A['n_new'], W)
            o['n_new_items'] = int(A['n_new'].sum()); o['valid'] = int(A['valid'].sum())
            o['dist_x'] = ratio_ci(A['dist_x'], A['valid'], W)[0]; o['dist_ref'] = ratio_ci(A['dist_ref'], A['valid'], W)[0]
            o['dist_diff'] = ratio_ci(A['dist_x'] - A['dist_ref'], A['valid'], W)
            o['big_x'] = ratio_ci(A['big_x'], A['valid'], W)[0]; o['big_ref'] = ratio_ci(A['big_ref'], A['valid'], W)[0]
            o['big_diff'] = ratio_ci(A['big_x'] - A['big_ref'], A['valid'], W)
            o['ctx_x'] = ratio_ci(A['ctx_x_num'], A['ctx_x_den'], W); o['ctx_ref'] = ratio_ci(A['ctx_ref_num'], A['ctx_ref_den'], W)
            o['ctx_x_full'] = ratio_ci(A['ctx_x_full'], A['ctx_x_den'], W); o['ctx_ref_full'] = ratio_ci(A['ctx_ref_full'], A['ctx_ref_den'], W)
            for tag, C in (('all', cca[X]), ('loss', ccl[X])):
                T = C.sum(0).reshape(5, 4)
                o[f'cc_{tag}'] = dict(promoted=int(T[:, 0].sum()), passed=int(T[:, 2].sum()),
                                      share_promoted=ratio_ci(C[:, 1::4].sum(1), C[:, 0::4].sum(1), W),
                                      share_passed=ratio_ci(C[:, 3::4].sum(1), C[:, 2::4].sum(1), W))
                o[f'cc_{tag}']['rr'], o[f'cc_{tag}']['rd'] = mh_ci(C, W)
            out[X] = o
        REPORT['seeds'][s] = dict(records_checked=nchk, identities=int(U), methods=out)
        P(f'\n[seed s{s}] records checked {nchk} (archives match the run records; identities, positive and R5 flags consistent); query identities {U}')
        for X in XS:
            o = out[X]; ca, cl = o['cc_all'], o['cc_loss']
            P(f'  {X:8s} pairs {o["pairs"]}  R5-loss pairs {o["loss_pairs"]} ({100 * o["loss_share"][0]:.2f}%)  IR-only negatives in top-5 on R5-loss pairs: '
              f'{REF} {o["irneg_top5_on_loss"][0]:.2f} -> {X} {o["irneg_top5_on_loss"][1]:.2f}')
            P('    R5-loss categories: ' + ' | '.join(f'{CAT_NAMES[k]} {fmt(o[k], True)}' for k in CATS))
            P(f'      R5-loss pairs whose {REF} top-5 positives are all IR-only: {fmt(o["loss_irpos_only"], True)}')
            P(f'    promoted vs passed over (IR-only negatives at {REF} ranks 6-10, all group-A pairs): identity has a complete negative in {REF}\'s top-5: '
              f'promoted {fmt(ca["share_promoted"], True)} (n={ca["promoted"]}), passed over {fmt(ca["share_passed"], True)} (n={ca["passed"]}); '
              f'MH risk ratio {fmt(ca["rr"])}, MH difference {fmt(ca["rd"], True, True)}')
            P(f'      same on R5-loss pairs only: promoted {fmt(cl["share_promoted"], True)} (n={cl["promoted"]}), passed over {fmt(cl["share_passed"], True)} '
              f'(n={cl["passed"]}); MH risk ratio {fmt(cl["rr"])}')
            P(f'    new IR-only negatives on R5-loss pairs: {o["n_new_items"]} items, {o["new_per_loss_pair"][0]:.2f} per pair; with a same-identity item above '
              f'{fmt(o["new_same"], True)}; with a complete one above {fmt(o["new_same_full"], True)}')
            P(f'    5 highest negatives on R5-loss pairs (n={o["valid"]}): distinct identities {REF} {o["dist_ref"]:.3f} -> {X} {o["dist_x"]:.3f}, '
              f'paired diff {fmt(o["dist_diff"], sign=True)}; largest same-identity group {o["big_ref"]:.3f} -> {o["big_x"]:.3f}, diff {fmt(o["big_diff"], sign=True)}')
            P(f'    context, all group-A pairs: IR-only negatives in top-5 with a same-identity item above (a complete one): '
              f'{REF} {fmt(o["ctx_ref"], True)} ({fmt(o["ctx_ref_full"], True)}), {X} {fmt(o["ctx_x"], True)} ({fmt(o["ctx_x_full"], True)})')
    # ---------------------------------------------------------------- readings (fixed before the run)
    P(f'\n[reading] rules fixed before the run; the verdict is read on {MAIN_X} ({", ".join(x for x in XS if x != MAIN_X)}: report only, same association);')
    P('          it decides wording in section 4.9 and the future-work line only, never a claim, table or verdict')
    REPORT['reading'] = {}
    for X in XS:
        sh = {s: tuple(REPORT['seeds'][s]['methods'][X][k][0] for k in CATS) for s in a.seeds}
        rr = {s: tuple(REPORT['seeds'][s]['methods'][X]['cc_all']['rr']) for s in a.seeds}
        w1 = reading_categories(sh); w2 = reading_donor(rr); v = verdict(w1, w2)
        REPORT['reading'][X] = dict(W1=w1, W2=w2, verdict=v)
        P(f'  {X:8s} W1 R5-loss composition: {w1}\n           W2 promoted vs passed over: {w2}\n           => {v}' + ('' if X == MAIN_X else '   [report only]'))
    # ---------------------------------------------------------------- B* absolute metrics (cell means, as table A of r17_judge.py)
    P('\n[absolute] cell means (mean over the group\'s mixtures of the per-mixture mean over 3 fits x assignment seeds), %')
    REPORT['absolute'] = {}
    rows = {}
    for s in a.seeds:
        c = cells_all[s]
        for m in CELL_METHODS:
            cm = c[c['method'] == m]
            for x_ in A_GRP + B_GRP:
                if not (cm['mixture'] == x_).any(): stop(f'no cells for {m}, mixture {x_}, seed {s}')
            g = lambda mixes, k: float(np.mean([cm[cm['mixture'] == x_][k].mean() for x_ in mixes]))
            v = dict(A=[g(A_GRP, k) for k in ('mAP', 'R1', 'R5', 'R10', 'mINP')], B=[g(B_GRP, k) for k in ('mAP', 'R1', 'R5', 'R10', 'mINP')])
            REPORT['absolute'][f's{s}:{m}'] = v; rows.setdefault(m, []).append(v)
            P(f'  s{s} {m:7s} A mAP/R1/R5/R10/mINP {"/".join("%.2f" % x for x in v["A"])} | B {"/".join("%.2f" % x for x in v["B"])}')
    for m in CELL_METHODS:
        mA = np.mean([r['A'] for r in rows[m]], 0); mB = np.mean([r['B'] for r in rows[m]], 0)
        P(f'  mean {m:7s} A {"/".join("%.2f" % x for x in mA)} | B {"/".join("%.2f" % x for x in mB)}')
    if a.out:
        json.dump(REPORT, open(a.out, 'w'), indent=1, default=float); P(f'\nreport written to {a.out}')
    P('R17X DONE')


if __name__ == '__main__':
    main()
