# -*- coding: utf-8 -*-
"""Paper 4: per-seed values (6 decimals) behind the draft numbers that the 4-decimal readout cannot round safely. Read-only.
[t1]      per-seed A/B metrics of the eight Table-1 methods; [t1ms] their three-seed mean and sd (ddof 1)
[stack]   group-B mAP change vs B* per seed, each front end alone and with the transfer layer
[em]      QE+EM - QE+M, mAP per mixture and seed
[devsens] development sensitivity, MAIN (A-2f-ctxn) - B* dmAP per setting and seed, and its change vs the reference setting
Sources: round-15 test cells (rule "constrained", evaluation set "test"; group = mean over its mixtures of the per-mixture
mean over 3 fits x 5 assignment seeds, as in judge_test.py) and the round-17 devsens cells (computed as in r17_judge.py).
usage: python -B p4_exact2.py [--r15 DIR] [--r17 DIR]
"""
import argparse, glob, hashlib, json, os, sys
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('--r15', default='/root/autodl-tmp/p4_r15_out'); ap.add_argument('--r17', default='/root/autodl-tmp/p4_r17_out')
a = ap.parse_args()
SEEDS = (101, 102, 103); FITS = (7001, 7002, 7003)
A = ['M4', 'M6c', 'M1g', 'M4c60', 'M9']; B = ['M5e', 'M5f', 'M4id']; MET = ('mAP', 'R1', 'R5', 'R10', 'mINP')
T1 = ['B*', 'QE-DBA', 'QEir', 'QE+SRC2f', 'QE+CAET', 'QE+EM', 'QE+M', 'QE+Orc']
FRONT = [('KR', 'KR+M'), ('RVN', 'RVN+M'), ('KRir', 'KRir+M'), ('RVNir', 'RVNir+M'), ('QEir', 'QEir+M'), ('GP-same', 'GP+M'),
         ('QE-DBA', 'QE+M')]
DEVSETS = ['ref', 'ka10', 'ka20', 'ka45', 'ka80', 'shr025fit', 'shr075fit', 'shr025inf', 'shr075inf']


def P(*x): print(*x, flush=True)


def one(p):
    h = sorted(glob.glob(p))
    if len(h) != 1: P(f'STOP: expected one file for {p}, found {len(h)}'); sys.exit(3)
    return h[0]


def f6(v): return ' '.join('%+.6f' % x for x in v)


P('p4_exact2.py sha256 ' + hashlib.sha256(open(__file__, 'rb').read()).hexdigest())
cells = {}
for s in SEEDS:
    cs = []
    for f in FITS:
        pre = one(f'{a.r15}/test/constrained/s{s}_f{f}/r12_*_summary.csv')[:-len('summary.csv')]
        c = pd.read_csv(pre + 'cells.csv'); cs.append(c[c['evalset'].astype(str) == 'test'])
    cells[s] = pd.concat(cs)


def g(s, m, mixes, k):
    c = cells[s]; c = c[(c['method'] == m) & (c['mixture'].isin(mixes))]
    if c.empty or set(c['mixture']) != set(mixes): return np.nan
    return float(np.mean([c[c['mixture'] == x][k].mean() for x in mixes]))


P('\n[t1] per-seed values, % (6 decimals): A mAP R1 R5 R10 mINP | B mAP R1 R5 R10 mINP')
for m in T1:
    for s in SEEDS:
        P(f'  {m:9s} s{s} ' + ' '.join('%.6f' % g(s, m, A, k) for k in MET) + ' | ' + ' '.join('%.6f' % g(s, m, B, k) for k in MET))
P('\n[t1ms] three-seed mean/sd (ddof 1), 6 decimals: A mAP R1 R5 R10 mINP | B mAP R1 R5 R10 mINP')
for m in T1:
    out = []
    for grp in (A, B):
        for k in MET:
            v = np.array([g(s, m, grp, k) for s in SEEDS]); out.append('%.6f/%.6f' % (v.mean(), v.std(ddof=1)))
    P(f'  {m:9s} ' + ' '.join(out[:5]) + ' | ' + ' '.join(out[5:]))
P('\n[stack] group B, mAP change vs B* per seed (s101 s102 s103): front alone | front + transfer | transfer minus front')
for fr, fm in FRONT:
    x = [g(s, fr, B, 'mAP') - g(s, 'B*', B, 'mAP') for s in SEEDS]; y = [g(s, fm, B, 'mAP') - g(s, 'B*', B, 'mAP') for s in SEEDS]
    P(f'  {fr:8s} {f6(x)} | {f6(y)} | {f6([q - p for p, q in zip(x, y)])}')
P('\n[em] QE+EM - QE+M, mAP per mixture (s101 s102 s103)')
for x in A + B:
    P(f'  {x:6s} ' + f6([g(s, 'QE+EM', [x], 'mAP') - g(s, 'QE+M', [x], 'mAP') for s in SEEDS]))
P('\n[devsens] MAIN (A-2f-ctxn) - B*, dmAP (s101 s102 s103): A | A minus ref | B | B minus ref')
DV = {}
for n in DEVSETS:
    for s in SEEDS:
        pre = one(f'{a.r17}/devsens/{n}_s{s}/r12_*_summary.csv')[:-len('summary.csv')]
        c = pd.read_csv(pre + 'cells.csv'); c = c[c['method'] == 'A-2f-ctxn']
        if c.empty: P(f'STOP: no A-2f-ctxn cells in {pre}cells.csv'); sys.exit(3)
        gg = lambda mixes, k: float(np.mean([c[c['mixture'] == x][k].mean() for x in mixes if (c['mixture'] == x).any()]))
        DV[(n, s)] = (gg(A, 'dmAP'), gg(B, 'dmAP'))
for n in DEVSETS:
    av = [DV[(n, s)][0] for s in SEEDS]; bv = [DV[(n, s)][1] for s in SEEDS]
    ar = [DV[('ref', s)][0] for s in SEEDS]; br = [DV[('ref', s)][1] for s in SEEDS]
    P(f'  {n:10s} {f6(av)} | {f6([p - q for p, q in zip(av, ar)])} | {f6(bv)} | {f6([p - q for p, q in zip(bv, br)])}')
J = f'{a.r17}/report_devsens.json'
if os.path.exists(J):
    R = json.load(open(J)).get('devsens', {})
    dd = [abs(R[f'{n}_s{s}'][k] - DV[(n, s)][i]) for n in DEVSETS for s in SEEDS for i, k in ((0, 'A_dmAP'), (1, 'B_dmAP'))
          if f'{n}_s{s}' in R]
    P('  check vs report_devsens.json: %d values, max abs diff %s' % (len(dd), ('%.2e' % max(dd)) if dd else 'n/a'))
else:
    P('  report_devsens.json not found; cross-check skipped')
P('EXACT2 DONE')
