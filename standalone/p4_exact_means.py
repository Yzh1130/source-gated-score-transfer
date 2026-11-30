# -*- coding: utf-8 -*-
"""Paper 4: exact (unrounded) three-seed means for every number of the draft that averages the three training seeds.
Read-only. Sources: round-15 test cells (main rule "constrained", evaluation set "test") and the round-15 judge outputs of the
sub-gallery analysis (verdict3_p3/p6.json, else verdict_p3/p6.json). Cell means as in judge_test.py: a group is the mean over its
mixtures of the per-mixture mean over 3 fits x 5 assignment seeds; a three-seed value is the mean (sd with ddof = 1) of the three
per-seed values, computed before any rounding.
usage: python -B p4_exact_means.py [--r15 DIR]
"""
import argparse, glob, hashlib, json, os, sys
import numpy as np, pandas as pd

ap = argparse.ArgumentParser(); ap.add_argument('--r15', default='/root/autodl-tmp/p4_r15_out')
a = ap.parse_args()
SEEDS = (101, 102, 103); FITS = (7001, 7002, 7003); NCELL = 15
A = ['M4', 'M6c', 'M1g', 'M4c60', 'M9']; B = ['M5e', 'M5f', 'M4id']; MET = ('mAP', 'R1', 'R5', 'R10', 'mINP')
SWEEP = ['M4', 'M4c25', 'M4c50', 'M4c60', 'M4c75', 'M4id', 'M10']


def P(*x): print(*x, flush=True)


def one(p):
    h = sorted(glob.glob(p))
    if len(h) != 1: P(f'STOP: expected one file for {p}, found {len(h)}'); sys.exit(3)
    return h[0]


P('p4_exact_means.py sha256 ' + hashlib.sha256(open(__file__, 'rb').read()).hexdigest())
cells = {}
for s in SEEDS:
    cs = []
    for f in FITS:
        pre = one(f'{a.r15}/test/constrained/s{s}_f{f}/r12_*_summary.csv')[:-len('summary.csv')]
        c = pd.read_csv(pre + 'cells.csv'); cs.append(c[c['evalset'].astype(str) == 'test'])
    cells[s] = pd.concat(cs)
methods = sorted(set.intersection(*[set(cells[s]['method']) for s in SEEDS]))
short = sorted({(m, x) for s in SEEDS for (m, x), n in cells[s].groupby(['method', 'mixture']).size().items() if n != NCELL})
P(f'methods {len(methods)}; (method, mixture) pairs with other than {NCELL} cells in some seed: {short if short else "none"}')


def g(s, m, mixes, k):
    c = cells[s]; c = c[(c['method'] == m) & (c['mixture'].isin(mixes))]
    if c.empty or set(c['mixture']) != set(mixes): return np.nan
    return float(np.mean([c[c['mixture'] == x][k].mean() for x in mixes]))


def ms(v):
    v = np.asarray(v, float)
    return (np.nan, np.nan) if np.isnan(v).any() else (float(v.mean()), float(v.std(ddof=1)))


def f2(t): return '     n/a      ' if np.isnan(t[0]) else f'{t[0]:8.4f}+-{t[1]:.3f}'


P('\n[groups] three-seed mean +- sd (ddof 1), %, from unrounded per-seed cell means')
P(f'{"method":12s} A: ' + ' '.join(f'{k:>14s}' for k in MET) + ' | B: ' + ' '.join(f'{k:>14s}' for k in MET) + ' | M0 mAP / R1 | M10 mAP')
for m in methods:
    row = [ms([g(s, m, A, k) for s in SEEDS]) for k in MET] + [ms([g(s, m, B, k) for s in SEEDS]) for k in MET]
    row += [ms([g(s, m, ['M0'], k) for s in SEEDS]) for k in ('mAP', 'R1')] + [ms([g(s, m, ['M10'], 'mAP') for s in SEEDS])]
    P(f'{m:12s} A: ' + ' '.join(f2(t) for t in row[:5]) + ' | B: ' + ' '.join(f2(t) for t in row[5:10]) + ' | ' + ' '.join(f2(t) for t in row[10:]))
P('\n[check] per-seed values (6 decimals) to compare with the round-17 HPA lines: A mAP, A R1, B mAP, B R1')
for m in ('QE-DBA', 'QE+M'):
    for s in SEEDS:
        P(f'  s{s} {m:7s} ' + ' '.join('%.6f' % g(s, m, grp, k) for grp, k in ((A, 'mAP'), (A, 'R1'), (B, 'mAP'), (B, 'R1'))))
P('\n[sweep] QE+M - QE-DBA, mAP per mixture: s101 / s102 / s103 | three-seed mean')
for x in SWEEP:
    d = [g(s, 'QE+M', [x], 'mAP') - g(s, 'QE-DBA', [x], 'mAP') for s in SEEDS]
    P(f'  {x:6s} ' + ' / '.join('%+.4f' % v for v in d) + f' | {np.mean(d):+.4f}')
P('\n[sub-galleries] QE+M - QE-DBA, paired dmAP from the round-15 judge: s101 / s102 / s103 | three-seed mean')
for p in ('p3', 'p6'):
    fn = f'{a.r15}/verdict3_{p}.json' if os.path.exists(f'{a.r15}/verdict3_{p}.json') else f'{a.r15}/verdict_{p}.json'
    J = json.load(open(fn))
    for grp in ('A', 'B'):
        d = [J['per_seed'][f's{s}']['pairs'][f'QE+M - QE-DBA | {grp}']['dmAP'] for s in SEEDS]
        P(f'  {p} {grp}  ' + ' / '.join('%+.4f' % v for v in d) + f' | {np.mean(d):+.4f}   ({os.path.basename(fn)})')
P('EXACT DONE')
