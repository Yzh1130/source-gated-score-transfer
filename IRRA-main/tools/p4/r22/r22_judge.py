"""Compute the V8 contrasts and identity-cluster intervals."""
import argparse
import csv
import json
import math
from pathlib import Path
import pickle
import sys

import numpy as np

CODE = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(CODE))
from tools.p4.r19 import r19_judge as r19
from tools.p4.r19.driver import MIXES
from tools.p4.r22.core import DONOR_METHODS, QUERY_METHODS

RULES = {
    'aggregation': r19.RULES['bootstrap'],
    'V8a': 'All three seeds: A mAP difference >= +0.30, A lower CI > 0, B mAP difference >= -0.10.',
    'V8c': 'All three seeds: A mAP difference <= -0.30 and A upper CI < 0.',
    'V8b': 'All three seeds: |A mAP difference| < 0.30 and |B mAP difference| < 0.10.',
    'inconsistent': 'All other cases. RGBNT201 requires agreement across full and deduplicated galleries.',
}


class SeedData(r19.SeedData):
    """Read compact R22 records and reuse the R19 pairing and bootstrap."""
    def __init__(self, root, seed):
        self.seed = seed
        self.units, self._means, self._pairs = {}, {}, {}
        self.q = self.qid = None
        self.inputs = {}
        expected = {(mix, aseed, method) for mix in MIXES for aseed in r19.ASSIGN_SEEDS
                    for method in QUERY_METHODS}
        for fit in r19.FITS:
            directory = root / f's{seed}_f{fit}'
            cells = r19.one(directory, 'r12_*_cells.csv')
            archive = r19.one(directory, 'r17_*_perq_ext.pkl')
            for path in (cells, archive):
                self.inputs[str(path)] = r19.sha256(path)
            with archive.open('rb') as stream:
                payload = pickle.load(stream)
            unit = {}
            for (split, evalset, mix, aseed, method), record in payload['records'].items():
                if split != fit or evalset != 'test':
                    raise ValueError(f'Wrong evaluation unit: {archive}')
                if set(record) != {'q', 'qid', *r19.METRICS}:
                    raise ValueError(f'Unexpected per-query fields: {archive}')
                q, qid = np.asarray(record['q']), np.asarray(record['qid'])
                if q.ndim != 1 or q.shape != qid.shape or not len(q) or len(np.unique(q)) != len(q):
                    raise ValueError(f'Invalid query identifiers: {archive}')
                if self.q is None:
                    self.q, self.qid = q.copy(), qid.copy()
                if not np.array_equal(self.q, q) or not np.array_equal(self.qid, qid):
                    raise ValueError(f'Unaligned query identifiers: {archive}')
                unit[mix, aseed, method] = record
            if unit.keys() != expected:
                raise ValueError(f'Incomplete or unexpected per-query cells: {archive}')
            seen = set()
            with cells.open(encoding='utf-8-sig', newline='') as stream:
                for row in csv.DictReader(stream):
                    if row['method'] not in QUERY_METHODS:
                        continue
                    key = row['mixture'], int(row['aseed']), row['method']
                    if key not in unit or key in seen or (row['split'], row['fold'], row['evalset']) != (str(fit), '0', 'test'):
                        raise ValueError(f'Invalid cells key: {cells}, {key}')
                    seen.add(key)
                    for metric in r19.METRICS:
                        values = r19.metric_values(unit[key], metric)
                        column = 'mAP' if metric == 'AP' else metric
                        if values.shape != self.q.shape or not math.isclose(
                                float(row[column]), float(values.mean()), rel_tol=0, abs_tol=1e-6):
                            raise ValueError(f'Cell and query metrics disagree: {cells}, {key}, {column}')
            if seen != expected:
                raise ValueError(f'Missing aggregate cells: {cells}')
            self.units[fit] = unit


def label(by_seed):
    if set(by_seed) != set(r19.SEEDS):
        raise ValueError('V8 requires exactly three base seeds')
    pairs = [(p['A']['metrics']['AP'], p['B']['metrics']['AP']) for p in by_seed.values()]
    if all(a['mean'] >= 0.30 and a['lo'] > 0 and b['mean'] >= -0.10 for a, b in pairs):
        return 'V8a'
    if all(a['mean'] <= -0.30 and a['hi'] < 0 for a, _ in pairs):
        return 'V8c'
    if all(abs(a['mean']) < 0.30 and abs(b['mean']) < 0.10 for a, b in pairs):
        return 'V8b'
    return '不一致'


def summarize(root):
    report = dict(rules=RULES, galleries={}, labels={}, rgbt_B_R1={}, inputs={})
    for dataset in ('rgbt', 'rgbnt', 'rgbnt_subset'):
        contrasts = {method: {} for method in DONOR_METHODS}
        for seed in r19.SEEDS:
            data = SeedData(root / 's1' / dataset, seed)
            report['inputs'].update(data.inputs)
            for method in DONOR_METHODS:
                contrasts[method][seed] = {group: data.pair('QE+M', method, group) for group in r19.GROUPS}
            if dataset == 'rgbt':
                delta = data.means('QE+M', r19.B, 'R1') - data.means('QE-DBA', r19.B, 'R1')
                point, low, high = r19.frozen_boot(delta, data.qid)
                report['rgbt_B_R1'][seed] = dict(mean=point, lo=low, hi=high)
        report['galleries'][dataset] = {
            method: {'label': label(by_seed), 'seeds': by_seed} for method, by_seed in contrasts.items()}
    for method in DONOR_METHODS:
        gall = report['galleries']
        full, subset = (gall[d][method]['label'] for d in ('rgbnt', 'rgbnt_subset'))
        report['labels'][method] = {'RGBT-PEDES': gall['rgbt'][method]['label'],
                                    'RGBNT201-PEDES': full if full == subset else '不一致'}
    return report


def markdown(report):
    def interval(data):
        return f'{data["mean"]:+.3f} [{data["lo"]:+.3f}, {data["hi"]:+.3f}]'
    lines = ['# V8 供体集合对照', '', *['- ' + rule for rule in report['rules'].values()], '',
             '| 供体方法 | RGBT-PEDES | RGBNT201 全量 | RGBNT201 去重 | RGBNT201 汇总 |',
             '|---|---|---|---|---|']
    for method, decisions in report['labels'].items():
        gallery = report['galleries']
        lines.append(f'| {method} | {decisions["RGBT-PEDES"]} | {gallery["rgbnt"][method]["label"]} | '
                     f'{gallery["rgbnt_subset"][method]["label"]} | {decisions["RGBNT201-PEDES"]} |')
    for dataset, contrasts in report['galleries'].items():
        lines += ['', f'## {dataset}（QE+M 减去供体方法，百分点）', '',
                  '| 供体方法 | 种子 | 组 | mAP | R1 | R5 | R10 | mINP |',
                  '|---|---:|---|---|---|---|---|---|']
        for method, contrast in contrasts.items():
            for seed, groups in contrast['seeds'].items():
                for group, data in groups.items():
                    values = ' | '.join(interval(data['metrics'][m]) for m in r19.METRICS)
                    lines.append(f'| {method} | {seed} | {group} | {values} |')
    lines += ['', '## RGBT-PEDES B 组 R1（QE+M − QE-DBA）', '',
              '| 种子 | 差及 95% 区间 |', '|---:|---|']
    lines += [f'| {seed} | {interval(value)} |' for seed, value in report['rgbt_B_R1'].items()]
    return '\n'.join(lines) + '\n'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', required=True, choices=('S1',))
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--out_dir', type=Path)
    cli = parser.parse_args(argv)
    root = cli.root.resolve(strict=True)
    out = (cli.out_dir or root / 'reports/S1').resolve()
    if root.name != 'p4_r22_out' or out != root / 'reports/S1':
        parser.error('R22 reports must be under p4_r22_out/reports/S1')
    report = summarize(root)
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'r22_judge.json').open('x', encoding='utf-8') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
    text = markdown(report)
    with (out / 'r22_judge.md').open('x', encoding='utf-8') as stream:
        stream.write(text)
    print(text, end='')


if __name__ == '__main__':
    main()
