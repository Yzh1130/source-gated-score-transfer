"""Fixed paired development statistics for the infrared associator."""
import argparse
import json
import math
from pathlib import Path
import pickle
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from tools.p4.r27 import s0_judge as s0
from tools.p4.r28 import driver as d

ref = s0.ref
TITLE = '第二十八轮 Stage 1b（开发集，身份隔离两折）——用于方法决策，不是测试结果'
METHODS = (*d.base.BASE_METHODS, 'QEir', 'A-2f-ctxn', 'QE+EM')
RULES = (
    '任一训练崩溃即排除整套配方。只按 RGBT-PEDES A 组三种子平均 Δu 选择，平局取 R1。',
    '每种子 Δu ≥ 0.05，S2 ≥ 0.30。各自可评估折 ≥ 8，正折 ≥ ceil(0.70 × 可评估折)。',
    'ΔA、ΔB 为 L4 下 QE+M 减 QE+Const 的 mAP 百分点差。'
    'ΔA ≥ 0.50 且区间下界 > 0 且 ΔB ≥ −0.10，或 ΔB ≥ 0.30 且区间下界 > 0 且 ΔA ≥ −0.30。'
    '另一组的 mAP 与 R1 差均 ≥ −0.30。区间按身份簇抽样 4000 次，种子 7。',
    'L4 的 QE+M 减 QEir 在 A 组 mAP ≥ 1.00，减 QE-DBA 在 B 组和 M4id 的 mAP 均 ≥ −0.05。'
    'RGBNT201 A 组 QE+M 的 L4 减 L0 mAP ≥ −0.10。三个种子须全部通过。',
    'u 和迁移质量只统计 E=1 的仅红外项。S2 比较两空间各自相对 QE-DBA 的主曲线，Lmax 取全部点。')


def load(root, ds, seed, recipe, smoke=False):
    records, cells, tables = {}, [], []
    suffix = '-L4' if recipe else ''
    mixes = (['M4', 'M4id'] if smoke else d.old.MIXES.copy())
    if ds == 'rgbnt':
        mixes += ['Mcam1'] if smoke else ['Mcam1', 'Mcam2']
    for split in (d.base.SPLITS[:1] if smoke else d.base.SPLITS):
        tag = f'{ds}_s{seed}_split{split}'
        unit = root/ds/f's{seed}_split{split}'/(recipe or 'base')
        folder = unit/'eval'
        with (folder/f'r20_{tag}_perq_dev.pkl').open('rb') as stream:
            data = pickle.load(stream)['records']
        for fold in range(2):
            for mix in mixes:
                for assign in (d.base.ASSIGNS[:1] if smoke else d.base.ASSIGNS):
                    for name in METHODS:
                        key = split, fold, 'half', mix, assign
                        records[(*key, name)] = data[(*key, name+suffix)]
        for row in ref.read_csv(folder/f'r12_{tag}_cells.csv'):
            if not row['method'].endswith(suffix):
                raise ValueError('Wrong link variant')
            cells.append(dict(row, method=row['method'].removesuffix(suffix)))
        with np.load(unit/'a0'/f'r20_{tag}_assoc_items.npz', allow_pickle=False) as z:
            tables.append({k: z[k] for k in ref.ASSOC_ITEM_COLUMNS})
    return ref.SeedData(records, cells), ref.concatenate_columns(tables)


def paired_curve(base, candidate):
    def coord(row):
        return tuple(row[k] for k in ref.CELL_KEY[:-1])
    front = {coord(r): r for r in base.cells if r['method'] == 'QE-DBA'}
    for r in candidate.cells:
        if r['method'] == 'QE-DBA':
            original = front[coord(r)]
            if any(float(original[k]) != float(r[k]) for k in ('mAP', 'R10')):
                raise ValueError('Expected the same fixed QE-DBA scores')
    cells = [r for r in base.cells if r['method'] == 'QE-DBA' or r['method'].startswith('QE+M@')]
    cells.extend(dict(r, method=r['method'].replace('QE+M@', 'L4@'))
                 for r in candidate.cells if r['method'].startswith('QE+M@'))
    return s0.curves(ref.SeedData({}, cells=cells), 'L4')


def association(a, b):
    for name in (*ref.ASSOC_ITEM_KEY, 'E'):
        if not np.array_equal(a[name], b[name]):
            raise ValueError('Unpaired A0 rows: '+name)
    left, right = (ref.assoc_seed_statistics(x, []) for x in (a, b))
    def delta(x, y):
        return y-x if x is not None and y is not None else None
    folds = []
    for x, y in zip(left['per_fold'], right['per_fold']):
        v = delta(x['metrics']['u_M'], y['metrics']['u_M'])
        if v is not None and np.isfinite(v):
            folds.append(dict(split=x['split'], fold=x['fold'], du=v))
    mixes = {}
    for name, x in left['by_mixture'].items():
        y = right['by_mixture'][name]
        mixes[name] = dict(du=delta(x['u_M'], y['u_M']))
        for key, row in [('L0', x), ('L4', y)]:
            mixes[name][key] = {k: row[k+'_M'] for k in ('mass_correct', 'mass_wrong')}
    return dict(du=float(np.mean([f['du'] for f in folds])) if folds else None, per_fold=folds,
                n_folds=len(folds), positive_folds=sum(f['du'] > 0 for f in folds), by_mix=mixes)


def analyze(origin, candidate):
    base, a = origin
    data, b = candidate
    stats = association(a, b)
    def metric(data, mix, key):
        return data.linear({'QE+M': 1.}, mix, key, False)['mean']
    for mix in {k[3] for k in data.records}:
        row = stats['by_mix'].setdefault(mix, dict(du=None, L0={}, L4={}))
        for name, source in [('L0', base), ('L4', data)]:
            row[name].update(mAP=metric(source, mix, 'AP'), R10=metric(source, mix, 'R10'))
    merged = ref.SeedData({**{(*k[:-1], 'base'): v for k, v in base.records.items() if k[-1] == 'QE+M'},
                           **{k: v for k, v in data.records.items() if k[-1] == 'QE+M'}})
    return dict(association=stats, curve=paired_curve(base, data),
                groups={g: s0.pairs(data, 'QE+M', g, 'QE+Const') for g in ref.GROUPS},
                vs_ir=data.pair('QE+M', 'QEir', 'A', 'AP', False)['mean'],
                vs_front={g: data.pair('QE+M', 'QE-DBA', g, 'AP', False)['mean'] for g in ('B', 'M4id')},
                vs_base=merged.pair('QE+M', 'base', 'A', 'AP', False)['mean'],
                metrics=s0.metrics(data, METHODS))


def passes(row, rgbnt):
    def ok(x, limit):
        return x is not None and x >= limit
    def stable(stats):
        return stats['n_folds'] >= 8 and stats['positive_folds'] >= math.ceil(.7*stats['n_folds'])
    def route(g, limit, other, floor):
        a, b = row['groups'][g], row['groups'][other]
        lo = a['dmAP']['lo']
        return (ok(a['dmAP']['mean'], limit) and lo is not None and lo > 0
                and ok(b['dmAP']['mean'], floor) and ok(b['dR1']['mean'], -.30))
    return bool(stable(row['association']) and ok(row['association']['du'], .05)
                and stable(row['curve']) and ok(row['curve']['S2'], .30)
                and (route('A', .50, 'B', -.10) or route('B', .30, 'A', -.30))
                and ok(row['vs_ir'], 1.) and all(ok(row['vs_front'][g], -.05) for g in ('B', 'M4id'))
                and ok(rgbnt['vs_base'], -.10))


def decide(results):
    means = {}
    for name, ds in results.items():
        values = [ds['rgbt'][str(s)]['association']['du'] for s in ref.SEEDS]
        if all(v is not None and np.isfinite(v) for v in values):
            means[name] = float(np.mean(values))
    choice = max(means, key=lambda k: (means[k], k == 'R1'), default=None)
    status = {}
    if choice:
        data = results[choice]
        status = {str(s): passes(data['rgbt'][str(s)], data['rgbnt'][str(s)]) for s in ref.SEEDS}
    outcome = 'B1 通过' if status and all(status.values()) else ('B1 未通过，回退方案 A' if results else 'B1 未通过')
    return dict(selected=choice, means=means, passed=status, outcome=outcome)


def summary(report):
    lines = [TITLE, *RULES, report['outcome'], '所选配方 '+str(report['selected'] or '无')]
    fmt = ref.display
    for key, record in sorted(report['training'].items()):
        lines.append(key+' '+record['status']+' 留出 mAP '+', '.join(
            f'{epoch}={fmt(100*record["holdout"][epoch])}' for epoch in sorted(record['holdout'], key=int)))
    for name, datasets in report['results'].items():
        lines.append('## '+name+' 平均 Δu '+fmt(report['means'].get(name), .05))
        for ds, seeds in datasets.items():
            for seed, row in seeds.items():
                u, c = row['association'], row['curve']
                lines.append(f"### {ds} s{seed} Δu {fmt(u['du'], .05)} 正折 {u['positive_folds']}/{u['n_folds']} "
                             f"S2 {fmt(c['S2'], .30)} 正折 {c['positive_folds']}/{c['n_folds']}")
                for group, result in row['groups'].items():
                    ap = result['dmAP']
                    lines.append(f"Δ{group} {fmt(ap['mean'], [.50,.30,-.10,-.30])} "
                                 f"[{fmt(ap['lo'], 0)}, {fmt(ap['hi'])}] ΔR1 {fmt(result['dR1']['mean'], -.30)}")
                lines.append('对 QEir A '+fmt(row['vs_ir'], 1.)+' 对 L0 A '+fmt(row['vs_base'], -.10)
                             +' 对 QE-DBA '+' '.join(k+' '+fmt(v, -.05) for k, v in row['vs_front'].items()))
                lines.append('各方法 mAP/R10')
                for method, groups in row['metrics'].items():
                    lines.append(method+' '+' '.join(f"{g} {fmt(x['mAP'])}/{fmt(x['R10'])}" for g, x in groups.items()))
                lines.append('各混合 Δu，QE+M 的 mAP/R10，跨相机正确/错误迁移质量')
                for mix, values in sorted(u['by_mix'].items()):
                    line = mix+' '+fmt(values['du'], .05)
                    for key in ('L0', 'L4'):
                        v = values[key]
                        line += f" {key} {fmt(v['mAP'])}/{fmt(v['R10'])}"
                        if mix.startswith('Mcam'):
                            line += ' '+fmt(v.get('mass_correct'))+'/'+fmt(v.get('mass_wrong'))
                    lines.append(line)
    return '\n\n'.join(lines)+'\n'


def run(root, out, smoke):
    d.require(root, 'J', smoke)
    mark = d.suffix(smoke)
    folder = root/('e'+mark)
    path = root/('checks'+mark)/'training.json'
    d.validate_command([], [folder, path])
    training = json.loads(path.read_text(encoding='utf-8'))
    valid = training['eligible']
    results = {name: {ds: {} for ds in d.DATASETS} for name in valid}
    for ds in d.DATASETS:
        for seed in (ref.SEEDS[:1] if smoke else ref.SEEDS):
            origin = load(folder, ds, seed, None, smoke)
            for name in (valid[:1] if smoke else valid):
                if smoke and ds == 'rgbnt':
                    continue
                candidate = load(folder, ds, seed, name, smoke)
                if not smoke:
                    results[name][ds][str(seed)] = analyze(origin, candidate)
    if smoke:
        ref.save_json(out/'schema.json', dict(smoke=True, checked=True))
        return
    report = dict(**decide(results), results=results, training=training['records'], rules=RULES)
    ref.save_json(out/'s1b_report.json', report)
    text = summary(report)
    for name in ('summary.md', 'DIGEST28_S1B.txt'):
        (out/name).write_text(text, encoding='utf-8', newline='\n')
    print(report['outcome'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    d.validate_command(sys.argv[1:])
    run(args.root, args.out, args.smoke)
