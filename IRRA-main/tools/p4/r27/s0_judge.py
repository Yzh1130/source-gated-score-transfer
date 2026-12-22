"""Fixed Stage 0 summaries for identity-disjoint development folds."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import math
from pathlib import Path
import pickle
import sys

import numpy as np

CODE = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(CODE))
from tools.p4.r20 import r20_judge as ref, calib, driver as base
from tools.p4.r27.driver import DATASETS, VARIANTS, require

TITLE = '第二十七轮 Stage 0（开发集，身份隔离两折）——用于方法决策，不是测试结果'
RULES = ('只看 RGBT-PEDES 主变体 QE+B2a-r50。每个种子 A 组 S2 ≥ 0.30，'
         '可评估折数 ≥ 8，S2 > 0 的折数 ≥ ceil(0.70 × 可评估折数)。',
         '相对 QE+M，B 组与 M4id 的 ΔmAP 均 ≥ −0.05，RGBNT201 A 组每种子 ΔmAP ≥ −0.10。'
         '三个种子全部通过才进入候选。其余只报告。',
         'G = A 组相对 QE-DBA 的 ΔmAP，L = max(0, −ΔR10)，单位为百分点。'
         'Lmax 取全部曲线点，包络末点后保持常值。身份簇自助抽样 4000 次，种子 7。')
MAIN = 'QE+B2a-r50'
B2A = [MAIN, 'QE+B2a-r30', 'QE+B2a-r70', 'QE+B2a-sq']
GRID = [.5, 1., 2., 3.]
fmt = ref.display


def curves(data, candidate, baseline='QE+M'):
    # Expose the 1-D slice as eta=1 to the original paired-grid completeness check.
    prefixes = (baseline+'@', candidate+'@')
    cells = []
    for row in data.cells:
        name = row['method']
        if name == 'QE-DBA':
            cells.append(row)
        elif name.startswith(prefixes) and ',' not in name and float(name.split('@')[1]) > 0:
            cells.append(dict(row, method=name+',1'))
    table = [{'lambda': x, 'eta': 1.} for x in calib.LAMBDA_GRID]
    cohort = ref.SeedData({}, cells=cells, selections=[dict(r20_table=table)])
    result = ref.q2_seed(cohort, prefixes)
    result.pop('passed')
    result['required_positive_folds'] = math.ceil(.7*result['n_folds'])
    folds = [(r['split'], r['fold']) for r in result['per_fold']]
    result['envelopes'] = {name[:-1]: calib.envelope(ref.curve_points(cohort, name, folds), GRID)
                           for name in prefixes}
    if not folds:
        result['S2'] = None
    return result


def threshold(curve, b, m4id, rgbnt):
    return bool(curve['n_folds'] >= 8 and curve['S2'] is not None and curve['S2'] >= .30
                and curve['positive_folds'] >= math.ceil(.7 * curve['n_folds'])
                and b is not None and b >= -.05 and m4id is not None and m4id >= -.05
                and rgbnt is not None and rgbnt >= -.10)


def decision(results):
    return 'B2a 进入候选' if all(results.get(str(s), {}).get('passed') for s in ref.SEEDS) else 'B2a 停止'


def leak(data, method, group):
    mixes = ref.GROUPS.get(group, (group,))
    values = []
    for mix in mixes:
        rows = [r for r in data.diagnostics if r['mixture'] == mix and r['method'] == method and r.get('leak_e0')]
        count = sum(int(r['n_e0']) for r in rows)
        if count:
            values.append(sum(float(r['leak_e0'])*int(r['n_e0']) for r in rows if int(r['n_e0']))/count)
    return float(np.mean(values)) if values else None


def pairs(data, method, group, reference='QE+M'):
    return {key: data.pair(method, reference, group, metric) for key, metric in
            [('dmAP', 'AP'), ('dR1', 'R1'), ('dR10', 'R10')]}


def em_report(data):
    comparisons = {}
    for group in ('M6b', 'M10', 'B'):
        methods = ('QE+EM', 'QE+M')
        comparisons[group] = dict(**pairs(data, 'QE+EM', group),
                                  relative_QE_DBA={m: pairs(data, m, group, 'QE-DBA') for m in methods},
                                  leak={m: leak(data, m, group) for m in methods})
    return dict(EM_over_M=curves(data, 'QE+EM'), M_over_EM=curves(data, 'QE+M', 'QE+EM'),
                comparisons=comparisons)


def metrics(data, methods):
    return {m: {g: {name: data.linear({m: 1.}, g, field, False)['mean']
                    for name, field in [('mAP', 'AP'), ('R10', 'R10')]}
                for g in ref.GROUPS} for m in methods}


def link_report(variants):
    result = {}
    for name, (data, assoc) in variants.items():
        row = dict(retrieval=metrics(data, ['B*', 'QE-DBA', 'QE+M', 'QEir', 'QE+Const']))
        if assoc:
            values = ref.assoc_seed_statistics(assoc, [])['metrics']
            row['association'] = {k: values[k+'_M'] for k in ('u', 'top1', 'mass_correct', 'mass_wrong')}
        result[name] = row
    origin = result['L0']
    origin['label'] = 'Stage 1b 参照'
    def delta(a, b):
        return a-b if a is not None and b is not None else None
    for row in result.values():
        if 'association' in row:
            row['delta_association'] = {k: delta(v, origin['association'][k]) for k, v in row['association'].items()}
        row['relative_L0'] = {m: {g: {k: delta(v, origin['retrieval'][m][g][k]) for k, v in scores.items()}
                                  for g, scores in groups.items()} for m, groups in row['retrieval'].items()}
    return result


def frontend_rows(groups, dataset, seed):
    for method in sorted(groups):
        if method != 'A-2f-ctxn' and not method.startswith('QE-DBA('):
            continue
        data = ref.SeedData({**groups[method], **groups['B*']})
        for group in ref.GROUPS:
            yield dict(dataset=dataset, seed=seed, group=group, method=method,
                       dR10=data.pair(method, 'B*', group, 'R10', False)['mean'],
                       dmAP=data.pair(method, 'B*', group, 'AP', False)['mean'])


def load_seed(root, ds, seed, variant, writer=None):
    groups, cells, diagnostics, tables = defaultdict(dict), [], [], []
    suffix = '' if variant in ('main', 'L0') else '-'+variant
    for split in base.SPLITS:
        unit = root/ds/f's{seed}_split{split}'/variant
        directory = unit/'eval'
        tag = f'{ds}_s{seed}_split{split}'
        with (directory/f'r20_{tag}_perq_dev.pkl').open('rb') as stream:
            records = pickle.load(stream)['records']
        if not records or any(not key[-1].endswith(suffix) for key in records):
            raise ValueError(f'Missing or mislabeled variant in {directory}')
        expected = {(split, fold, 'half', mix, assign) for fold in range(2)
                    for mix in (*ref.A, *ref.B, 'M6b', 'M10') for assign in base.ASSIGNS}
        for required in ('QE-DBA', 'B*', 'QEir', 'QE+Const', 'QE+M'):
            if not all((*coord, required+suffix) in records for coord in expected):
                raise ValueError(f'Incomplete {required} records in {directory}')
        for key, value in records.items():
            name = key[-1].removesuffix(suffix)
            if key[0] != split or key[1] not in (0, 1) or key[2] != 'half' or key[4] not in base.ASSIGNS:
                raise ValueError(f'Unexpected development record {key}')
            groups[name][(*key[:-1], name)] = value
        for table, tail in ((cells, 'cells'), (diagnostics, 'diag_cells')):
            for row in ref.read_csv(directory/f'r12_{tag}_{tail}.csv'):
                name = row['method'].removesuffix(suffix)
                if not name.startswith('QE-DBA('):
                    table.append(dict(row, method=name))
        if variant not in ('main', 'raw'):
            with np.load(unit/'a0'/f'r20_{tag}_assoc_items.npz', allow_pickle=False) as archive:
                tables.append({k: archive[k] for k in archive.files})
    if writer is not None:
        grids = {name for name in groups if name.startswith('QE-DBA(') and not name.endswith('+M')}
        if len(grids) != 180 or any(name+'+M' not in groups for name in grids):
            raise ValueError('Incomplete v3 frontend grid')
        writer.writerows(frontend_rows(groups, ds, seed))
    records = {k: v for method, rows in groups.items() if not method.startswith('QE-DBA(') for k, v in rows.items()}
    return ref.SeedData(records, cells, diagnostics), ref.concatenate_columns(tables) if tables else None


def analyze(data):
    comparisons = {m: {g: pairs(data, m, g) for g in ('A', 'B', 'M4id')} for m in B2A}
    return dict(curve=curves(data, MAIN), B2a=comparisons, EM=em_report(data),
                retrieval=metrics(data, ['B*', 'QE-DBA', 'QEir', 'A-2f-ctxn', 'QE+M', 'QE+Const', 'QE+EM', *B2A]),
                leak={m: {g: leak(data, m, g) for g in ref.GROUPS} for m in ['QE+M', 'QE+EM', 'QE+Const', *B2A]})


def combine(datasets):
    results = {}
    for seed in map(str, ref.SEEDS):
        primary, secondary = (datasets[d][seed] for d in DATASETS)
        curve = primary['curve']
        b, identity = [primary['B2a'][MAIN][g]['dmAP']['mean'] for g in ('B', 'M4id')]
        nt = secondary['B2a'][MAIN]['A']['dmAP']['mean']
        results[seed] = dict(B=b, M4id=identity, rgbnt=nt, passed=threshold(curve, b, identity, nt))
    return dict(title=TITLE, rules=RULES, seeds=results, decision=decision(results), datasets=datasets)


def summary(report):
    lines = [TITLE, *RULES, report['decision'], '']
    for seed, row in report['seeds'].items():
        c = report['datasets']['rgbt'][seed]['curve']
        lines.append(f"s{seed} S2={fmt(c['S2'], .30)} 正折={c['positive_folds']}/{c['n_folds']} "
                     f"要求={c['required_positive_folds']} B={fmt(row['B'], -.05)} M4id={fmt(row['M4id'], -.05)} "
                     f"RGBNT201 A={fmt(row['rgbnt'], -.1)} " +
                     ('不可评估' if not c['evaluable'] else '通过' if row['passed'] else '停止'))
    for ds, seeds in report['datasets'].items():
        for seed, entry in seeds.items():
            em = entry['EM']
            lines += ['', f"## {ds} s{seed}（只报告）",
                      f"EM 对 M S2={fmt(em['EM_over_M']['S2'])}，M 对 EM S2={fmt(em['M_over_EM']['S2'])}"]
            lines.append('分折 S2  EM 对 M / M 对 EM')
            for forward, reverse in zip(em['EM_over_M']['per_fold'], em['M_over_EM']['per_fold']):
                lines.append(f"{forward['split']} 折 {forward['fold']}  {fmt(forward['S2'])} / {fmt(reverse['S2'])}")
            for name, envelope in em['EM_over_M']['envelopes'].items():
                lines.append(name+' G(L=0.50/1.00/2.00/3.00) '+', '.join(map(fmt, envelope['values'])))
            for group, row in em['comparisons'].items():
                lines.append(f"{group} EM−M ΔmAP={fmt(row['dmAP']['mean'])} ΔR1={fmt(row['dR1']['mean'])} "
                             f"leak EM/M={fmt(row['leak']['QE+EM'])}/{fmt(row['leak']['QE+M'])}")
            for m, groups in entry['B2a'].items():
                lines.append(m+'−M ΔmAP '+', '.join(g+'='+fmt(r['dmAP']['mean']) for g, r in groups.items()))
            for variant, row in entry['links'].items():
                lines.append(variant+' '+row.get('label', '')+' '+', '.join(k+'='+fmt(v) for k, v in row.get('association', {}).items()))
                if 'delta_association' in row:
                    lines.append('相对 L0 '+', '.join('Δ'+k+'='+fmt(v) for k, v in row['delta_association'].items()))
                if variant == 'raw':
                    for method, groups in row['relative_L0'].items():
                        lines.append(method+'-raw 相对 L0 ΔmAP/ΔR10 '+', '.join(
                            g+'='+fmt(r['mAP'])+'/'+fmt(r['R10']) for g, r in groups.items()))
                for m, groups in row['retrieval'].items():
                    lines.append(('QE-DBA-IR' if m == 'QEir' else m)+' mAP/R10 '+', '.join(
                        g+'='+fmt(r['mAP'])+'/'+fmt(r['R10']) for g, r in groups.items()))
    return '\n'.join(lines)+'\n'


def run(root, out, dl=False):
    require(root, 'J')
    if dl and (root/'STATUS_DL').read_text().strip() != 'COMPLETE':
        raise ValueError('DL has not completed')
    out.mkdir(parents=True, exist_ok=True)
    datasets = {name: {} for name in DATASETS}
    with (out/'frontend.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['dataset', 'seed', 'group', 'method', 'dR10', 'dmAP'])
        writer.writeheader()
        for ds in DATASETS:
            for seed in ref.SEEDS:
                data, _ = load_seed(root/'f', ds, seed, 'main', writer)
                result = analyze(data)
                variants = {v: load_seed(root/stage.lower(), ds, seed, v)
                            for stage in (['L', 'DL'] if dl else ['L']) for v in VARIANTS[stage]}
                result['links'] = link_report(variants)
                datasets[ds][str(seed)] = result
    report = combine(datasets)
    ref.save_json(out/'s0_report.json', report)
    text = summary(report)
    for name in ('summary.md', 'DIGEST27_S0.txt'):
        (out/name).write_text(text, encoding='utf-8', newline='\n')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--dl', action='store_true')
    args = parser.parse_args()
    run(args.root, args.out, args.dl)
