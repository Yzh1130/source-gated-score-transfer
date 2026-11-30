"""Development-only R20 statistics: P0 规格 v2.1 及补充说明 1、2，P1-inputs 规格 v3。

候选四依据第二十一轮规格 v1。

Camera attribution follows supplement 1 (2026-11-09); selection tie reporting
follows supplement 2. These diagnostics do not alter Q1-Q3 or route decisions.
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import math
from pathlib import Path
import pickle
import sys

import numpy as np

CODE = Path(__file__).resolve().parents[3]
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))
from tools.p4.r19.r19_judge import frozen_boot, metric_values

A = ('M4', 'M6c', 'M1g', 'M4c60', 'M9')
B = ('M5e', 'M5f', 'M4id')
GROUPS = {'A': A, 'B': B}
SEEDS = (101, 102, 103)
METRICS = ('AP', 'R1', 'R5', 'R10', 'mINP')
FIRST_LINE = '第二十轮 P0（开发集，身份隔离两折；规格 v2.1）——探索性筛选，用于路线选择，不是测试结果，不是确认性验证'
P1_FIRST_LINE = '第二十轮 P1-inputs（开发集，身份隔离两折；规格 v3）——探索性筛选，用于决定候选一继续或停止，不是测试结果，不是确认性验证'
P1_COMPARISONS = {'X1': ('DQX', 'M'), 'X2': ('DQX', 'MX'), 'I': ('MX', 'M')}
P1_METHODS = ('QE+MX', 'QE+DQX', 'QE+MX~R1', 'QE+DQX~R1', 'QE+MX~R2', 'QE+DQX~R2')
ASSOC_METHODS = ('QE+A', 'QE+A~R1', 'QE+A~R2', 'QE+J', 'QE+J~R1', 'QE+J~R2')
A0_FIRST_LINE = '第二十一轮 A0 关联诊断（开发集，身份隔离两折；第二十一轮规格 v1）——不跑检索，只决定是否进入 A1，不是测试结果'
A1_FIRST_LINE = '第二十一轮 A1 检索筛选（开发集，身份隔离两折；第二十一轮规格 v1）——探索性筛选，用于决定候选四继续或停止，不是测试结果，不是确认性验证'
ASSOC_ITEM_KEY = ('split', 'fold', 'evalset', 'mixture', 'aseed', 'gidx')
ASSOC_ITEM_COLUMNS = ASSOC_ITEM_KEY + ('raw_pid', 'E', 'r_M', 'u_M', 'u_A', 'u_J',
    'top1_M', 'top1_A', 'top1_J', 'll_M', 'll_A', 'll_J')
REPRODUCTION_METHODS = ('QE-DBA', 'QE+M', 'QE+DQ', 'QE+M~R1', 'QE+DQ~R1', 'QE+Const')
CELL_KEY = ('split', 'fold', 'evalset', 'mixture', 'aseed', 'method')
TRUTH_NOTE = '描述性对比，依赖真值定义；不是因果贡献，不据此判断迁移算子有无余量；QE+Orc 不是上界'
WC_NOTE = '离线对照，被删权重留在自身分数；不确认也不否定可部署方法的 R10 结论'
B_WORDING = '在 mAP 增益相当（差不超过 0.10 个百分点）的前提下 R10 代价更低；属指标取舍的改善'
ITEM_COLUMNS = ('split', 'fold', 'evalset', 'mixture', 'aseed', 'gidx', 'raw_pid', 'cam',
                'E', 'u', 'r_M', 'r_DQ', 'f1F', 'f2F', 'margF', 'f1I', 'delta',
                'recip', 'lrank', 'kappa', 'pI', 'nF', 'nJ')
FIT_COLUMNS = ('split', 'fold', 'ep', 'ep_type', 'E', 'u', 'r_M_fit', 'r_DQ_fit',
               'f1F', 'delta', 'margF', 'recip', 'lrank', 'kappa', 'pI')


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def json_value(value):
    if isinstance(value, dict):
        return {str(k): json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(v) for v in value]
    if isinstance(value, np.ndarray):
        return json_value(value.tolist())
    if isinstance(value, np.generic):
        return json_value(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_value(value), ensure_ascii=False, indent=2,
                               sort_keys=True, allow_nan=False) + '\n', encoding='utf-8', newline='\n')


def display(value, threshold=None):
    if value is None or not np.isfinite(value):
        return 'NA'
    answer = f'{value:.2f}'
    thresholds = np.atleast_1d(threshold) if threshold is not None else ()
    if any(abs(value - x) < 0.005 for x in thresholds):
        answer += f' ({value!r})'
    return answer


def aggregate_rows(rows, bootstrap=True):
    """Rows are (mixture, global_query, raw_pid, paired percentage difference).

    Average repeated records within each mixture/query, then queries within a
    mixture, then mixtures. Resampling moves every occurrence of a PID together.
    """
    grouped = collections.defaultdict(list)
    pids = {}
    query_pids = {}
    for mixture, query, pid, value in rows:
        key = (str(mixture), int(query))
        if key in pids and pids[key] != int(pid):
            raise ValueError('A global query maps to different raw identities')
        if int(query) in query_pids and query_pids[int(query)] != int(pid):
            raise ValueError('A global query maps to different raw identities across mixtures')
        query_pids[int(query)] = int(pid)
        if not np.isfinite(value):
            raise ValueError('Nonfinite per-query value')
        pids[key] = int(pid)
        grouped[key].append(float(value))
    if not grouped:
        return dict(mean=None, lo=None, hi=None, n_q=0, n_id=0)
    by_mix = collections.defaultdict(list)
    for (mixture, query), values in sorted(grouped.items()):
        by_mix[mixture].append((query, pids[(mixture, query)], float(np.mean(values))))
    point = float(np.mean([np.mean([v for _, _, v in values]) for values in by_mix.values()]))
    query_ids = {q for values in by_mix.values() for q, _, _ in values}
    identities = sorted({pid for values in by_mix.values() for _, pid, _ in values})
    result = dict(mean=point, lo=None, hi=None, n_q=len(query_ids), n_id=len(identities))
    if not bootstrap:
        return result
    arrays = list(by_mix.values())
    reference = [(q, pid) for q, pid, _ in arrays[0]]
    if all([(q, pid) for q, pid, _ in rows_] == reference for rows_ in arrays):
        # This is the original identity-cluster implementation, with exactly
        # the requested mixture/query reduction performed before calling it.
        per_query = np.mean(np.asarray([[v for _, _, v in xs] for xs in arrays]), axis=0)
        _, lo, hi = frozen_boot(per_query, np.asarray([pid for _, pid in reference]))
    else:
        # The same shared PID draws support unequal query sets across mixtures.
        # All records of a sampled PID get the same multiplicity in every mix.
        index = {pid: i for i, pid in enumerate(identities)}
        rng = np.random.default_rng(7)
        draws = rng.integers(0, len(identities), (4000, len(identities)))
        replicate = []
        for values in arrays:
            sums = np.zeros(len(identities)); counts = np.zeros(len(identities))
            for _, pid, value in values:
                sums[index[pid]] += value; counts[index[pid]] += 1
            numerator = sums[draws].sum(1); denominator = counts[draws].sum(1)
            if np.any(denominator == 0):
                raise ValueError('A bootstrap draw has no query for a required mixture')
            replicate.append(numerator / denominator)
        lo, hi = np.percentile(np.mean(replicate, axis=0), (2.5, 97.5))
    result.update(lo=float(lo), hi=float(hi), bootstrap=4000, bootstrap_seed=7)
    return result


class SeedData:
    """A training seed's development records from all split/fold units."""
    def __init__(self, records, cells=(), diagnostics=(), items=None, fitrows=None, gates=(), units=(),
                 camhomo=(), lossdecomp=(), selections=(), assoc_fits=()):
        self.records = dict(records)
        self.cells, self.diagnostics = list(cells), list(diagnostics)
        self.items = items or {}
        self.fitrows = fitrows or {}
        self.gates, self.units = list(gates), list(units)
        self.camhomo, self.lossdecomp = list(camhomo), list(lossdecomp)
        self.selections = list(selections)
        self.assoc_fits = list(assoc_fits)
        self._pairs = {}
        global_identity = {}
        for key, record in self.records.items():
            if len(key) != 6:
                raise ValueError('perq_dev keys must include split and fold')
            q, pid = np.asarray(record['q']), np.asarray(record['qid'])
            if q.ndim != 1 or q.shape != pid.shape or len(set(q.tolist())) != len(q):
                raise ValueError('Invalid global query/identity arrays')
            for query, identity in zip(q, pid):
                if int(query) in global_identity and global_identity[int(query)] != int(identity):
                    raise ValueError('Global query identities differ between development records')
                global_identity[int(query)] = int(identity)
            for metric in METRICS:
                if metric_values(record, metric).shape != q.shape:
                    raise ValueError('Per-query metric length mismatch')

    def folds(self, methods, mixes):
        groups = []
        for method in methods:
            for mixture in mixes:
                groups.append({(int(k[0]), int(k[1])) for k in self.records
                               if k[3] == mixture and k[5] == method})
        return set.intersection(*groups) if groups else set()

    def pair(self, left, right, group='A', metric='AP', bootstrap=True, folds=None):
        mixes = GROUPS.get(group, (group,))
        selected = self.folds((left, right), mixes) if folds is None else set(folds)
        cache_key = (left, right, tuple(mixes), metric, bootstrap, tuple(sorted(selected)))
        if cache_key in self._pairs:
            return self._pairs[cache_key]
        rows = []
        for key, a in sorted(self.records.items()):
            split, fold, evalset, mixture, aseed, method = key
            if method != left or mixture not in mixes or (split, fold) not in selected:
                continue
            other = (split, fold, evalset, mixture, aseed, right)
            if other not in self.records:
                raise ValueError('Missing paired method at an evaluable fold')
            b = self.records[other]
            qa, qb = np.asarray(a['q']), np.asarray(b['q'])
            if set(qa.tolist()) != set(qb.tolist()):
                raise ValueError('Paired methods have different query sets')
            ib = {int(q): i for i, q in enumerate(qb)}
            order = [ib[int(q)] for q in qa]
            if not np.array_equal(np.asarray(a['qid']), np.asarray(b['qid'])[order]):
                raise ValueError('Paired methods have different query identities')
            d = metric_values(a, metric) - metric_values(b, metric)[order]
            rows.extend((mixture, q, pid, value) for q, pid, value in zip(qa, a['qid'], d))
        result = aggregate_rows(rows, bootstrap)
        result.update(n_folds=len(selected), folds=sorted(selected))
        self._pairs[cache_key] = result
        return result

    def linear(self, coefficients, group='A', metric='AP', bootstrap=True):
        methods = tuple(coefficients)
        mixes = GROUPS.get(group, (group,))
        folds = self.folds(methods, mixes)
        rows = []
        anchor = methods[0]
        for key, first in sorted(self.records.items()):
            split, fold, evalset, mixture, aseed, method = key
            if method != anchor or mixture not in mixes or (split, fold) not in folds:
                continue
            q = np.asarray(first['q']); pid = np.asarray(first['qid'])
            value = np.zeros(len(q), dtype=np.float64)
            for name, coefficient in coefficients.items():
                record = self.records[(split, fold, evalset, mixture, aseed, name)]
                if not np.array_equal(record['q'], q) or not np.array_equal(record['qid'], pid):
                    raise ValueError('Factorial query alignment mismatch')
                value += coefficient * metric_values(record, metric)
            rows.extend((mixture, x, y, z) for x, y, z in zip(q, pid, value))
        result = aggregate_rows(rows, bootstrap)
        result.update(n_folds=len(folds))
        return result


def q1_seed(data, dq='QE+DQ~R1', main='QE+M~R1'):
    folds = data.folds((dq, main, 'QE-DBA'), A + B)
    gain = data.pair(dq, main, 'A', 'AP', folds=folds)
    cost = data.pair(dq, main, 'A', 'R10', folds=folds)
    safety_ap = data.pair(dq, 'QE-DBA', 'B', 'AP', folds=folds)
    safety_r1 = data.pair(dq, 'QE-DBA', 'B', 'R1', folds=folds)
    safety_diff = data.pair(dq, main, 'B', 'AP', folds=folds)
    evaluable = len(folds) >= 8
    dg, dc = gain['mean'], cost['mean']
    positive = {'a': 0, 'b': 0}
    for fold in sorted(folds):
        positive['a'] += data.pair(dq, main, 'A', 'AP', False, [fold])['mean'] > 0
        positive['b'] += data.pair(dq, main, 'A', 'R10', False, [fold])['mean'] > 0
    safety = (safety_ap['mean'] is not None and safety_ap['mean'] >= -0.30 and
              safety_r1['mean'] >= -0.30 and safety_diff['mean'] >= -0.10)
    threshold = math.ceil(0.7 * len(folds))
    a = bool(evaluable and dg >= 0.30 and gain['lo'] > 0 and dc >= -0.10 and positive['a'] >= threshold)
    b = bool(evaluable and dc >= 0.30 and cost['lo'] > 0 and dg >= -0.10 and positive['b'] >= threshold)
    nonharm = bool(evaluable and dg >= -0.30 and dc >= -0.30 and safety)
    return dict(evaluable=evaluable, reason=None if evaluable else '可评估折 < 8',
                passed=bool((a or b) and safety), condition_a=a, condition_b=b,
                passed_via=[x for x, yes in (('a', a and safety), ('b', b and safety)) if yes],
                wording_b=B_WORDING if b and safety else None, rgbnt_nonharm=nonharm,
                delta_G=gain, delta_C=cost, B_safe=safety,
                B_safety=dict(dmAP=safety_ap, dR1=safety_r1, relative_main_dmAP=safety_diff),
                n_folds=len(folds), positive_folds=positive, required_positive_folds=threshold)


def descriptive_comparison(data, dq, main):
    values = q1_seed(data, dq, main)
    return {**{key: values[key] for key in ('delta_G', 'delta_C', 'B_safety', 'n_folds',
                                           'positive_folds', 'evaluable', 'reason')},
            'label': '只报告，不判定'}


def curve_points(data, prefix, folds=None):
    """Curve methods deliberately use cell means and carry no intervals."""
    selected = None if folds is None else set(folds)
    rows = [r for r in data.cells if r['mixture'] in A and
            (selected is None or (int(r['split']), int(r['fold'])) in selected)]
    methods = sorted({r['method'] for r in rows if r['method'].startswith(prefix) and
                      ((',' in r['method']) == (prefix != 'QE+OrcE@'))})
    points = [(0.0, 0.0)]
    for method in methods:
        group_values = []
        for mixture in A:
            left = {(int(r['split']), int(r['fold']), r['evalset'], int(r['aseed'])): r
                    for r in rows if r['mixture'] == mixture and r['method'] == method}
            right = {(int(r['split']), int(r['fold']), r['evalset'], int(r['aseed'])): r
                     for r in rows if r['mixture'] == mixture and r['method'] == 'QE-DBA'}
            if not left or set(left) != set(right):
                break
            group_values.append((np.mean([float(left[k]['mAP']) - float(right[k]['mAP']) for k in left]),
                                 np.mean([float(left[k]['R10']) - float(right[k]['R10']) for k in left])))
        if len(group_values) == len(A):
            gain, cost = np.mean(group_values, axis=0)
            points.append((max(0.0, -float(cost)), float(gain)))
    return points


def q2_seed(data, prefixes=('QE+M@', 'QE+DQ@')):
    from tools.p4.r20.calib import s2_statistic
    def available(prefix):
        return {(int(r['split']), int(r['fold'])) for r in data.cells
                if r['method'].startswith(prefix) and ',' in r['method']}
    folds = available(prefixes[0]) | available(prefixes[1])
    def parameters(method):
        return tuple(map(float, method.split('@', 1)[1].split(',')))
    # Selection tables retain every requested lambda/eta point even if a point
    # disappears entirely from the evaluation CSV. Synthetic in-memory callers
    # without those tables use the common cohort's observed parameter union.
    expected_grid = {(float(point['lambda']), float(point['eta']))
                     for row in data.selections for point in row.get('r20_table', ())}
    if not expected_grid:
        expected_grid = {parameters(row['method']) for row in data.cells
                         if row['method'].startswith(prefixes) and ',' in row['method']}
    per_fold = []
    incomplete = []
    for fold in sorted(folds):
        rows = [row for row in data.cells if (int(row['split']), int(row['fold'])) == fold
                and row['mixture'] in A]
        baseline = [{(row['evalset'], int(row['aseed'])) for row in rows
                     if row['method'] == 'QE-DBA' and row['mixture'] == mixture} for mixture in A]
        complete = bool(expected_grid and baseline[0]) and all(keys == baseline[0] for keys in baseline)
        for prefix in prefixes:
            for mixture in A:
                points = collections.defaultdict(list)
                for row in rows:
                    if row['mixture'] == mixture and row['method'].startswith(prefix) and ',' in row['method']:
                        points[parameters(row['method'])].append((row['evalset'], int(row['aseed'])))
                # An existing method name is insufficient: every point must
                # have all baseline assignment cells, in both signal families.
                complete &= (set(points) == expected_grid and all(
                    len(keys) == len(set(keys)) and set(keys) == baseline[0] for keys in points.values()))
        if not complete:
            incomplete.append(dict(split=fold[0], fold=fold[1], reason='曲线网格或配对分配单元不完整'))
            continue
        m = curve_points(data, prefixes[0], [fold]); dq = curve_points(data, prefixes[1], [fold])
        per_fold.append(dict(split=fold[0], fold=fold[1], **s2_statistic(m, dq)))
    valid_folds = {(r['split'], r['fold']) for r in per_fold}
    result = s2_statistic(curve_points(data, prefixes[0], valid_folds),
                          curve_points(data, prefixes[1], valid_folds))
    evaluable = len(valid_folds) >= 8
    positive = sum(row['S2'] > 0 for row in per_fold)
    result.update(evaluable=evaluable, reason=None if evaluable else '可评估折 < 8',
                  n_folds=len(valid_folds), positive_folds=positive,
                  required_positive_folds=math.ceil(0.8 * len(valid_folds)), per_fold=per_fold, incomplete_folds=incomplete,
                  passed=bool(evaluable and result['S2'] >= 0.30 and positive >= math.ceil(0.8 * len(valid_folds))))
    return result


def reliability(signal, target):
    signal, target = np.asarray(signal, float), np.asarray(target, float)
    if signal.shape != target.shape or not np.isfinite(signal).all() or not np.isfinite(target).all():
        raise ValueError('Invalid reliability arrays')
    if np.any((signal < 0) | (signal > 1)):
        raise ValueError('Gate probabilities must lie in [0,1]')
    bins = np.minimum((signal * 10).astype(int), 9)
    table, ece = [], 0.0
    for b in range(10):
        mask = bins == b
        if not mask.any():
            continue
        pred, true = float(signal[mask].mean()), float(target[mask].mean())
        ece += mask.mean() * abs(pred - true)
        table.append(dict(bin=b, lower=b / 10, upper=(b + 1) / 10, n=int(mask.sum()), prediction=pred, target=true))
    return dict(ECE=float(ece), bins=table)


def q3_fold(items, fitrows):
    from scipy.stats import spearmanr
    from sklearn.isotonic import IsotonicRegression
    from sklearn.metrics import roc_auc_score
    e = np.asarray(items.get('E', []), bool)
    u = np.asarray(items.get('u', []), float)[e]
    m = np.asarray(items.get('r_M', []), float)[e]
    dq = np.asarray(items.get('r_DQ', []), float)[e]
    reason = ('行数 < 20' if len(u) < 20 else
              '非有限变量' if not all(np.isfinite(x).all() for x in (u, m, dq)) else
              '常数变量' if any(np.std(x) < 1e-12 for x in (u, m, dq)) else
              'u 不同取值 < 5' if len(np.unique(u)) < 5 else None)
    result = dict(evaluable=reason is None, reason=reason, n_rows=len(u),
                  rho_M=None, rho_DQ=None, delta_rho=None)
    if reason is None:
        rho_m, rho_dq = float(spearmanr(m, u).statistic), float(spearmanr(dq, u).statistic)
        result.update(rho_M=rho_m, rho_DQ=rho_dq, delta_rho=rho_dq - rho_m)
    # Spearman eligibility does not decide eligibility of the descriptive
    # diagnostics: short, discrete, or constant signals still have a raw MSE,
    # reliability diagram, and (with both target classes) an AUC.
    labels = u >= 0.5
    finite_target = bool(len(u) and np.isfinite(u).all())
    mse, auc, auc_reasons, reliability_tables = {}, {}, {}, {}
    fit_u = np.asarray(fitrows.get('u', []), float)
    for name, signal, fit_column in (('M', m, 'r_M_fit'), ('DQ', dq, 'r_DQ_fit')):
        finite = finite_target and np.isfinite(signal).all()
        auc_reason = ('无评估行' if not len(u) else '非有限变量' if not finite else
                      '单类' if len(np.unique(labels)) < 2 else None)
        auc[name] = float(roc_auc_score(labels, signal)) if auc_reason is None else None
        auc_reasons[name] = auc_reason
        mse['raw_' + name] = float(np.mean((signal - u) ** 2)) if finite else None
        reliability_tables[name] = reliability(signal, u) if finite else None
        fit_signal = np.asarray(fitrows.get(fit_column, []), float)
        valid = np.isfinite(fit_u) & np.isfinite(fit_signal)
        if finite and valid.any():
            model = IsotonicRegression(out_of_bounds='clip').fit(fit_signal[valid], fit_u[valid])
            mse['isotonic_' + name] = float(np.mean((model.predict(signal) - u) ** 2))
        else:
            mse['isotonic_' + name] = None
    affine = None
    mse['affine_M'] = None
    if finite_target and np.isfinite(m).all():
        coefficients = np.linalg.lstsq(np.c_[np.ones(len(m)), m], u, rcond=None)[0]
        mse['affine_M'] = float(np.mean((coefficients[0] + coefficients[1] * m - u) ** 2))
        affine = dict(intercept=float(coefficients[0]), slope=float(coefficients[1]), label='不可部署参考')
    reasons = [value for value in auc_reasons.values() if value is not None]
    result.update(AUC_M=auc['M'], AUC_DQ=auc['DQ'],
                  AUC_difference=auc['DQ'] - auc['M'] if not reasons else None,
                  AUC_reason='；'.join(dict.fromkeys(reasons)) if reasons else None,
                  AUC_reasons=auc_reasons, MSE=mse, affine=affine,
                  reliability_M=reliability_tables['M'], reliability_DQ=reliability_tables['DQ'])
    return result


def subset_columns(columns, mask):
    return {key: np.asarray(value)[mask] for key, value in columns.items()}


def q3_seed(data):
    columns = data.items
    per_fold = []
    if columns:
        folds = sorted(set(zip(map(int, columns['split']), map(int, columns['fold']))))
        for split, fold in folds:
            mask = (np.asarray(columns['split']) == split) & (np.asarray(columns['fold']) == fold)
            fm = ((np.asarray(data.fitrows.get('split', [])) == split) &
                  (np.asarray(data.fitrows.get('fold', [])) == fold))
            row = q3_fold(subset_columns(columns, mask), subset_columns(data.fitrows, fm))
            per_fold.append(dict(split=split, fold=fold, **row))
    valid = [x for x in per_fold if x['evaluable']]
    mean = float(np.mean([x['delta_rho'] for x in valid])) if valid else None
    evaluable = len(valid) >= 8
    positive = sum(row['delta_rho'] > 0 for row in valid)
    return dict(evaluable=evaluable, reason=None if evaluable else '可评估折 < 8',
                n_folds=len(valid), n_NA=len(per_fold) - len(valid), mean_delta_rho=mean,
                positive_folds=positive, required_positive_folds=math.ceil(0.8 * len(valid)),
                passed=bool(evaluable and mean >= 0.10 and positive / len(valid) >= 0.8), per_fold=per_fold)


def choose_route(q1, q2, q3, rgbnt_harm=False):
    def passed(value):
        return bool(value.get('evaluable', True) and value.get('passed', False))
    route = ('P1-full' if passed(q1) else 'P1-cal' if passed(q2) else
             'stop' if passed(q3) else 'P1-inputs')
    notes = [name + '不可评估：' + str(value.get('reason', ''))
             for name, value in (('Q1', q1), ('Q2', q2), ('Q3', q3)) if not value.get('evaluable', True)]
    if rgbnt_harm:
        notes.append('(RGBNT有损)')
    return dict(route=route, notes=notes, display=route + ('；' + '；'.join(notes) if notes else ''))


def truth_factorial(data):
    m, e, aa, o = 'QE+M', 'QE+OrcE', 'QE+OrcA', 'QE+Orc'
    coefficients = {
        'gate_at_main_association': {e: 1, m: -1},
        'gate_at_oracle_association': {o: 1, aa: -1},
        'association_at_main_gate': {aa: 1, m: -1},
        'association_at_oracle_gate': {o: 1, e: -1},
        'interaction': {o: 1, aa: -1, e: -1, m: 1},
        'symmetric_gate': {e: .5, m: -.5, o: .5, aa: -.5},
        'symmetric_association': {aa: .5, m: -.5, o: .5, e: -.5},
    }
    return dict(note=TRUTH_NOTE, contrasts={name: {metric: data.linear(weights, 'A', metric)
                                                for metric in ('AP', 'R10')}
                                           for name, weights in coefficients.items()})


def contribution_factorial(data, method):
    wc, cc, base = method + '-wc', method + '-cc', 'QE-DBA'
    coefficients = {
        'wrong_contribution_effect': {method: 1, wc: -1},
        'correct_contribution_effect': {method: 1, cc: -1},
        'wrong_alone': {cc: 1, base: -1},
        'correct_alone': {wc: 1, base: -1},
        'interaction': {method: 1, wc: -1, cc: -1, base: 1},
    }
    return dict(note=WC_NOTE, contrasts={name: {group: {metric: data.linear(weights, group, metric)
                                                      for metric in ('AP', 'R5', 'R10')}
                                               for group in GROUPS}
                                           for name, weights in coefficients.items()})


def metric_diagnostics(data, methods=None):
    result = {}
    methods = sorted({k[5] for k in data.records}) if methods is None else methods
    for method in methods:
        result[method] = {}
        for group, mixes in GROUPS.items():
            values = {metric: data.pair(method, 'QE-DBA', group, metric) for metric in METRICS}
            diag = [r for r in data.diagnostics if r.get('method') == method and r.get('mixture') in mixes]
            fields = {}
            for field in ('coverage', 'wrong_mass', 'leak', 'mass_correct', 'mass_wrong'):
                per_mix = []
                for mix in mixes:
                    numbers = [float(r[field]) for r in diag if r['mixture'] == mix and field in r and r[field] not in ('', None)]
                    numbers = [x for x in numbers if np.isfinite(x)]
                    if numbers:
                        per_mix.append(float(np.mean(numbers)))
                fields[field] = float(np.mean(per_mix)) if per_mix else None
            result[method][group] = dict(metrics=values, diagnostics=fields)
    return result


def top_protection(data):
    result = {}
    for method in ('QE+M', 'QE+DQ', 'QE+Const'):
        result[method] = {}
        for group in GROUPS:
            result[method][group] = {}
            for metric in ('AP', 'mINP'):
                original = data.pair(method, 'QE-DBA', group, metric, False)['mean']
                protected = data.pair(method + '|top10', 'QE-DBA', group, metric, False)['mean']
                result[method][group][metric] = dict(original=original, protected=protected,
                    retained_fraction=None if original in (None, 0) or protected is None else protected / original)
    return result


def gate_summary(gates, gate_x=False):
    gates = [dict(r, **{key: r.get(key, r.get('timings', {}).get(alias)) for key, alias in
             (('u_label_seconds', 'u_seconds'), ('dq_fit_seconds', 'dq_fit_seconds'),
              ('src2N_fit_seconds', 'src2N_fit_seconds'))}) for r in gates]
    result = dict(n_fits=len(gates), unfit=sum(r.get('dq_status') == 'unfit' for r in gates), selections={})
    for field in ('mean_u', 'mean_u_given_E1', 'E_rate', 'selfcheck_max_abs',
                  'u_label_seconds', 'dq_fit_seconds', 'src2N_fit_seconds'):
        values = [float(r[field]) for r in gates if r.get(field) is not None and np.isfinite(r[field])]
        result[field] = dict(mean=float(np.mean(values)), min=float(np.min(values)), max=float(np.max(values))) if values else None
    methods = ('QE+M~R1', 'QE+DQ~R1', 'QE+M~R2', 'QE+DQ~R2')
    if gate_x:
        methods += P1_METHODS[2:]
        result['dqX_unfit'] = sum(r.get('dqX_status') == 'unfit' for r in gates)
        for name in ('srcX_fit_seconds', 'dqX_fit_seconds'):
            seconds = [float(row['timings'][name]) for row in gates]
            result[name] = dict(total=sum(seconds), mean=float(np.mean(seconds))) if seconds else None
    for method in methods:
        values = []
        for row in gates:
            selections = row.get('r20_selection', row.get('calibration', {}))
            signal, rule = method.split('+', 1)[1].split('~')
            selected = selections.get(method, selections.get(signal, {}).get(rule))
            if selected:
                values.append(selected)
        result['selections'][method] = dict(n=len(values), infeasible=sum(not x.get('feasible', False) for x in values),
            distribution=dict(collections.Counter(f"{x.get('lambda')},{x.get('eta')}" for x in values)))
    ratios = [float(r['dq_fit_seconds']) / float(r['src2N_fit_seconds']) for r in gates
              if r.get('dq_fit_seconds') is not None and r.get('src2N_fit_seconds', 0) > 0]
    result['dq_to_src2N_fit_ratio'] = float(np.mean(ratios)) if ratios else None
    return result


def gate_probability(rows, gate, head='src2N', replacements=None):
    from scipy.special import expit
    replacements = replacements or {}
    raw = np.column_stack([np.full(len(rows['E']), replacements[name]) if name in replacements else
                           np.asarray(rows[name], float) for name in ('f1F', 'delta', 'kappa', 'pI')])
    standard = gate.get('standardization', gate)
    mu = np.r_[np.asarray(standard['mu_x'], float).reshape(-1), np.asarray(standard['mu_c2'], float).reshape(-1)]
    sd = np.r_[np.asarray(standard['sd_x'], float).reshape(-1), np.asarray(standard['sd_c2'], float).reshape(-1)]
    model = gate[head]
    coefficient = np.asarray(model['coef'], float).reshape(-1)
    intercept = float(np.asarray(model['intercept'], float).reshape(-1)[0])
    if mu.shape != (4,) or sd.shape != (4,) or coefficient.shape != (4,) or np.any(sd <= 0):
        raise ValueError('Gate must retain its four design columns and standardization')
    return expit(((raw - mu) / sd) @ coefficient + intercept)


CAMERA_VARIANTS = ((), ('kappa',), ('pI',), ('delta',), ('f1F',),
                   ('kappa', 'pI'), ('f1F', 'delta'), ('kappa', 'pI', 'f1F', 'delta'))
CAMERA_CONFIGS = tuple('original' if not names else '+'.join(names) for names in CAMERA_VARIANTS)
CAMERA_NOTE = '只描述，不作方法结论'


def camera_reading(mean_r):
    """Supplement 1: classify changes of seed-level, equal-fold mean r."""
    if not mean_r or any(mean_r.get(name) is None for name in CAMERA_CONFIGS):
        return '开发集不可识别'
    delta = {name: mean_r[name] - mean_r['original'] for name in CAMERA_CONFIGS}
    if delta['kappa'] >= .30 and delta['delta'] < .10:
        return 'κ̂ 主导'
    if delta['delta'] >= .30 and delta['kappa'] < .10:
        return 'Δ 主导'
    if (all(delta[name] < .30 for name in ('kappa', 'pI', 'delta', 'f1F')) and
            any(delta[name] >= .30 for name in ('kappa+pI', 'f1F+delta', 'kappa+pI+f1F+delta'))):
        return '共同作用'
    return '其他'


def camera_gallery_context(items, camhomo=()):
    """One gal_ctx2 value per gallery, including galleries without IR rows."""
    galleries = {}
    if items:
        for i in range(len(items.get('E', ()))):
            key = (int(items['split'][i]), int(items['fold'][i]), str(items['evalset'][i]),
                   str(items['mixture'][i]), int(items['aseed'][i]))
            value = (float(items['kappa'][i]), float(items['pI'][i]))
            if key in galleries and galleries[key] != value:
                raise ValueError('Context differs within one evaluation gallery')
            galleries[key] = value
    for row in camhomo:
        if row.get('kappa') in (None, '') or row.get('pI') in (None, ''):
            continue
        key = (int(row['split']), int(row['fold']), str(row['evalset']), str(row['mixture']), int(row['aseed']))
        value = (float(row['kappa']), float(row['pI']))
        if not np.isfinite(value).all():
            continue
        if key in galleries and galleries[key] != value:
            raise ValueError('Items and camhomo gallery contexts disagree')
        galleries[key] = value
    return galleries


def camera_fold_eligible(camhomo, split, fold):
    counts = [int(float(row['n_bothcam_ids'])) for row in camhomo
              if (int(row['split']), int(row['fold'])) == (split, fold)
              and row.get('n_bothcam_ids') not in (None, '')]
    return min(counts) >= 3 if counts else None


def camera_attribution(items, gates, camhomo=()):
    """Supplement 1: eight replacements per fit, Mcam mixture and gate."""
    result = []
    if not items:
        return result
    galleries = camera_gallery_context(items, camhomo)
    for gate in gates:
        split, fold = int(gate['split']), int(gate['fold'])
        base = (np.asarray(items['split']) == split) & (np.asarray(items['fold']) == fold)
        source = base & np.isin(items['mixture'], A)
        positive = source & np.asarray(items['E'], bool)
        contexts = [value for key, value in galleries.items() if key[:2] == (split, fold) and key[3] in A]
        reason = ('样本不足' if camera_fold_eligible(camhomo, split, fold) is False else
                  'A 组无 E=1 行' if not positive.any() else
                  'A 组无图库上下文' if not contexts else None)
        replacement = None
        if reason is None:
            replacement = {name: float(np.asarray(items[name])[positive].mean()) for name in ('f1F', 'delta')}
            replacement.update(dict(zip(('kappa', 'pI'), np.mean(contexts, axis=0))))
        for mix in ('Mcam1', 'Mcam2'):
            mask = base & (np.asarray(items['mixture']) == mix)
            if not mask.any():
                continue
            entry = dict(split=split, fold=fold, mixture=mix, n_rows=int(mask.sum()),
                         status='开发集不可识别' if reason else 'ok', reason=reason,
                         replacement_values=replacement, n_context_galleries=len(contexts), heads={})
            if reason:
                result.append(entry)
                continue
            rows = subset_columns(items, mask)
            for head, column in (('src2N', 'r_M'), ('dq', 'r_DQ')):
                if gate.get(head) is None:
                    entry['heads'][head] = dict(status='开发集不可识别', reason='门控未拟合')
                    continue
                values = {}
                for names, config in zip(CAMERA_VARIANTS, CAMERA_CONFIGS):
                    probabilities = gate_probability(rows, gate, head, {name: replacement[name] for name in names})
                    values[config] = float(probabilities.mean())
                    if not names and not np.allclose(probabilities, np.asarray(rows[column], float), atol=1e-9, rtol=0):
                        raise ValueError('Stored gate probabilities disagree with coefficients')
                entry['heads'][head] = dict(status='ok', mean_r=values)
            result.append(entry)
    return result


def camera_support(items, gates, camhomo, attribution):
    """Supplement 1: gallery-weighted conditions and per-seed conclusions."""
    galleries = camera_gallery_context(items, camhomo)
    eligible = {(int(gate['split']), int(gate['fold'])) for gate in gates
                if camera_fold_eligible(camhomo, int(gate['split']), int(gate['fold'])) is True}
    b_context = [value[0] for key, value in galleries.items() if key[3] in B]
    kappa_b = float(np.median(b_context)) if b_context else None
    b_z = [float(row['z']) for row in camhomo if row['mixture'] in B and row.get('flag') == 'ok'
           and row.get('z') not in (None, '') and np.isfinite(float(row['z']))]
    z_b = float(np.median(b_z)) if b_z else None
    summaries, support, csv_rows = [], [], []
    for mix in ('Mcam1', 'Mcam2'):
        fits = [row for row in attribution if row['mixture'] == mix and (row['split'], row['fold']) in eligible]
        mean_by_head = {}
        readings = {}
        for head, column in (('src2N', 'r_M'), ('dq', 'r_DQ')):
            valid = [row for row in fits if row.get('status') == 'ok' and row['heads'].get(head, {}).get('status') == 'ok']
            means = {config: float(np.mean([row['heads'][head]['mean_r'][config] for row in valid]))
                     for config in CAMERA_CONFIGS} if valid else {}
            readings[column] = camera_reading(means)
            mean_by_head[column] = means
            summaries.append(dict(mixture=mix, gate=column, n_eval_folds=len(valid),
                                  mean_r=means, reading=readings[column],
                                  increases={key: value - means['original'] for key, value in means.items()}))
            for row in valid:
                csv_rows.extend(dict(mixture=mix, gate=column, split=row['split'], fold=row['fold'],
                                     config=config, n_rows=row['n_rows'], mean_r=row['heads'][head]['mean_r'][config])
                                for config in CAMERA_CONFIGS)
        mcam_context = [value[0] for key, value in galleries.items() if key[:2] in eligible and key[3] == mix]
        kappa_mcam = float(np.mean(mcam_context)) if mcam_context else None
        mcam_rows = [row for row in camhomo if row['mixture'] == mix and
                     (int(row['split']), int(row['fold'])) in eligible]
        insufficient = float(np.mean([row.get('flag') == 'insufficient' for row in mcam_rows])) if mcam_rows else None
        cond1 = readings['r_M'] in ('κ̂ 主导', '共同作用') if mean_by_head['r_M'] else None
        cond2 = kappa_mcam >= kappa_b if kappa_mcam is not None and kappa_b is not None else None
        cond3 = z_b >= 2 and insufficient == 1.0 if z_b is not None and insufficient is not None else None
        missing = (['可评估折为 0'] if not eligible else [])
        if kappa_b is None: missing.append('B 组无图库 κ̂')
        if z_b is None: missing.append("B 组无 flag='ok' 的有效 z；条件 3 为 NA")
        if insufficient is None: missing.append('Mcam 无可评估图库')
        verdict = ('开发集不可识别' if not eligible or cond1 is None else
                   '开发集支持' if cond1 and cond2 and cond3 else '不支持')
        support.append(dict(mixture=mix, reading_M=readings['r_M'], reading_DQ=readings['r_DQ'],
            kappa_mcam_mean=kappa_mcam, kappa_B_median=kappa_b, zB_median=z_b,
            mcam_insufficient_frac=insufficient, cond1=cond1, cond2=cond2, cond3=cond3,
            verdict=verdict, n_eval_folds=len(eligible),
            unmet_conditions=[name for name, value in (('cond1', cond1), ('cond2', cond2), ('cond3', cond3)) if value is not True],
            reasons=missing))
    passed = [row['mixture'] for row in support if row['verdict'] == '开发集支持']
    seed_verdict = ('开发集不可识别' if not eligible else '开发集支持' if len(passed) == 2 else
                    f'部分支持（仅 {passed[0]}）' if len(passed) == 1 else '不支持')
    return dict(attribution_summary=summaries, attribution_rows=csv_rows, support=support,
                seed_verdict=seed_verdict, supported_mixtures=passed, note=CAMERA_NOTE)


def camera_diagnostics(data, gate_x=False, assoc=False):
    rows = data.camhomo
    result = dict(n_bothcam_ids=[int(float(r['n_bothcam_ids'])) for r in rows if r.get('n_bothcam_ids') not in (None, '')],
                  mixtures={}, Mcam={}, attribution=camera_attribution(data.items, data.gates, data.camhomo))
    result.update(camera_support(data.items, data.gates, data.camhomo, result['attribution']))
    for mixture in sorted({r['mixture'] for r in rows}):
        selected = [r for r in rows if r['mixture'] == mixture]
        row = {}
        aliases = {'h': ('h', 'h_I'), 'h_within': ('h_within',), 'h_cross': ('h_cross',), 'z': ('z',)}
        for name, candidates in aliases.items():
            numbers = [float(r[next(k for k in candidates if k in r)]) for r in selected if any(k in r for k in candidates)]
            numbers = [x for x in numbers if np.isfinite(x)]
            row[name] = float(np.mean(numbers)) if numbers else None
        row['insufficient_fraction'] = float(np.mean([r.get('flag') == 'insufficient' for r in selected]))
        result['mixtures'][mixture] = row
    for mixture in ('Mcam1', 'Mcam2'):
        available = [r for r in rows if r['mixture'] == mixture]
        good = {(int(r['split']), int(r['fold'])) for r in available if int(float(r.get('n_bothcam_ids', 0))) >= 3}
        bad = sorted({(int(r['split']), int(r['fold'])) for r in available} - good)
        result['Mcam'][mixture] = dict(insufficient_folds=bad, label='样本不足' if not good else 'ok', methods={})
        for method in ('QE+M', 'QE+DQ', 'QE+Const') + (P1_METHODS if gate_x else ()) + (ASSOC_METHODS if assoc else ()):
            selected_diag = [r for r in data.diagnostics if r['method'] == method and r['mixture'] == mixture
                             and (int(r['split']), int(r['fold'])) in good]
            quality = {}
            for name in ('coverage', 'wrong_mass', 'leak', 'mass_correct', 'mass_wrong'):
                values = [float(r[name]) for r in selected_diag if r.get(name) not in ('', None)]
                values = [v for v in values if np.isfinite(v)]
                quality[name] = float(np.mean(values)) if values else None
            result['Mcam'][mixture]['methods'][method] = dict(
                metrics={metric: data.pair(method, 'QE-DBA', mixture, metric, folds=good) for metric in METRICS},
                quality=quality)
    return result


def selection_ties(data):
    """Supplement 2: retain every fit where the 1e-12 tie rule took effect."""
    rows = []
    for row in data.selections:
        if not row.get('tie_triggered', row.get('r20_tie_triggered', False)):
            continue
        rows.append(dict(split=int(row['split']), fold=int(row['fold']), method=row['method'],
                         objective=row.get('tie_objective', row.get('r20_tie_objective')),
                         candidates=row.get('tie_candidates', row.get('r20_tie_candidates', []))))
    return sorted(rows, key=lambda row: (row['split'], row['fold'], row['method']))


def seed_diagnostics(data):
    from tools.p4.r20.calib import s2_statistic
    main_curve = curve_points(data, 'QE+M@')
    return dict(metrics=metric_diagnostics(data), truth=truth_factorial(data),
                contribution={method: contribution_factorial(data, method) for method in ('QE+M', 'QE+DQ')},
                oracle_curves={prefix: dict(label='不可部署参考', **s2_statistic(main_curve, curve_points(data, prefix)))
                               for prefix in ('QE+OrcU@', 'QE+OrcE@')},
                lossdecomp=dict(note='描述性，无写作门槛', rows=data.lossdecomp,
                                by_method_K=loss_summary(data.lossdecomp)),
                top10=top_protection(data), gates=gate_summary(data.gates), cameras=camera_diagnostics(data),
                resources=data.units)


def loss_summary(rows):
    grouped = collections.defaultdict(list)
    for row in rows:
        grouped[(row['method'], int(row['K']))].append(row)
    result = {}
    for (method, k), group in sorted(grouped.items()):
        value = dict(n_records=len(group), count_scope='split/fold/aseed 记录计数')
        for name in ('lost_count', 'gained_count', 'k1_count', 'e1', 'e2', 'e3', 'e4'):
            value[name] = sum(int(float(row.get(name, 0))) for row in group)
        for prefix in ('', 'e1_', 'e2_', 'e3_', 'e4_'):
            weight = prefix + 'n_ir_entrants'
            value[weight] = sum(int(float(row.get(weight, 0))) for row in group)
            for field in ('mean_u', 'mean_corr', 'mean_wrong'):
                key = prefix + field
                pairs = [(float(row.get(key, 'nan')), int(float(row.get(weight, 0)))) for row in group]
                pairs = [(x, n) for x, n in pairs if np.isfinite(x) and n > 0]
                value[key] = sum(x * n for x, n in pairs) / sum(n for _, n in pairs) if pairs else None
        result[f'{method}|K{k}'] = value
    return result


def one(directory, pattern, optional=False):
    paths = sorted(Path(directory).glob(pattern))
    if pattern.endswith('_cells.csv') and not pattern.endswith('_diag_cells.csv'):
        paths = [p for p in paths if not p.name.endswith('_diag_cells.csv')]
    if optional and not paths:
        return None
    if len(paths) != 1:
        raise ValueError(f'{directory}: expected one {pattern}, got {len(paths)}')
    return paths[0]


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def read_columns(path, required):
    with np.load(path, allow_pickle=False) as archive:
        missing = set(required) - set(archive.files)
        if missing:
            raise ValueError(f'{path}: missing columns {sorted(missing)}')
        values = {key: archive[key] for key in archive.files}
    if any(value.ndim != 1 for value in values.values()) or len({len(value) for value in values.values()}) != 1:
        raise ValueError(f'{path}: expected aligned one-dimensional columns')
    return values


def concatenate_columns(tables):
    if not tables:
        return {}
    keys = set(tables[0])
    if any(set(table) != keys for table in tables):
        raise ValueError('Column schema differs between development units')
    return {key: np.concatenate([table[key] for table in tables]) for key in sorted(keys)}


def check_gate_x_unit(gates, selections, cells, records):
    by_fold = {(row['split'], row['fold']): row for row in gates}
    choices = {(row['split'], row['fold'], row['method']): row for row in selections}
    groups = collections.defaultdict(set)
    for key in cells:
        groups[key[:-1]].add(key[-1])
    if len(by_fold) != len(gates) or set(by_fold) != {key[:2] for key in groups}:
        raise ValueError('P1 gate fits do not match evaluation folds')
    expected_by_fold = {}
    for fold, gate in by_fold.items():
        fitted = gate.get('dqX_status') == 'fit'
        if gate.get('design_columns_X') != [0, 5, 2, 6, 7] or gate.get('dqX_status') not in ('fit', 'unfit'):
            raise ValueError('Invalid P1 gate design or status')
        if (gate.get('dqX') is not None) != fitted or 'dqX_selfcheck_max_abs' not in gate:
            raise ValueError('Invalid P1 DQX fit record')
        if not {'srcX_fit_seconds', 'dqX_fit_seconds'} <= gate['timings'].keys():
            raise ValueError('Missing P1 gate fit timings')
        for head in ('srcX', 'dqX') if fitted else ('srcX',):
            model = gate.get(head)
            if not model or np.shape(model['coef']) != (1, 7) or np.shape(model['intercept']) != (1,):
                raise ValueError('Invalid P1 gate coefficient shape')
        def grid(choice):
            return {(float(row['lambda']), float(row['eta'])) for row in choice.get('r20_table', ())}
        points = grid(choices.get((*fold, 'QE+M~R1'), {}))
        if not points:
            raise ValueError('Missing P1 reference selection grid')
        methods = {name for name in P1_METHODS if fitted or 'DQX' not in name}
        for name in methods & set(P1_METHODS[2:]):
            choice = choices.get((*fold, name), {})
            if not {'tie_triggered', 'tie_objective', 'tie_candidates'} <= choice.keys() or grid(choice) != points:
                raise ValueError('Incomplete P1 selection: ' + str((*fold, name)))
        curves = {f'QE+{signal}@{lam:g},{eta:g}'
                  for signal in (('MX', 'DQX') if fitted else ('MX',)) for lam, eta in points}
        expected_by_fold[fold] = (methods, curves)
    for key, names in groups.items():
        methods, curves = expected_by_fold[key[:2]]
        actual = {name for name in names if name.startswith(('QE+MX', 'QE+DQX'))}
        if actual != methods | curves or any((*key, name) not in records for name in methods):
            raise ValueError('Incomplete P1 cells or per-query methods: ' + str(key))


def read_unit(directory, gate_x=False, assoc=False):
    directory = Path(directory)
    per_path = one(directory, 'r20_*_perq_dev.pkl')
    with per_path.open('rb') as stream:
        envelope = pickle.load(stream)
    if not isinstance(envelope, dict) or not {'meta', 'records'} <= envelope.keys():
        raise ValueError('perq_dev must retain meta and records')
    required_meta = {'tag', 'split_seeds', 'assign_seeds', 'mixes', 'methods', 'script_sha256'}
    if not required_meta <= envelope['meta'].keys():
        raise ValueError('perq_dev metadata is incomplete')
    import re
    if not re.fullmatch('[0-9a-f]{64}', str(envelope['meta']['script_sha256'])):
        raise ValueError('Invalid script SHA256 in perq_dev metadata')
    if envelope['meta'].get('test_mode', False):
        raise ValueError('P0 accepts development records only')
    records = envelope['records']
    expected_assignments = set(map(int, envelope['meta'].get('assign_seeds', ())))
    if expected_assignments:
        boxes = collections.defaultdict(set)
        for key in records:
            if len(key) != 6:
                raise ValueError('perq_dev must include the fold key')
            boxes[key[:4] + (key[5],)].add(int(key[4]))
        if any(values != expected_assignments for values in boxes.values()):
            raise ValueError('Incomplete assignment-seed records')
    cells = read_csv(one(directory, 'r12_*_cells.csv'))
    diag = read_csv(one(directory, 'r12_*_diag_cells.csv'))
    selections = json.loads(one(directory, 'r12_*_selection.json').read_text(encoding='utf-8'))
    if not isinstance(selections, list):
        raise ValueError('selection.json must contain a list')
    by_cell = {}
    for row in cells:
        if row['evalset'].lower().startswith('test'):
            raise ValueError('P0 cannot contain test-mode cells')
        key = (int(row['split']), int(row['fold']), row['evalset'], row['mixture'], int(row['aseed']), row['method'])
        if key in by_cell:
            raise ValueError('Duplicate cells key')
        by_cell[key] = row
    for key, record in records.items():
        if len(key) != 6 or key not in by_cell:
            raise ValueError('perq_dev record has no matching development cell')
        for metric in METRICS:
            column = 'mAP' if metric == 'AP' else metric
            expected = float(metric_values(record, metric).mean())
            if not math.isclose(expected, float(by_cell[key][column]), abs_tol=1e-6, rel_tol=0):
                raise ValueError('Per-query/cell disagreement: ' + str((key, column)))
    item_columns = ITEM_COLUMNS + (('r_MX', 'r_DQX') if gate_x else ())
    fit_columns = FIT_COLUMNS + (('r_MX_fit', 'r_DQX_fit') if gate_x else ())
    items = read_columns(one(directory, 'r20_*_items.npz'), item_columns)
    fitrows = read_columns(one(directory, 'r20_*_fitrows.npz'), fit_columns)
    schema_path = one(directory, 'r20_*schema*.json')
    schema = json.loads(schema_path.read_text(encoding='utf-8'))
    columns = schema.get('columns', schema.get('items', schema)) if isinstance(schema, dict) else schema
    if isinstance(columns, list):
        columns = [x.get('name') if isinstance(x, dict) else x for x in columns]
    if not isinstance(columns, (list, dict)) or not set(item_columns) <= set(columns):
        raise ValueError('Items schema does not describe all required columns')
    if gate_x and (not isinstance(schema, dict) or not set(fit_columns) <= set(schema.get('fitrows_columns', ()))):
        raise ValueError('P1 fitrows schema does not describe all required columns')
    gate_path = one(directory, 'r20_*_gate.json')
    gates = json.loads(gate_path.read_text(encoding='utf-8'))
    if isinstance(gates, dict):
        gates = gates.get('fits', gates.get('records', gates.get('gates')))
    gate_fields = {'split', 'fold', 'dq_status', 'src2N', 'ka', 'dq', 'standardization',
                   'chosen', 'r20_selection', 'n_rows', 'mean_u', 'mean_u_given_E1', 'E_rate',
                   'selfcheck_max_abs', 'timings'}
    if not isinstance(gates, list) or any(not gate_fields <= row.keys() for row in gates):
        raise ValueError('Invalid gate.json fit records')
    for gate in gates:
        if not {'u_seconds', 'dq_fit_seconds', 'src2N_fit_seconds'} <= gate['timings'].keys():
            raise ValueError('Gate fit timings are incomplete')
        if gate['dq_status'] not in ('fit', 'unfit'):
            raise ValueError('P0 requires an enabled DQ fit')
        for name in ('src2N', 'dq'):
            if gate[name] is None and name == 'dq':
                continue
            model = gate[name]
            if np.asarray(model['coef']).shape != (1, 4) or np.asarray(model['intercept']).shape != (1,):
                raise ValueError('Invalid gate coefficient shape')
        standard = gate['standardization']
        if any(np.asarray(standard[key]).shape != (2,) for key in ('mu_x', 'sd_x', 'mu_c2', 'sd_c2')):
            raise ValueError('Invalid gate standardization shape')
        if any(np.any(np.asarray(standard[key], float) <= 0) for key in ('sd_x', 'sd_c2')):
            raise ValueError('Invalid gate standardization scale')
        if gate['dq_status'] == 'fit' and gate['dq'] is None:
            raise ValueError('A fitted DQ head is missing')
    if gate_x:
        check_gate_x_unit(gates, selections, by_cell, records)
    assoc_fits = []
    if assoc:
        assoc_fits = read_assoc_fits(directory, {(int(key[0]), int(key[1])) for key in by_cell})
        check_assoc_unit(assoc_fits, gates, selections, by_cell, diag, records)
    loss_path = one(directory, 'r20_*_lossdecomp.csv')
    loss = read_csv(loss_path)
    with loss_path.open(encoding='utf-8-sig', newline='') as stream:
        loss_columns = csv.DictReader(stream).fieldnames or []
    required_loss = {'split', 'fold', 'evalset', 'mixture', 'aseed', 'method', 'K',
                     'lost_count', 'gained_count', 'k1_count', 'e1', 'e2', 'e3', 'e4',
                     'n_ir_entrants', 'mean_u', 'mean_corr', 'mean_wrong'}
    if not required_loss <= set(loss_columns):
        raise ValueError('Missing loss decomposition columns')
    cam = one(directory, 'r20_*_camhomo.csv', optional=True)
    cameras = read_csv(cam) if cam else []
    manifest_path = directory / 'manifest.json'
    parameters = json.loads(manifest_path.read_text(encoding='utf-8')).get('parameters', {}) if manifest_path.exists() else {}
    dataset = parameters.get('dataset', directory.parent.name)
    if dataset == 'rgbnt' and cam is None:
        raise ValueError('RGBNT development unit has no camera diagnostics')
    seed = parameters.get('train_seed')
    if seed is None:
        import re
        match = re.search(r's(101|102|103)(?:_|$)', directory.name)
        if not match:
            raise ValueError('Training seed must be in the manifest or unit name')
        seed = int(match[1])
    resource_path = directory / 'driver_run_record.json'
    if not resource_path.is_file():
        raise ValueError('Development unit has no resource record')
    resource = json.loads(resource_path.read_text(encoding='utf-8'))
    if not {'wall_seconds', 'peak_rss_bytes'} <= resource.keys():
        raise ValueError('Resource record misses wall_seconds or peak_rss_bytes')
    input_paths = [path for path in directory.iterdir() if path.is_file() and
                   path.suffix in ('.csv', '.json', '.pkl', '.npz')]
    return dict(dataset=dataset, seed=int(seed), records=records, cells=cells, diagnostics=diag,
                items=items, fitrows=fitrows, gates=gates, camhomo=cameras, lossdecomp=loss,
                resource=dict(directory=str(directory), **{k: resource.get(k) for k in ('wall_seconds', 'peak_rss_bytes')}),
                files={str(path): sha256(path) for path in input_paths}, selections=selections, assoc_fits=assoc_fits)


def load_development(root, gate_x=False, assoc=False):
    root = Path(root)
    units = [read_unit(path.parent, gate_x=gate_x, assoc=assoc) for path in sorted(root.rglob('r20_*_perq_dev.pkl'))]
    if not units:
        raise ValueError('No P0 development units')
    grouped = collections.defaultdict(list)
    for unit in units:
        grouped[(unit['dataset'], unit['seed'])].append(unit)
    data = collections.defaultdict(dict)
    for (dataset, seed), group in grouped.items():
        records = {}
        for unit in group:
            if records.keys() & unit['records'].keys():
                raise ValueError('Duplicate global perq_dev key across units')
            records.update(unit['records'])
        data[dataset][seed] = SeedData(records,
            cells=[x for u in group for x in u['cells']], diagnostics=[x for u in group for x in u['diagnostics']],
            items=concatenate_columns([u['items'] for u in group]), fitrows=concatenate_columns([u['fitrows'] for u in group]),
            gates=[x for u in group for x in u['gates']], units=[u['resource'] for u in group],
            camhomo=[x for u in group for x in u['camhomo']], lossdecomp=[x for u in group for x in u['lossdecomp']],
            selections=[x for u in group for x in u['selections']],
            assoc_fits=[x for u in group for x in u['assoc_fits']])
    return dict(data), units


def combine_seed_criteria(rows, criterion):
    values = [rows[seed][criterion] for seed in SEEDS]
    evaluable = all(value['evaluable'] for value in values)
    failures = [f's{seed}: {rows[seed][criterion].get("reason")}' for seed in SEEDS
                if not rows[seed][criterion]['evaluable']]
    return dict(evaluable=evaluable, passed=all(value['passed'] for value in values),
                reason='；'.join(failures) if failures else None)


def evaluate(data):
    if set(data) != {'rgbt', 'rgbnt'} or any(set(by_seed) != set(SEEDS) for by_seed in data.values()):
        raise ValueError('Full P0 requires both datasets and all three training seeds')
    datasets = {}
    for dataset, by_seed in data.items():
        datasets[dataset] = {}
        for seed, seed_data in sorted(by_seed.items()):
            datasets[dataset][seed] = dict(Q1=q1_seed(seed_data), Q2=q2_seed(seed_data), Q3=q3_seed(seed_data),
                native=descriptive_comparison(seed_data, 'QE+DQ', 'QE+M'),
                R2=descriptive_comparison(seed_data, 'QE+DQ~R2', 'QE+M~R2'), diagnostics=seed_diagnostics(seed_data),
                selection_ties=selection_ties(seed_data))
            if dataset == 'rgbnt':
                datasets[dataset][seed]['Q2']['descriptive_only'] = True
                datasets[dataset][seed]['Q3']['descriptive_only'] = True
    criteria = {name: combine_seed_criteria(datasets['rgbt'], name) for name in ('Q1', 'Q2', 'Q3')}
    rgbnt_harm = any(not row['Q1']['rgbnt_nonharm'] for row in datasets['rgbnt'].values())
    route = choose_route(criteria['Q1'], criteria['Q2'], criteria['Q3'], rgbnt_harm)
    means = {}
    for dataset, by_seed in datasets.items():
        means[dataset] = {}
        for name, path in (('delta_G', ('Q1', 'delta_G', 'mean')), ('delta_C', ('Q1', 'delta_C', 'mean')),
                           ('S2', ('Q2', 'S2')), ('delta_rho', ('Q3', 'mean_delta_rho'))):
            values = []
            for row in by_seed.values():
                value = row
                for field in path:
                    value = value[field]
                if value is not None:
                    values.append(value)
            means[dataset][name] = dict(mean=float(np.mean(values)) if values else None, n=len(values),
                                       label='三种子描述均值，不配区间')
    return dict(dataset_results=datasets, criteria=criteria, route=route, rgbnt_harm=rgbnt_harm,
                seed_means=means, specification='v2.1', supplements=[1, 2], development_only=True,
                camera_supported_seed_count=sum(row['diagnostics']['cameras']['seed_verdict'] == '开发集支持'
                                                for row in datasets['rgbnt'].values()))


def summary_lines(result):
    lines = [FIRST_LINE]
    for dataset, by_seed in result['dataset_results'].items():
        lines.append(dataset)
        for seed, row in sorted(by_seed.items()):
            q1, q2, q3 = row['Q1'], row['Q2'], row['Q3']
            g, c = q1['delta_G'], q1['delta_C']
            status = ('成立' if q1['passed'] else '不成立') if dataset == 'rgbt' else ('不伤' if q1['rgbnt_nonharm'] else '有损')
            lines.append(f"s{seed} Q1={status} via={','.join(q1['passed_via']) or '-'} "
                         f"ΔG={display(g['mean'], (.30,-.10,-.30))} [{display(g['lo'])},{display(g['hi'])}] "
                         f"ΔC={display(c['mean'], (.30,-.10,-.30))} [{display(c['lo'])},{display(c['hi'])}] "
                         f"B安全={q1['B_safe']} 可评估折={q1['n_folds']} "
                         f"正折a/b={q1['positive_folds']['a']}/{q1['positive_folds']['b']}")
            if q1['wording_b']:
                lines.append(B_WORDING)
            if not q1['evaluable']:
                lines.append('Q1 不可评估：' + q1['reason'])
            if dataset == 'rgbnt' and not q1['rgbnt_nonharm']:
                lines.append('第二数据集有损')
            status = ('成立' if q2['passed'] else '不成立') if dataset == 'rgbt' else '描述'
            lines.append(f"s{seed} Q2={status} S2={display(q2['S2'], .30)} "
                         f"正折={q2['positive_folds']}/{q2['n_folds']}")
            if not q2['evaluable']:
                lines.append('Q2 不可评估：' + q2['reason'])
            status = ('成立' if q3['passed'] else '不成立') if dataset == 'rgbt' else '描述'
            lines.append(f"s{seed} Q3={status} Δρ={display(q3['mean_delta_rho'], .10)} "
                         f"正折={q3['positive_folds']}/{q3['n_folds']} NA={q3['n_NA']}")
            if not q3['evaluable']:
                lines.append('Q3 不可评估：' + q3['reason'])
            if dataset == 'rgbnt' and 'diagnostics' in row:
                cameras = row['diagnostics']['cameras']
                lines.append(f"s{seed} 相机诊断={cameras['seed_verdict']}；{CAMERA_NOTE}")
                for support in cameras['support']:
                    lines.append(f"  {support['mixture']} r_M={support['reading_M']} r_DQ={support['reading_DQ']} "
                                 f"条件1/2/3={'NA' if support['cond1'] is None else support['cond1']}/"
                                 f"{'NA' if support['cond2'] is None else support['cond2']}/"
                                 f"{'NA' if support['cond3'] is None else support['cond3']} "
                                 f"可评估折={support['n_eval_folds']} 未满足={','.join(support['unmet_conditions']) or '-'}")
                    if support['reasons']:
                        lines.append('  ' + '；'.join(support['reasons']))
            for tie in row.get('selection_ties', []):
                lines.append(f"s{seed} 二维选择近并列 split={tie['split']} fold={tie['fold']} method={tie['method']} "
                             f"objective={tie['objective']} candidates=" +
                             json.dumps(json_value(tie['candidates']), ensure_ascii=False, sort_keys=True))
    if 'camera_supported_seed_count' in result:
        lines.append(f"相机诊断完整支持种子数={result['camera_supported_seed_count']}/3；不跨种子合成单一结论；{CAMERA_NOTE}")
    lines += ['路线建议：' + result['route']['display'], TRUTH_NOTE, WC_NOTE,
              '丢失分解：描述性，无写作门槛',
              '均值只作描述，不配区间；阈值比较使用未舍入数值。',
              '详细指标、真值析因、wc/cc 析因、可靠性与资源统计见 p0_report.json。']
    return lines


def write_camera_reports(result, output):
    """Write supplement 1's per-fold attribution and per-mixture support CSVs."""
    output = Path(output)
    columns = {
        'cam_attribution.csv': ('seed', 'mixture', 'gate', 'split', 'fold', 'config', 'n_rows', 'mean_r'),
        'cam_support.csv': ('seed', 'mixture', 'reading_M', 'reading_DQ', 'kappa_mcam_mean', 'kappa_B_median',
                            'zB_median', 'mcam_insufficient_frac', 'cond1', 'cond2', 'cond3', 'verdict', 'n_eval_folds')}
    collected = {name: [] for name in columns}
    for seed, row in sorted(result['dataset_results'].get('rgbnt', {}).items()):
        cameras = row['diagnostics']['cameras']
        collected['cam_attribution.csv'].extend(dict(seed=seed, **value) for value in cameras['attribution_rows'])
        collected['cam_support.csv'].extend(dict(seed=seed, **value) for value in cameras['support'])
    for name, fields in columns.items():
        with (output / name).open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore', lineterminator='\n')
            writer.writeheader()
            writer.writerows({key: 'NA' if key in ('cond1', 'cond2', 'cond3') and value is None else value
                              for key, value in row.items()} for row in collected[name])


def run(root, output, smoke=False):
    data, units = load_development(root)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    resources = [u['resource'] for u in units]
    if smoke:
        result = dict(smoke=True, units=len(units), schema_valid=True, resources=resources,
                      specification='v2.1', development_only=True)
        lines = [FIRST_LINE, '合成/冒烟格式检查：通过', f'单元数：{len(units)}',
                 '只检查文件、字段与格式；不计算判据，不输出路线。']
    else:
        result = evaluate(data)
        result['resources'] = resources
        write_camera_reports(result, output)
        lines = summary_lines(result)
    for unit in units:
        for fit in unit['gates']:
            timing = fit['timings']
            lines.append(f"[fit] {unit['dataset']} s{unit['seed']} split={fit['split']} fold={fit['fold']} "
                         f"u_seconds={timing['u_seconds']} dq_fit_seconds={timing['dq_fit_seconds']} "
                         f"src2N_fit_seconds={timing['src2N_fit_seconds']}")
        timing = unit['resource']
        lines.append(f"[unit] {timing['directory']} wall_seconds={timing['wall_seconds']} peak_rss_bytes={timing['peak_rss_bytes']}")
    result['inputs'] = {path: digest for u in units for path, digest in u['files'].items()}
    save_json(output / 'p0_report.json', result)
    (output / 'summary.md').write_text('\n'.join(lines) + '\n', encoding='utf-8', newline='\n')
    print('\n'.join(lines))
    return result


def reproduction_check(root, p0_root):
    def units(path):
        path = Path(path)
        result = {}
        for file in sorted(path.rglob('r12_*_cells.csv')):
            if file.name.endswith('_diag_cells.csv'):
                continue
            unit = file.parent.relative_to(path).as_posix()
            if unit in result:
                raise ValueError('Multiple cells files for unit ' + unit)
            result[unit] = file
        return result

    def cells(path):
        with path.open(encoding='utf-8-sig', newline='') as stream:
            reader = csv.DictReader(stream)
            columns = set(reader.fieldnames or ()) - set(CELL_KEY)
            rows = {}
            for row in reader:
                if row['method'] not in REPRODUCTION_METHODS:
                    continue
                key = tuple(row[name] for name in CELL_KEY)
                if key in rows:
                    raise ValueError('Duplicate reproduction cell in ' + str(path))
                rows[key] = row
        return columns, rows

    p1, p0 = units(root), units(p0_root)
    structural = []
    mismatches = {}
    maximum = 0.0
    for unit in sorted(p1.keys() | p0.keys()):
        if unit not in p1 or unit not in p0:
            structural.append({'unit': unit, 'reason': 'missing P0 or P1 unit'})
            continue
        left_columns, left = cells(p1[unit])
        right_columns, right = cells(p0[unit])
        if left_columns != right_columns or left.keys() != right.keys() or not left or not left_columns:
            structural.append({'unit': unit, 'reason': 'cell keys or numerical columns differ'})
        for key in sorted(left.keys() & right.keys()):
            for column in sorted(left_columns & right_columns):
                a, b = float(left[key][column]), float(right[key][column])
                if a == b or (math.isnan(a) and math.isnan(b)):
                    continue
                difference = abs(a - b) if math.isfinite(a) and math.isfinite(b) else math.inf
                maximum = max(maximum, difference)
                if difference > 1e-12:
                    loc = (unit, key[-1], column)
                    mismatches[loc] = max(mismatches.get(loc, 0.0), difference)
    return dict(consistent=bool(p1 and not structural and not mismatches),
                matched_units=len(p1.keys() & p0.keys()), max_abs_difference=maximum,
                structural_mismatches=structural,
                mismatches=[dict(unit=unit, method=method, column=column, max_abs_difference=value)
                            for (unit, method, column), value in sorted(mismatches.items())])


def p1_decision(criteria, rgbnt_harm, reproduction_ok):
    if not reproduction_ok:
        return dict(text='复现核对不一致，先核查', notes=[])
    def passes(name):
        return criteria[name]['evaluable'] and criteria[name]['passed']

    if passes('X1') and passes('X2'):
        text = '候选一继续：写 v4（C60X 配置冻结与测试集事后验证规格）'
    else:
        text = '候选一作为方法停止'
    notes = [name + ' 不可评估：' + str(result['reason']) for name, result in criteria.items()
             if not result['evaluable']]
    if passes('X1') and not passes('X2'):
        notes.append('I 满足 Q1 规则' if passes('I') else 'I 未满足 Q1 规则')
        if passes('I'):
            notes.append('扩展输入改善原门控，单独登记，另行裁决')
    if rgbnt_harm:
        notes.append('第二数据集有损')
    return dict(text=text, notes=notes)


def predictability_x(data):
    pairs = {'DQX-MX': ('MX', 'DQX'), 'DQX-DQ': ('DQ', 'DQX'), 'MX-M': ('M', 'MX')}
    rows = []
    for split, fold in sorted(set(zip(data.items['split'], data.items['fold']))):
        items = subset_columns(data.items, (data.items['split'] == split) & (data.items['fold'] == fold))
        fit = subset_columns(data.fitrows, (data.fitrows['split'] == split) & (data.fitrows['fold'] == fold))
        diagnostics = {}
        for head in ('M', 'DQ', 'MX', 'DQX'):
            signal = items['r_' + head]
            fit_signal = fit['r_' + head + '_fit']
            result = q3_fold(dict(E=items['E'], u=items['u'], r_M=signal, r_DQ=signal),
                             dict(u=fit['u'], r_M_fit=fit_signal, r_DQ_fit=fit_signal))
            diagnostics[head] = dict(spearman=result['rho_M'], auc=result['AUC_M'],
                                     raw_mse=result['MSE']['raw_M'], isotonic_mse=result['MSE']['isotonic_M'],
                                     reason=result['reason'], n_rows=result['n_rows'])
        effects = {}
        for name, (left, right) in pairs.items():
            a, b = diagnostics[left], diagnostics[right]
            reasons = {head: diagnostics[head]['reason'] for head in (left, right)
                       if diagnostics[head]['reason'] is not None}
            effects[name] = dict(delta_rho=None if reasons else b['spearman'] - a['spearman'],
                                 reasons=reasons)
        rows.append(dict(split=int(split), fold=int(fold),
                         heads={head: diagnostics[head] for head in ('MX', 'DQX')}, contrasts=effects))

    def mean(values):
        finite = [value for value in values if value is not None]
        return float(np.mean(finite)) if finite else None

    return dict(per_fold=rows,
                mean_delta_rho={name: mean(row['contrasts'][name]['delta_rho'] for row in rows) for name in pairs},
                mean_heads={head: {metric: mean(row['heads'][head][metric] for row in rows)
                                   for metric in ('spearman', 'auc', 'raw_mse', 'isotonic_mse')}
                            for head in ('MX', 'DQX')})


def evaluate_p1(data, reproduction):
    if set(data) != {'rgbt', 'rgbnt'} or any(set(by_seed) != set(SEEDS) for by_seed in data.values()):
        raise ValueError('P1 requires both datasets and all three training seeds')
    datasets = {}
    for dataset, by_seed in data.items():
        datasets[dataset] = {}
        for seed, seed_data in sorted(by_seed.items()):
            row = {}
            for key, (left, right) in P1_COMPARISONS.items():
                main, comparison = 'QE+' + right, 'QE+' + left
                row[key] = q1_seed(seed_data, comparison+'~R1', main+'~R1')
                if key == 'I':
                    row[key]['label'] = '只报告，单独归属'
                row[key]['native'] = descriptive_comparison(seed_data, comparison, main)
                row[key]['R2'] = descriptive_comparison(seed_data, comparison+'~R2', main+'~R2')
                curve = q2_seed(seed_data, (main+'@', comparison+'@'))
                row[key]['frontier'] = {k: v for k, v in curve.items() if k not in ('passed', 'required_positive_folds')}
            row['predictability'] = predictability_x(seed_data)
            row['metrics'] = metric_diagnostics(seed_data, P1_METHODS)
            row['gates'] = gate_summary(seed_data.gates, gate_x=True)
            row['selection_ties'] = [tie for tie in selection_ties(seed_data) if tie['method'] in P1_METHODS]
            if dataset == 'rgbnt':
                row['cameras'] = camera_diagnostics(seed_data, gate_x=True)
            datasets[dataset][seed] = row
    criteria = {key: combine_seed_criteria(datasets['rgbt'], key) for key in P1_COMPARISONS}
    harm = any(not row['X1']['rgbnt_nonharm'] for row in datasets['rgbnt'].values())
    return dict(specification='v3', development_only=True, dataset_results=datasets,
                criteria=criteria, rgbnt_harm=harm, reproduction=reproduction,
                decision=p1_decision(criteria, harm, reproduction['consistent']))


def p1_summary(result):
    def comparison(label, row):
        g, c = row['delta_G'], row['delta_C']
        return (f"{label} {'通过' if row['passed'] else '未通过'} "
                f"ΔG={display(g['mean'], (.30,-.10,-.30))} [{display(g['lo'])},{display(g['hi'])}] "
                f"ΔC={display(c['mean'], (.30,-.10,-.30))} [{display(c['lo'])},{display(c['hi'])}] "
                f"B安全={row['B_safe']} 可评估折={row['n_folds']} "
                f"正折a/b={row['positive_folds']['a']}/{row['positive_folds']['b']}"
                + (f"（不可评估：{row['reason']}）" if not row['evaluable'] else ''))

    lines = [P1_FIRST_LINE]
    for dataset, seeds in result['dataset_results'].items():
        lines.append(dataset)
        for seed, row in sorted(seeds.items()):
            lines.append(f"s{seed} " + comparison('X1', row['X1']) + ' | ' + comparison('X2', row['X2']))
            lines.append(f"s{seed} " + comparison('I（只报告，单独归属）', row['I']))
            if any(row[name]['wording_b'] for name in P1_COMPARISONS):
                lines.append(B_WORDING)
    decision = result['decision']
    check = result['reproduction']
    lines += ['决定：' + decision['text'], *decision['notes']]
    lines.append(f"复现核对 {'通过' if check['consistent'] else '不一致'}，"
                 f"配对单元 {check['matched_units']}，最大绝对差 {check['max_abs_difference']:.17g}，"
                 f"超阈值列 {len(check['mismatches'])}，结构不一致 {len(check['structural_mismatches'])}")
    return lines


def run_p1(root, output, p0_root=None, smoke=False):
    if not smoke and p0_root is None:
        raise ValueError('Full P1 requires --p0_root')
    output = Path(output)
    if p0_root is not None and output.resolve().is_relative_to(Path(p0_root).resolve()):
        raise ValueError('P1 output must be outside the read-only P0 root')
    data, units = load_development(root, gate_x=True)
    if smoke:
        result = dict(specification='v3', smoke=True, schema_valid=True, units=len(units), development_only=True)
        lines = [P1_FIRST_LINE, '合成/冒烟格式检查：通过', f'单元数：{len(units)}']
    else:
        result = evaluate_p1(data, reproduction_check(root, p0_root))
        lines = p1_summary(result)
    result['resources'] = [unit['resource'] for unit in units]
    result['inputs'] = {path: digest for unit in units for path, digest in unit['files'].items()}
    output.mkdir(parents=True, exist_ok=True)
    save_json(output/'p1_report.json', result)
    (output/'summary.md').write_text('\n'.join(lines)+'\n', encoding='utf-8', newline='\n')
    print('\n'.join(lines))
    return result


def read_assoc_fits(directory, expected_folds):
    rows = json.loads(one(directory, 'r20_*_assoc.json').read_text(encoding='utf-8'))
    if not isinstance(rows, list):
        raise ValueError('Association fits must be a list')
    keys = [(int(row['split']), int(row['fold'])) for row in rows]
    if len(set(keys)) != len(keys) or set(keys) != expected_folds:
        raise ValueError('Association fits do not match evaluation folds')
    expected_grid = {(k, w, t) for k in (10, 20) for w in (0., .1, .2, .3, .5)
                     for t in (5, 10, 20, 30, 45, 60, 80, 120)}
    for row in rows:
        a, j = row.get('A'), row.get('J')
        if not a or not j or 'kappa_a' not in row:
            raise ValueError('Both association variants must have fit records')
        required = {'kappa', 'theta', 'mu', 'sd', 'success', 'nit', 'objective_initial',
                    'objective_final', 'll_initial', 'll_final', 'seconds', 'n_rows'}
        if not required <= a.keys() or any(np.shape(a[name]) != (5,) for name in ('theta', 'mu', 'sd')):
            raise ValueError('Invalid learned association fit')
        if not all(np.all(np.isfinite(a[name])) for name in ('theta', 'mu', 'sd')) or np.any(np.asarray(a['sd']) <= 0):
            raise ValueError('Invalid association standardization')
        if not 1 <= a['kappa'] <= 300 or not isinstance(a['success'], bool) or a['nit'] < 0 or a['seconds'] < 0:
            raise ValueError('Invalid association optimizer record')
        grid = j.get('grid', ())
        if (len(grid) != len(expected_grid) or
            {(p['k1'], p['w'], p['kappa']) for p in grid} != expected_grid or
            (j.get('k1'), j.get('w'), j.get('kappa')) not in expected_grid or
            j.get('n_rows') != a['n_rows'] or j.get('seconds', -1) < 0):
            raise ValueError('Invalid Jaccard association grid')
    return rows


def check_assoc_unit(fits, gates, selections, cells, diagnostics, records):
    choices = {(int(row['split']), int(row['fold']), row['method']): row for row in selections}
    gate_keys = {(int(row['split']), int(row['fold'])) for row in gates}
    if gate_keys != {(int(row['split']), int(row['fold'])) for row in fits}:
        raise ValueError('Association gate folds differ from fit folds')
    curves = {}
    for fit in fits:
        fold = (int(fit['split']), int(fit['fold']))
        reference = choices.get((*fold, 'QE+M~R1'), {}).get('r20_table', ())
        grid = {(p['lambda'], p['eta']) for p in reference}
        if not grid:
            raise ValueError('Missing association reference grid')
        for method in (name for name in ASSOC_METHODS if '~' in name):
            choice = choices.get((*fold, method), {})
            if (not {'tie_triggered', 'tie_objective', 'tie_candidates', 'r20_lambda', 'r20_eta', 'r20_feasible'} <= choice.keys()
                or {(p['lambda'], p['eta']) for p in choice.get('r20_table', ())} != grid):
                raise ValueError('Incomplete association selection ' + str((*fold, method)))
        curves[fold] = {f'QE+{signal}@{lam:g},{eta:g}' for signal in ('A', 'J') for lam, eta in grid}
    groups = collections.defaultdict(set)
    for key in cells:
        groups[key[:-1]].add(key[-1])
    for key, methods in groups.items():
        if not set(ASSOC_METHODS) | curves[key[:2]] <= methods:
            raise ValueError('Incomplete association methods or curves at ' + str(key))
        if any((*key, method) not in records for method in ASSOC_METHODS):
            raise ValueError('Incomplete association per-query methods at ' + str(key))
    diagnostic_groups = collections.defaultdict(set)
    for row in diagnostics:
        key = (int(row['split']), int(row['fold']), row['evalset'], row['mixture'], int(row['aseed']))
        diagnostic_groups[key].add(row['method'])
        if row['method'] in ASSOC_METHODS and any(row.get(name) in ('', None) for name in
                ('mass_correct', 'mass_wrong', 'coverage')):
            raise ValueError('Missing association transfer diagnostics')
    if any(not set(ASSOC_METHODS) <= methods for methods in diagnostic_groups.values()):
        raise ValueError('Incomplete association diagnostic methods')


def assoc_fit_summary(fits):
    learned = [row['A'] for row in fits if row.get('A')]
    jaccard = [row['J'] for row in fits if row.get('J')]
    def mean(name):
        values = [row[name] for row in learned if row.get(name) is not None]
        return np.mean(values, axis=0).tolist() if values else None
    return dict(per_fold=fits, n_fits=len(fits), A=dict(
        kappa_mean=mean('kappa'), theta_mean=mean('theta'),
        converged=sum(row['success'] for row in learned), unconverged=sum(not row['success'] for row in learned),
        ll_initial_mean=mean('ll_initial'), ll_final_mean=mean('ll_final'),
        objective_initial_mean=mean('objective_initial'), objective_final_mean=mean('objective_final'),
        seconds_total=sum(row['seconds'] for row in learned)),
        J=dict(distribution=dict(collections.Counter(f"{row['k1']},{row['w']},{row['kappa']}" for row in jaccard)),
               ll_mean=float(np.mean([row['ll'] for row in jaccard if row['ll'] is not None]))
                       if any(row['ll'] is not None for row in jaccard) else None,
               seconds_total=sum(row['seconds'] for row in jaccard)))


def assoc_keys(items):
    keys = list(zip(*(items[name].tolist() for name in ASSOC_ITEM_KEY)))
    if len(set(keys)) != len(keys):
        raise ValueError('Duplicate association item key')
    return keys


def load_assoc_items(root):
    units = []
    for path in sorted(Path(root).rglob('r20_*_assoc_items.npz')):
        directory = path.parent
        items = read_columns(path, ASSOC_ITEM_COLUMNS)
        assoc_keys(items)
        if any(str(value).lower().startswith('test') for value in items['evalset']):
            raise ValueError('A0 accepts development items only')
        if not np.all(np.isin(items['E'], (0, 1))):
            raise ValueError('Invalid A0 source-existence labels')
        for field in ('r_M', 'u_M', 'u_A', 'u_J', 'top1_M', 'top1_A', 'top1_J'):
            value = items[field]
            if np.any(~np.isfinite(value)) or np.any((value < -1e-12) | (value > 1 + 1e-12)):
                raise ValueError('Invalid A0 probabilities ' + field)
        for signal in ('M', 'A', 'J'):
            ll, u = items['ll_' + signal], items['u_' + signal]
            positive = items['E'] == 1
            with np.errstate(divide='ignore'):
                expected = np.log(u[positive])
            if (not np.all(np.isnan(ll[~positive])) or
                not np.allclose(ll[positive], expected, atol=1e-12, rtol=0) or
                np.any(u > items['E'] + 1e-12)):
                raise ValueError('Invalid A0 identity-quality diagnostics')
        schema = json.loads(one(directory, 'r20_*_assoc_items_schema.json').read_text(encoding='utf-8'))
        import re
        if (set(schema.get('columns', ())) != set(items) or schema.get('rows') != len(items['E']) or
            not re.fullmatch('[0-9a-f]{64}', str(schema.get('script_sha256')))):
            raise ValueError('Invalid A0 item schema')
        manifest = directory/'manifest.json'
        parameters = json.loads(manifest.read_text(encoding='utf-8')).get('parameters', {}) if manifest.exists() else {}
        dataset = parameters.get('dataset', directory.parent.name)
        match = re.search(r's(101|102|103)(?:_|$)', directory.name)
        seed = parameters.get('train_seed', int(match[1]) if match else None)
        if dataset not in ('rgbt', 'rgbnt') or seed not in SEEDS:
            raise ValueError('A0 requires dataset and training-seed metadata')
        folds = set(zip(items['split'].astype(int), items['fold'].astype(int)))
        fits = read_assoc_fits(directory, folds)
        files = [path, one(directory, 'r20_*_assoc_items_schema.json'), one(directory, 'r20_*_assoc.json')]
        units.append(dict(directory=directory, dataset=dataset, seed=seed, items=items, fits=fits,
                          files={str(file): sha256(file) for file in files}))
    if not units:
        raise ValueError('No A0 association items')
    return units


def assoc_reproduction(root, p0_root, units):
    maximum, mismatches, missing, matched = 0., 0, 0, 0
    details = []
    for unit in units:
        relative = unit['directory'].relative_to(Path(root))
        directory = Path(p0_root)/relative
        paths = list(directory.glob('r20_*_items.npz'))
        paths = [path for path in paths if not path.name.endswith('_assoc_items.npz')]
        if len(paths) != 1:
            missing += len(unit['items']['E'])
            details.append(dict(unit=relative.as_posix(), reason='Missing unique P0 items'))
            continue
        p0 = read_columns(paths[0], ASSOC_ITEM_KEY + ('E', 'u'))
        reference = {key: i for i, key in enumerate(assoc_keys(p0))}
        keys = assoc_keys(unit['items'])
        for i, key in enumerate(keys):
            if key not in reference:
                missing += 1
                continue
            matched += 1
            j = reference[key]
            differences = [abs(float(unit['items'][left][i]) - float(p0[right][j]))
                           for left, right in (('E', 'E'), ('u_M', 'u'))]
            difference = max(differences) if all(np.isfinite(differences)) else math.inf
            maximum = max(maximum, difference)
            mismatches += difference > 1e-12
    return dict(consistent=bool(matched and not missing and not mismatches), matched_rows=matched,
                max_abs_difference=maximum, inconsistent_rows=mismatches, missing_keys=missing, details=details)


def assoc_gallery_means(items):
    groups = collections.defaultdict(list)
    for i, key in enumerate(zip(*(items[name] for name in ASSOC_ITEM_KEY[:-1]))):
        groups[key].append(i)
    rows = []
    for key, indices in sorted(groups.items()):
        positive = np.asarray(indices)[items['E'][indices] == 1]
        metrics = {}
        for signal in ('M', 'A', 'J'):
            u, r = items['u_' + signal], items['r_M']
            metrics['u_' + signal] = float(np.mean(u[positive])) if len(positive) else None
            for metric in ('top1', 'll'):
                metrics[f'{metric}_{signal}'] = float(np.mean(items[f'{metric}_{signal}'][positive])) if len(positive) else None
            for name, mass in (('mass_correct', r * u), ('mass_wrong', r * (1 - u))):
                metrics[f'{name}_{signal}'] = float(np.mean(mass[positive])) if len(positive) else None
                metrics[f'{name}_all_{signal}'] = float(np.mean(mass[indices]))
        for signal in ('A', 'J'):
            for metric in ('u', 'top1', 'll'):
                left, right = metrics[f'{metric}_{signal}'], metrics[f'{metric}_M']
                metrics[f'delta_{metric}_{signal}'] = left - right if left is not None and right is not None else None
        rows.append(dict(zip(ASSOC_ITEM_KEY[:-1], key), n_items=len(indices), n_E1=len(positive), metrics=metrics))
    return rows


def assoc_seed_statistics(items, fits):
    galleries = assoc_gallery_means(items)
    fields = tuple(galleries[0]['metrics']) if galleries else ()
    def mean_rows(rows):
        return {field: float(np.mean([row['metrics'][field] for row in rows]))
                if rows and all(row['metrics'][field] is not None for row in rows) else None for field in fields}
    folds = []
    for split, fold in sorted(set(zip(items['split'], items['fold']))):
        mixture_rows = []
        for mix in sorted({row['mixture'] for row in galleries}):
            selected = [row for row in galleries if row['split'] == split and row['fold'] == fold and row['mixture'] == mix]
            mixture_rows.append(dict(mixture=mix, metrics=mean_rows(selected)))
        selected = [row for row in mixture_rows if row['mixture'] in A]
        metrics = mean_rows(selected) if {row['mixture'] for row in selected} == set(A) else {field: None for field in fields}
        folds.append(dict(split=int(split), fold=int(fold), metrics=metrics, by_mixture=mixture_rows))
    expected = {(split, fold) for split in range(2026, 2031) for fold in (0, 1)}
    criteria = {}
    for signal in ('A', 'J'):
        field = 'delta_u_' + signal
        valid = [row['metrics'][field] for row in folds if row['metrics'][field] is not None and np.isfinite(row['metrics'][field])]
        evaluable = {(row['split'], row['fold']) for row in folds if row['metrics'][field] is not None} == expected
        mean = float(np.mean(valid)) if valid else None
        positive = sum(value > 0 for value in valid)
        criteria[signal] = dict(evaluable=evaluable, passed=bool(evaluable and mean >= .05 and positive >= 7),
            mean_delta_u=mean, positive_folds=positive, n_folds=len(valid),
            reason=None if evaluable else '需要五种 A 组混合及完整的 10 个划分/折')
    by_mixture = {}
    for mix in sorted({row['mixture'] for row in galleries}):
        selected = [row for fold in folds for row in fold['by_mixture'] if row['mixture'] == mix]
        by_mixture[mix] = mean_rows(selected)
    return dict(metrics=mean_rows(folds), per_fold=folds, by_mixture=by_mixture, criteria=criteria,
                galleries=galleries, fits=assoc_fit_summary(fits),
                mass_scope='mass_correct/mass_wrong 在 E=1 行平均；后缀 all 在全部仅红外行平均')


def a0_decision(a_passed, j_passed, reproduction_ok):
    if not reproduction_ok:
        return dict(code='check_reproduction', text='A0 复现核对不一致，先核查')
    if a_passed:
        return dict(code='proceed_A1', text='进入 A1')
    if j_passed:
        return dict(code='stop_4a_4b_reached',
                    text='候选四的 4a 停止；注明 4b 达到门槛，是否以 4b（新颖性偏弱）继续由用户决定；不自动进入 A1')
    return dict(code='stop', text='候选四停止；按第十九轮修订稿收尾')


def run_a0(root, output, p0_root):
    if Path(output).resolve().is_relative_to(Path(p0_root).resolve()):
        raise ValueError('A0 output must be outside the read-only P0 root')
    units = load_assoc_items(root)
    grouped = collections.defaultdict(list)
    for unit in units:
        grouped[(unit['dataset'], unit['seed'])].append(unit)
    datasets = {dataset: {} for dataset in ('rgbt', 'rgbnt')}
    for (dataset, seed), group in sorted(grouped.items()):
        items = concatenate_columns([unit['items'] for unit in group])
        assoc_keys(items)
        datasets[dataset][seed] = assoc_seed_statistics(items, [fit for unit in group for fit in unit['fits']])
    if any(set(rows) != set(SEEDS) for rows in datasets.values()):
        raise ValueError('A0 requires both datasets and all three training seeds')
    criteria = {signal: all(row['criteria'][signal]['passed'] for row in datasets['rgbt'].values()) for signal in ('A', 'J')}
    reproduction = assoc_reproduction(root, p0_root, units)
    result = dict(specification='R21 v1', development_only=True, dataset_results=datasets, criteria=criteria,
                  reproduction=reproduction, decision=a0_decision(criteria['A'], criteria['J'], reproduction['consistent']),
                  inputs={path: digest for unit in units for path, digest in unit['files'].items()})
    lines = [A0_FIRST_LINE]
    for dataset, seeds in datasets.items():
        lines.append(dataset)
        for seed, row in sorted(seeds.items()):
            values = []
            for signal in ('A', 'J'):
                criterion = row['criteria'][signal]
                metrics = row['metrics']
                values.append(f"{signal} Δu={display(metrics['delta_u_' + signal], .05)} "
                    f"Δtop1={display(metrics['delta_top1_' + signal])} Δll={display(metrics['delta_ll_' + signal])} "
                    f"正折={criterion['positive_folds']}/10 达到门槛={criterion['passed']}")
            lines.append(f's{seed} ' + ' | '.join(values))
    lines += [result['decision']['text'],
              f"复现核对 一致={reproduction['consistent']} 最大绝对差={reproduction['max_abs_difference']:.17g} "
              f"不一致行={reproduction['inconsistent_rows']} 缺失键={reproduction['missing_keys']}"]
    save_json(Path(output)/'a0_report.json', result)
    (Path(output)/'summary.md').write_text('\n'.join(lines)+'\n', encoding='utf-8', newline='\n')
    print('\n'.join(lines))
    return result


def a1_decision(criteria, rgbnt_harm, reproduction_ok):
    if not reproduction_ok:
        return dict(code='check_reproduction', text='复现核对不一致，先核查', notes=[])
    def passes(name):
        return criteria[name]['evaluable'] and criteria[name]['passed']
    if passes('Y1') and passes('Y2'):
        code, text = 'continue_4a', '候选四继续：冻结 4a 配置，另写测试集事后验证规格'
    elif passes('Y1'):
        code, text = 'user_decision_4a_4b', '关联侧改进成立，但 4a 不优于 4b；新颖性偏弱，是否继续由用户决定'
    elif passes('Y3'):
        code, text = 'user_decision_4b', '4a 停止；4b 单独成立（新颖性偏弱），由用户决定'
    else:
        code, text = 'stop', '候选四停止；按第十九轮修订稿收尾'
    notes = [name + ' 不可评估，按不通过处理 ' + str(row.get('reason'))
             for name, row in criteria.items() if not row['evaluable']]
    if rgbnt_harm:
        notes.append('第二数据集有损')
    return dict(code=code, text=text, notes=notes)


def assoc_operating_points(data):
    result = {}
    for method in (name for name in ASSOC_METHODS if '~' in name):
        selections = [row for row in data.selections if row['method'] == method]
        result[method] = dict(n=len(selections), infeasible=sum(not row['r20_feasible'] for row in selections),
            distribution=dict(collections.Counter(f"{row['r20_lambda']},{row['r20_eta']}" for row in selections)))
    return result


def evaluate_a1(data, reproduction):
    if set(data) != {'rgbt', 'rgbnt'} or any(set(rows) != set(SEEDS) for rows in data.values()):
        raise ValueError('A1 requires both datasets and all three training seeds')
    datasets = {}
    for dataset, by_seed in data.items():
        datasets[dataset] = {}
        for seed, seed_data in sorted(by_seed.items()):
            row = {}
            for name, signal in (('Y1', 'A'), ('Y3', 'J')):
                method = 'QE+' + signal
                row[name] = q1_seed(seed_data, method+'~R1', 'QE+M~R1')
                row[name]['native'] = descriptive_comparison(seed_data, method, 'QE+M')
                row[name]['R2'] = descriptive_comparison(seed_data, method+'~R2', 'QE+M~R2')
            estimate = seed_data.pair('QE+A~R1', 'QE+J~R1', 'A', 'AP')
            evaluable = estimate['mean'] is not None
            row['Y2'] = dict(evaluable=evaluable, passed=bool(evaluable and estimate['mean'] >= 0),
                             reason=None if evaluable else '缺少 A/J 的 A 组配对查询', delta_G=estimate)
            row['frontiers'] = {}
            for name, prefixes in (('A-M', ('QE+M@', 'QE+A@')), ('J-M', ('QE+M@', 'QE+J@')),
                                   ('A-J', ('QE+J@', 'QE+A@'))):
                curve = q2_seed(seed_data, prefixes)
                row['frontiers'][name] = {k: v for k, v in curve.items() if k not in ('passed', 'required_positive_folds')}
            row['metrics'] = metric_diagnostics(seed_data, ASSOC_METHODS)
            row['operating_points'] = assoc_operating_points(seed_data)
            row['selection_ties'] = [tie for tie in selection_ties(seed_data) if tie['method'] in ASSOC_METHODS]
            row['fits'] = assoc_fit_summary(seed_data.assoc_fits)
            row['lossdecomp'] = loss_summary([r for r in seed_data.lossdecomp if r['method'] in ('QE+A', 'QE+J')])
            if dataset == 'rgbnt':
                row['cameras'] = camera_diagnostics(seed_data, assoc=True)
            datasets[dataset][seed] = row
    criteria = {name: combine_seed_criteria(datasets['rgbt'], name) for name in ('Y1', 'Y2', 'Y3')}
    harm = any(not row['Y1']['rgbnt_nonharm'] for row in datasets['rgbnt'].values())
    return dict(specification='R21 v1', development_only=True, dataset_results=datasets,
                criteria=criteria, rgbnt_harm=harm, reproduction=reproduction,
                decision=a1_decision(criteria, harm, reproduction['consistent']))


def a1_summary(result):
    def comparison(label, row):
        g, c = row['delta_G'], row['delta_C']
        return (f"{label} {'通过' if row['passed'] else '未通过'} "
                f"ΔG={display(g['mean'], (.30,-.10,-.30))} [{display(g['lo'])},{display(g['hi'])}] "
                f"ΔC={display(c['mean'], (.30,-.10,-.30))} [{display(c['lo'])},{display(c['hi'])}] "
                f"B安全={row['B_safe']} 可评估折={row['n_folds']} "
                f"正折a/b={row['positive_folds']['a']}/{row['positive_folds']['b']}"
                + (f"（不可评估 {row['reason']}）" if not row['evaluable'] else ''))
    lines = [A1_FIRST_LINE]
    for dataset, seeds in result['dataset_results'].items():
        lines.append(dataset)
        for seed, row in sorted(seeds.items()):
            y2 = row['Y2']['delta_G']
            lines.append(f"s{seed} " + comparison('Y1', row['Y1']) + ' | ' + comparison('Y3', row['Y3']) +
                         f" | Y2 ΔG={display(y2['mean'], 0)} [{display(y2['lo'])},{display(y2['hi'])}] "
                         f"通过={row['Y2']['passed']}")
            if row['Y1']['wording_b'] or row['Y3']['wording_b']:
                lines.append(B_WORDING)
    lines += [result['decision']['text'], *result['decision']['notes']]
    check = result['reproduction']
    lines.append(f"复现核对 一致={check['consistent']} 配对单元={check['matched_units']} "
                 f"最大绝对差={check['max_abs_difference']:.17g} 超阈值列={len(check['mismatches'])} "
                 f"结构不一致={len(check['structural_mismatches'])}")
    return lines


def run_a1(root, output, p0_root=None, smoke=False):
    if not smoke and p0_root is None:
        raise ValueError('Full A1 requires --p0_root')
    if p0_root is not None and Path(output).resolve().is_relative_to(Path(p0_root).resolve()):
        raise ValueError('A1 output must be outside the read-only P0 root')
    data, units = load_development(root, assoc=True)
    if smoke:
        result = dict(specification='R21 v1', development_only=True, smoke=True, schema_valid=True, units=len(units))
        lines = [A1_FIRST_LINE, '合成/冒烟格式检查：通过', f'单元数 {len(units)}']
    else:
        result = evaluate_a1(data, reproduction_check(root, p0_root))
        lines = a1_summary(result)
    result['resources'] = [unit['resource'] for unit in units]
    result['inputs'] = {path: digest for unit in units for path, digest in unit['files'].items()}
    save_json(Path(output)/'a1_report.json', result)
    (Path(output)/'summary.md').write_text('\n'.join(lines)+'\n', encoding='utf-8', newline='\n')
    print('\n'.join(lines))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p0 = sub.add_parser('p0')
    p0.add_argument('--root', required=True)
    p0.add_argument('--out', required=True)
    p0.add_argument('--smoke', action='store_true')
    p1 = sub.add_parser('p1')
    p1.add_argument('--root', required=True)
    p1.add_argument('--out', required=True)
    p1.add_argument('--p0_root')
    p1.add_argument('--smoke', action='store_true')
    a0 = sub.add_parser('a0')
    a0.add_argument('--root', required=True)
    a0.add_argument('--out', required=True)
    a0.add_argument('--p0_root', required=True)
    a1 = sub.add_parser('a1')
    a1.add_argument('--root', required=True)
    a1.add_argument('--out', required=True)
    a1.add_argument('--p0_root')
    a1.add_argument('--smoke', action='store_true')
    args = parser.parse_args(argv)
    if args.command == 'p1':
        run_p1(args.root, args.out, args.p0_root, args.smoke)
    elif args.command == 'a0':
        run_a0(args.root, args.out, args.p0_root)
    elif args.command == 'a1':
        run_a1(args.root, args.out, args.p0_root, args.smoke)
    else:
        run(args.root, args.out, args.smoke)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
