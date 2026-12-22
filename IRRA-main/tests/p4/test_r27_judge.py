"""Fixed thresholds, curve pairing and synthetic development reports."""
from collections import defaultdict
import csv
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.p4.r27 import s0_judge as j


def fixture(gain=.4, folds=10):
    rows, diag, records, groups = [], [], {}, defaultdict(dict)
    for i in range(folds):
        split, fold = 2026+i//2, i % 2
        for mix in (*j.ref.A, *j.ref.B, 'M6b', 'M10'):
            coord = (split, fold, 'half', mix, 2026)
            point = dict(split=split, fold=fold, evalset='half', mixture=mix, aseed=2026)
            rows.append(dict(point, method='QE-DBA', mAP=40., R10=80.))
            for method, change in [('QE+M', 0.), ('QE+EM', .2), (j.MAIN, gain)]:
                for x in j.calib.LAMBDA_GRID:
                    rows.append(dict(point, method=f'{method}@{x:g}', mAP=40.+change, R10=80.))
                diag.append(dict(point, method=method, leak_e0='0.12', n_e0=2))
            for m in ('B*', 'A-2f-ctxn', 'QE-DBA(1,0,0)', 'QE-DBA(1,0,0)+M', 'QE-DBA',
                      'QEir', 'QE+Const', 'QE+M', 'QE+EM', *j.B2A):
                key = (*coord, m)
                record = dict(q=np.array([fold]), qid=np.array([fold+12]), AP=np.array([41. if m == j.MAIN else 40.]),
                              R1=[0], R5=[1], R10=[1], mINP=[25.])
                groups[m][key] = records[key] = record
    return j.ref.SeedData(records, rows, diag), groups


@pytest.mark.parametrize('gain,folds,expected', [(.4, 10, True), (.2, 10, False), (.4, 7, False)])
def test_b2a(gain, folds, expected):
    data, _ = fixture(gain, folds)
    result = j.curves(data, j.MAIN)
    assert j.threshold(result, -.05, -.05, -.10) == expected
    assert result['evaluable'] == (folds >= 8)
    assert not j.threshold(result, -.051, 0, 0)
    assert not j.threshold(result, 0, -.051, 0)
    assert not j.threshold(result, 0, 0, -.101)
    assert j.decision({str(s): dict(passed=expected) for s in j.ref.SEEDS}) == ('B2a 进入候选' if expected else 'B2a 停止')


def test_incomplete_curve():
    data, _ = fixture(folds=8)
    missing = next(i for i, row in enumerate(data.cells)
                   if row['mixture'] in j.ref.A and row['method'] == j.MAIN+'@1')
    data.cells.pop(missing)
    assert j.curves(data, j.MAIN)['n_folds'] == 7
    assert j.threshold(dict(n_folds=10, positive_folds=7, S2=.30), 0, 0, 0)


def rehearsal(out):
    data, groups = fixture()
    values = defaultdict(list)
    for i in range(10):
        for mix in j.ref.A:
            key = dict(split=2026+i//2, fold=i%2, evalset='half', mixture=mix, aseed=2026,
                       gidx=0, E=1, r_M=.5)
            for signal in ('M', 'A', 'J'):
                key.update({f'u_{signal}': .6, f'top1_{signal}': 1., f'll_{signal}': -.51})
            for k, v in key.items():
                values[k].append(v)
    assoc = {k: np.asarray(v) for k, v in values.items()}
    entry = j.analyze(data)
    entry['links'] = j.link_report({v: (data, assoc if v != 'raw' else None)
                                    for v in (*j.VARIANTS['L'], *j.VARIANTS['DL'])})
    report = j.combine({d: {str(s): entry for s in j.ref.SEEDS} for d in j.DATASETS})
    j.ref.save_json(out/'s0_report.json', report)
    (out/'summary.md').write_text(j.summary(report), encoding='utf-8')
    with (out/'frontend.csv').open('w', newline='') as stream:
        grid = list(j.frontend_rows(groups, 'rgbt', 101))
        writer = csv.DictWriter(stream, fieldnames=list(grid[0]))
        writer.writeheader()
        writer.writerows(grid)
    return report


def test_report(tmp_path):
    report = rehearsal(tmp_path)
    text = (tmp_path/'summary.md').read_text(encoding='utf-8')
    assert text.splitlines()[0] == j.TITLE and 'Stage 1b 参照' in text
    assert 'B2a 进入候选' in text and len(text.splitlines()) > 40
    entry = json.loads((tmp_path/'s0_report.json').read_text(encoding='utf-8'))['datasets']['rgbt']['101']
    assert entry['links']['L3cls']['delta_association']['top1'] == 0
    assert entry['EM']['EM_over_M']['S2'] == pytest.approx(.2)
    assert entry['EM']['M_over_EM']['S2'] == pytest.approx(-.2)
    assert entry['EM']['comparisons']['B']['leak']['QE+M'] == pytest.approx(.12)
    assert len(entry['EM']['EM_over_M']['per_fold']) == 10
    assert len(list(csv.DictReader((tmp_path/'frontend.csv').open()))) == 6
    assert report['seeds']['101']['passed']
