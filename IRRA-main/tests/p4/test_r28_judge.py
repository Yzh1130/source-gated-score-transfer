from pathlib import Path
import sys

import numpy as np
import pytest

CODE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(CODE), str(Path(__file__).parent)]
from collections import defaultdict
from tools.p4.r28 import s1b_judge as j
from test_r27_judge import fixture


def synthetic(folds, gain, du):
    data, _ = fixture(folds=folds)
    items = defaultdict(list)
    for i in range(folds):
        for mix in (*j.ref.A, *j.ref.B):
            row = dict(split=2026+i//2, fold=i%2, evalset='half', mixture=mix, aseed=2026, gidx=i, E=1, r_M=.5)
            for name in ('M', 'A', 'J'):
                row.update({f'u_{name}': .4+du, f'top1_{name}': 1., f'll_{name}': -.4})
            for k, v in row.items():
                items[k].append(v)
    for row in data.cells:
        if row['method'].startswith('QE+M@'):
            row['mAP'] += gain
    for key, rec in data.records.items():
        if key[-1] == 'QE+M':
            rec['AP'] += gain
    return data, {k: np.asarray(v) for k, v in items.items()}


@pytest.mark.parametrize('folds,gain,du,expected', [
    (10, 1.2, .07, True), (10, .1, .07, False), (7, 1.2, .07, False), (10, 1.2, .01, False)])
def test_decision(folds, gain, du, expected):
    row = j.analyze(synthetic(folds, 0., 0.), synthetic(folds, gain, du))
    assert row['curve']['S2'] == pytest.approx(gain)
    assert row['association']['du'] == pytest.approx(du)
    ds = {name: {str(s): row for s in j.ref.SEEDS} for name in ('rgbt', 'rgbnt')}
    results = dict(R2=ds, R1=ds)
    report = j.decide(results)
    assert report['selected'] == 'R1'
    assert report['passed']['101'] == expected
    text = j.summary(dict(**report, results=results, training={}))
    assert text.splitlines()[0] == j.TITLE and 'M6b' in text
    if expected:
        assert j.passes(row, dict(vs_base=-.1))
        assert not j.passes(row, dict(vs_base=-.10001))
        row['groups']['B']['dR1']['mean'] = -.31
        row['groups']['B']['dmAP']['mean'] = 0.
        assert not j.passes(row, dict(vs_base=0.))


def test_no_recipe():
    result = j.decide({})
    assert result['selected'] is None and result['outcome'] == 'B1 未通过'
