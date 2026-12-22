"""Numerical invariants on a synthetic development gallery."""
import ast
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

CODE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(CODE), str(Path(__file__).parent)]
from tools.p4.r27 import driver
from test_r20_driver import make_fixture


def helpers():
    source = CODE/'tools/p4/transfer/r27_s0.py'
    names = {'capacity_weights', 'post_update', 'link_projection', 'l2n', 'effective_weights', 'transfer_mass'}
    nodes = [n for n in ast.parse(source.read_text(encoding='utf-8')).body
             if isinstance(n, ast.FunctionDef) and n.name in names]
    scope = dict(np=np, args=SimpleNamespace(r_max=.7), lda_map=Mock())
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), 'exec'), scope)
    return SimpleNamespace(**scope)


def test_capacity():
    h = helpers()
    raw = np.array([[.3, .6], [.3, .2], [.4, .1]])
    index = np.array([5, 2, 3])
    reduced = h.capacity_weights(raw, index, .5)
    np.testing.assert_array_equal(reduced, raw * [[.25, 1], [.5, .5], [1, .25]])
    assert np.all(reduced <= raw)
    rng = np.random.default_rng(29)
    scores = rng.random((13, 6))
    def update(score, w):
        return h.post_update(score, index, [0, 4], w)
    new = update(scores, reduced)
    np.testing.assert_array_equal(new[:, [0, 1, 4]], scores[:, [0, 1, 4]])
    np.testing.assert_array_equal(update(scores, h.capacity_weights(raw, index, 1.)), update(scores, raw))
    order = rng.permutation(len(scores))
    repeated = h.capacity_weights(raw, index, .5)
    np.testing.assert_array_equal(reduced, repeated)
    np.testing.assert_array_equal(update(scores[order], repeated), new[order])
    diag = h.transfer_mass(raw, np.array([[0, 0], [1, 0], [0, 1]], bool))
    assert diag['leak_e0'] == pytest.approx(.7)
    assert diag['correct_e1'] == pytest.approx(.2)
    assert diag['wrong_e1'] == pytest.approx(.3)


def test_link_maps():
    h = helpers()
    train = np.array([[0., 2.], [2., 0.]])
    x = np.array([[2., 1.], [1., 2.]])
    for name, expected in [('L1', .8), ('L2', 0.)]:
        z = h.link_projection(name, train, [4, 5], .5)(x)
        np.testing.assert_allclose(z @ z.T, [[1, expected], [expected, 1]])
    for name in ('L3cls', 'L3gem'):
        h.link_projection(name, train, [4, 5], .5)
        h.lda_map.assert_called_once_with(train, [4, 5], shrink=.5)
        h.lda_map.reset_mock()


def run(cmd):
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', PYTHONUTF8='1')
    result = subprocess.run(cmd, cwd=CODE, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    assert result.returncode == 0, result.stdout.decode('utf-8', 'replace')[-3000:]


def test_parity(tmp_path):
    cfg = json.loads(make_fixture(tmp_path/'data').read_text())['datasets']['rgbt']['101']
    folders = []
    for name, flags in [('reference', []), ('plain', []), ('L0', ['--link_variant', 'L0']), ('extra', driver.EXTRA)]:
        out = tmp_path/name
        out.mkdir()
        folders.append(out)
        cmd, _ = driver.command_for(SimpleNamespace(code=CODE), cfg, 'rgbt', 101, 2026, out, ['M4', 'M4id'],
                                    [2026], None, reference=name == 'reference', p0=True, grid='dev')
        run(cmd + flags)
    tag = 'rgbt_s101_split2026'
    for folder in folders[1:]:
        driver.compare(folders[0], folder, tag, 'extra' if folder.name == 'extra' else 'exact')
    driver.compare(folders[1], folders[0], tag, 'p0')
    with (folders[-1]/f'r12_{tag}_cells.csv').open() as stream:
        rows = {r['method']: r for r in csv.DictReader(stream)}
    for name in ('QE+M', 'QE+EM', 'QE+Const', 'QE+B2a-r50'):
        assert all(f'{name}@{i/10:g}' in rows for i in range(11))
        assert rows[name+'@0']['mAP'] == rows['QE-DBA']['mAP']
    assert len([k for k in rows if k.startswith('QE-DBA(')]) == 30
    assert rows['QE+EM@1']['R10'] == rows['QE+EM']['R10']
    assert rows['QE+B2a-r50@1']['mAP'] == rows['QE+B2a-r50']['mAP']
    with (folders[-1]/f'r12_{tag}_diag_cells.csv').open() as stream:
        assert {'leak_e0', 'correct_e1', 'wrong_e1'} <= set(next(csv.DictReader(stream)))
