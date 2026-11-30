"""Synthetic checks for donor-set evaluation and V8 interpretation."""
from contextlib import ExitStack, redirect_stdout
import csv
from io import StringIO
import json
from pathlib import Path
import pickle
import runpy
import sys
import tempfile
import unittest
from unittest.mock import patch
import warnings

import numpy as np
from threadpoolctl import threadpool_limits

from test_r17 import TRANSFER, make_archive
from tools.p4.r22 import core, driver, r22_judge


def softmax(logits, mask):
    logits = np.where(mask, logits, -np.inf)
    p = np.exp(logits - logits.max(axis=1, keepdims=True))
    return p / p.sum(axis=1, keepdims=True)


class DonorTests(unittest.TestCase):
    def update(self, availability, cosine=None, cap=1.0):
        availability = np.asarray(availability)
        j, f = np.flatnonzero(availability == 1), np.flatnonzero(availability == 0)
        front = np.array([[0.15, 0.44, 0.77, 0.32], [0.2, 0.9, 0.1, 0.5]])
        weights = np.full((len(j), len(f)), 0.8 / max(1, len(f)))
        cosine = np.ones((4, 4)) if cosine is None else cosine
        result, donors, transferred = core.donor_update(
            front, cosine, availability, j, f, weights, 5, cap, softmax)
        return front, result, donors, transferred

    def test_complete_only_limit_and_gate_cap(self):
        c = np.ones((4, 4))
        c[1:3, 1:3] = -1e6
        front, result, _, weights = self.update([0, 1, 1, 2], c, 0.3)
        np.testing.assert_allclose(result[:, 1:3], 0.7 * front[:, 1:3] + 0.3 * front[:, [0]],
                                   rtol=0, atol=1e-15)
        np.testing.assert_array_equal(result[:, [0, 3]], front[:, [0, 3]])
        np.testing.assert_array_equal(weights.sum(1), [0.3, 0.3])

    def test_empty_sets(self):
        for availability in ([2, 1, 1, 2], [0, 2, 2, 0]):
            front, result, _, weights = self.update(availability)
            np.testing.assert_array_equal(front, result)
            self.assertFalse(weights.any())

    def test_reciprocal_ir_uses_original_front_end(self):
        c = np.full((4, 4), -1e6)
        c[1, 2] = c[2, 1] = 1
        av = np.array([0, 1, 1, 2])
        front, result, h, weights = self.update(av, c)
        np.testing.assert_allclose(result[:, [1, 2]], 0.2 * front[:, [1, 2]] + 0.8 * front[:, [2, 1]],
                                   rtol=0, atol=1e-15)
        diag = core.donor_mass(weights, np.array([1, 2]), h, av, np.array([8, 7, 7, 7]))
        self.assertEqual(diag, dict(same_full=0., same_ir_only=0.8, other_full=0., other_ir_only=0.))

    def test_fit_kappa_uses_development_mask_and_both_donor_types(self):
        g = dict(tm=np.array([True, False]), y_any=np.array([True, True]),
                 J=np.array([1, 2]), Fi=np.array([0]), Ii=np.array([1, 2]),
                 CF=np.array([[0.0], [1.0]]), CI=np.array([[100., 0.02], [0., 100.]]),
                 SF=np.array([[False], [False]]), SI=np.array([[False, True], [True, False]]))
        self.assertEqual(core.fit_donor_kappa([(g, None)])[:2], (120, 1))
        g['CF'][0, 0] = g['CI'][0, 1]
        self.assertEqual(core.fit_donor_kappa([(g, None)])[0], 5)


class Rules(unittest.TestCase):
    def test_thresholds_and_interval_sign(self):
        def contrast(a, b, lo, hi):
            return {s: {'A': {'metrics': {'AP': dict(mean=a, lo=lo, hi=hi)}},
                        'B': {'metrics': {'AP': dict(mean=b)}}} for s in (101, 102, 103)}
        for a, b, lo, hi, expected in ((.30, -.10, .01, .5, 'V8a'),
                                        (-.30, .5, -.5, -.01, 'V8c'),
                                        (.29, .09, -.3, .3, 'V8b'),
                                        (.30, -.10, 0., .5, '不一致'),
                                        (.20, .10, -.1, .3, '不一致')):
            self.assertEqual(r22_judge.label(contrast(a, b, lo, hi)), expected)

    def test_disk_projection_limits_total_and_counts_existing_units(self):
        runner = driver.Runner.__new__(driver.Runner)
        runner.out = Path('.')
        runner.initial_free = 1000
        runner.records = [dict(bytes=31, reused=False)]
        with patch.object(driver.shutil, 'disk_usage', return_value=type('Disk', (), {'free': 969})()):
            with self.assertRaisesRegex(OSError, '80%'):
                runner.project_space(27)
            runner.project_space(2)


class ArchiveParity(unittest.TestCase):
    def test_default_donors_off_and_compact_opt_in(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rng = np.random.default_rng(17)
            blank = tuple(rng.standard_normal(32) for _ in range(2))
            for name, n, offset in (('dev', 40, 100000), ('test', 34, 800000)):
                np.savez(root / (name + '.npz'), **make_archive(rng, n, offset, 32, blank))
            train = make_archive(rng, 70, 900000, 32, blank)
            np.savez(root / 'train.npz', f_ir=train['clean/f_ir'],
                     raw_pids=train['clean/query_raw_pids'][::2][train['clean/img_pids']])
            common = ['--b12', '.', '--feats', root, '--base', 'dev', '--adapter', 'dev',
                      '--assign', 'none', '--tag', 'synthetic', '--skip_joint', '--test_seed', '7001',
                      '--assign_seeds', '7031', '--mixes', 'M0', 'M4', '--test_npz', root / 'test.npz',
                      '--link_map', 'train_lda', '--train_ir_npz', root / 'train.npz', '--perq_ext']
            base = ['B*', 'QE-DBA', 'QE+Const', 'QE+M']
            for folder, script, methods in (('r19', 'r19_variants.py', base),
                                             ('r22', 'r22_donor.py', base),
                                             ('donor', 'r22_donor.py', [*base, *core.DONOR_METHODS])):
                output = root / folder
                output.mkdir()
                argv = list(map(str, [TRANSFER / script, '--out', output, '--methods', *methods, *common]))
                original_load = np.load
                with ExitStack() as stack:
                    def load(*args, **kwargs):
                        value = original_load(*args, **kwargs)
                        if hasattr(value, 'close'):
                            stack.callback(value.close)
                        return value

                    stack.enter_context(patch.object(np, 'load', load))
                    stack.enter_context(patch.object(sys, 'argv', argv))
                    stack.enter_context(patch.object(sys, 'path', sys.path[:]))
                    stack.enter_context(redirect_stdout(StringIO()))
                    stack.enter_context(threadpool_limits(limits=1))
                    stack.enter_context(warnings.catch_warnings())
                    warnings.simplefilter('ignore', ResourceWarning)
                    runpy.run_path(argv[0], run_name='__main__')
            for pattern in ('*_cells.csv', '*_summary.csv', '*_selection.json', '*_perq.pkl', '*_perq_ext.pkl'):
                for old in (root / 'r19').glob(pattern):
                    self.assertEqual(old.read_bytes(), (root / 'r22' / old.name).read_bytes(), old.name)
            donor = root / 'donor'
            self.assertFalse(list(donor.glob('*_perq.pkl')))
            with next(donor.glob('*_perq_ext.pkl')).open('rb') as stream:
                records = pickle.load(stream)['records']
            self.assertEqual(len(records), 8)
            self.assertEqual({key[-1] for key in records}, set(core.QUERY_METHODS))
            for record in records.values():
                self.assertEqual(set(record), {'q', 'qid', 'AP', 'R1', 'R5', 'R10', 'mINP'})
            selection = json.loads(next(donor.glob('*_selection.json')).read_text())
            self.assertIn(next(x['r22_kappa'] for x in selection if 'r22_kappa' in x), core.KAPPAS)
            with next(donor.glob('*_donor_mass.csv')).open(newline='') as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 4)
            self.assertTrue({'same_full', 'same_ir_only', 'other_full', 'other_ir_only'} <= set(rows[0]))
