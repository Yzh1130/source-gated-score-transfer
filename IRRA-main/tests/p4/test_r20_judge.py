"""Synthetic statistics for specification v2.1 and supplements 1, 2."""
import collections
import copy
import csv
import json
from pathlib import Path
import pickle
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

CODE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE))
from tools.p4.r20 import r20_judge as j
from tools.p4.r19.r19_judge import frozen_boot


def record(q, pid, value=50):
    q, pid = np.asarray(q), np.asarray(pid)
    return dict(q=q, qid=pid, AP=np.full(len(q), value, float), R1=np.ones(len(q), np.uint8),
                R5=np.ones(len(q), np.uint8), R10=np.ones(len(q), np.uint8), mINP=np.full(len(q), value, float))


class Q1Data:
    def __init__(self, gain=.31, cost=0., low_g=.01, low_c=.01, n=10, positive_a=10,
                 positive_b=10, safe_ap=0., safe_r1=0., safe_diff=0.):
        self.gain, self.cost, self.low_g, self.low_c = gain, cost, low_g, low_c
        self.n, self.pa, self.pb = n, positive_a, positive_b
        self.sa, self.sr, self.sd = safe_ap, safe_r1, safe_diff

    def folds(self, methods, mixes):
        return {(2026 + i // 2, i % 2) for i in range(self.n)}

    def pair(self, left, right, group='A', metric='AP', bootstrap=True, folds=None):
        if group == 'B':
            value = self.sd if right != 'QE-DBA' else self.sr if metric == 'R1' else self.sa
            low = value - .01
        else:
            value = self.gain if metric == 'AP' else self.cost
            low = self.low_g if metric == 'AP' else self.low_c
            if folds is not None and len(folds) == 1:
                split, fold = next(iter(folds)); index = (split - 2026) * 2 + fold
                value = 1. if index < (self.pa if metric == 'AP' else self.pb) else -1.
        return dict(mean=value, lo=low, hi=value + .2, n_q=3, n_id=2)


def curve_data(n=10, dq_gain=1.5):
    rows = []
    for i in range(n):
        for mix in j.A:
            for method, value in [('QE-DBA', 0), ('QE+M@1,1', 1), ('QE+DQ@1,1', dq_gain),
                                  ('QE+M@0.1', 99)]:
                rows.append(dict(split=2026 + i // 2, fold=i % 2, evalset='half', mixture=mix,
                                 aseed=2026, method=method, mAP=50 + value, R10=90))
    return j.SeedData({}, cells=rows)


def q3_columns(nfold=10, bad=0):
    items = collections.defaultdict(list); fit = collections.defaultdict(list)
    u = np.linspace(0, 1, 30)
    for f in range(nfold):
        for name, value in dict(split=np.full(30, 2026 + f // 2), fold=np.full(30, f % 2),
                                E=np.ones(30, bool), u=u, r_M=np.roll(u, 6),
                                r_DQ=u if f < nfold - bad else 1 - u).items():
            items[name].extend(value)
        for name, value in dict(split=np.full(30, 2026 + f // 2), fold=np.full(30, f % 2),
                                u=u, r_M_fit=np.roll(u, 6), r_DQ_fit=u).items():
            fit[name].extend(value)
    return {k: np.asarray(v) for k, v in items.items()}, {k: np.asarray(v) for k, v in fit.items()}


class AggregationTests(unittest.TestCase):
    def test_query_then_mixture_then_group_and_duplicate_record_means(self):
        rows = [('M4', 0, 1, 0), ('M4', 0, 1, 2), ('M4', 1, 2, 5),
                ('M9', 0, 1, 10), ('M9', 1, 2, 20)]
        result = j.aggregate_rows(rows)
        self.assertEqual(result['mean'], 9.)
        self.assertEqual(result['n_q'], 2)

    def test_cluster_resampling_exact_frozen_implementation(self):
        values = np.array([1., 1., 1., 8., -2.]); ids = np.array([7, 7, 7, 9, 10])
        rows = [(mix, q, ids[q], values[q] + delta) for mix, delta in [('M4', 0), ('M9', 2)]
                for q in range(5) for _ in range(3)]
        got = j.aggregate_rows(rows)
        expected = frozen_boot(values + 1, ids)
        np.testing.assert_array_equal([got['mean'], got['lo'], got['hi']], expected)
        # Sampling queries separately gives a different interval: the three
        # records of PID 7 must move as one identity cluster.
        wrong = frozen_boot(values + 1, np.arange(5))
        self.assertNotEqual((got['lo'], got['hi']), wrong[1:])

    def test_pid_repetition_moves_every_mixture_and_query_occurrence_together(self):
        rows = [('M4', q, 1 if q < 8 else 2, 0 if q < 8 else 100) for q in range(9)]
        rows += [('M9', q, 1 if q < 8 else 2, 0 if q < 8 else 100) for q in range(9)]
        got = j.aggregate_rows(rows)
        self.assertEqual(got['mean'], 100 / 9)
        self.assertEqual((got['lo'], got['hi']), (0., 100.))

    def test_unequal_query_sets_keep_equal_mixture_weight_in_each_cluster_draw(self):
        rows = [('M4', 0, 1, 2.), ('M4', 1, 2, 3.), ('M4', 2, 3, 8.),
                ('M9', 0, 1, 2.), ('M9', 1, 2, 3.), ('M9', 2, 3, 8.), ('M9', 3, 1, 9.)]
        got = j.aggregate_rows(rows)
        rng = np.random.default_rng(7); samples = []
        for _ in range(4000):
            draw = rng.integers(1, 4, 3)
            means = []
            for mix in ('M4', 'M9'):
                sampled = [value for pid in draw for mixture, _, identity, value in rows
                           if mixture == mix and identity == pid]
                means.append(np.mean(sampled))
            samples.append(np.mean(means))
        self.assertEqual(got['mean'], np.mean([13 / 3, 22 / 4]))
        np.testing.assert_allclose([got['lo'], got['hi']], np.percentile(samples, [2.5, 97.5]), atol=1e-12, rtol=0)

    def test_actual_seed_pair_cells_agree_and_identity_alignment_is_strict(self):
        records = {}
        for fold in range(2):
            for mix in j.A:
                for seed in (2026, 2027):
                    for method, ap in [('QE-DBA', 50), ('X', 52)]:
                        records[(2026, fold, 'half', mix, seed, method)] = record([fold * 2, fold * 2 + 1], [1, 2], ap)
        data = j.SeedData(records)
        pair = data.pair('X', 'QE-DBA')
        self.assertEqual(pair['mean'], 2)
        self.assertEqual(pair['lo'], 2)
        self.assertEqual(data.pair('X', 'QE-DBA', metric='R10')['mean'], 0)
        broken = copy.deepcopy(records)
        next(r for key, r in broken.items() if key[-1] == 'X')['qid'][0] = 999
        with self.assertRaisesRegex(ValueError, 'identities'):
            j.SeedData(broken).pair('X', 'QE-DBA')


class Q1Tests(unittest.TestCase):
    def test_a_and_b_paths_and_exact_b_wording(self):
        a = j.q1_seed(Q1Data())
        self.assertTrue(a['passed']); self.assertEqual(a['passed_via'], ['a'])
        b = j.q1_seed(Q1Data(gain=-.1, cost=.31))
        self.assertTrue(b['passed']); self.assertEqual(b['passed_via'], ['b'])
        self.assertEqual(b['wording_b'], j.B_WORDING)

    def test_unrounded_threshold_lower_bound_and_B_safety(self):
        for overrides in (dict(gain=.3 - 1e-12), dict(cost=-.10000000001), dict(low_g=0),
                          dict(safe_ap=-.3000000001), dict(safe_r1=-.3000000001), dict(safe_diff=-.1000000001)):
            with self.subTest(overrides=overrides):
                self.assertFalse(j.q1_seed(Q1Data(**overrides))['passed'])
        self.assertTrue(j.q1_seed(Q1Data(gain=.3, cost=-.1, safe_ap=-.3, safe_r1=-.3, safe_diff=-.1))['passed'])

    def test_fold_evaluability_and_ceiling_proportion(self):
        self.assertFalse(j.q1_seed(Q1Data(n=7))['evaluable'])
        self.assertTrue(j.q1_seed(Q1Data(n=8, positive_a=6))['passed'])
        self.assertFalse(j.q1_seed(Q1Data(n=8, positive_a=5))['passed'])
        self.assertTrue(j.q1_seed(Q1Data(n=10, positive_a=7))['passed'])

    def test_rgbnt_nonharm_does_not_require_primary_improvement(self):
        self.assertTrue(j.q1_seed(Q1Data(gain=-.3, cost=-.3))['rgbnt_nonharm'])
        self.assertFalse(j.q1_seed(Q1Data(gain=-.300000001, cost=0))['rgbnt_nonharm'])
        self.assertFalse(j.q1_seed(Q1Data(n=7))['rgbnt_nonharm'])

    def test_display_near_threshold_keeps_unrounded_value(self):
        value = .3000000001
        self.assertIn(repr(value), j.display(value, .3))
        self.assertEqual(j.display(.34, .3), '0.34')

    def test_native_and_R2_comparisons_have_statistics_without_decisions(self):
        for dq, main in [('QE+DQ', 'QE+M'), ('QE+DQ~R2', 'QE+M~R2')]:
            values = j.descriptive_comparison(Q1Data(), dq, main)
            self.assertEqual(values['label'], '只报告，不判定')
            self.assertNotIn('passed', values)
            self.assertNotIn('condition_a', values)
            self.assertEqual(values['delta_G']['mean'], .31)


class Q2Q3Tests(unittest.TestCase):
    def test_envelope_uses_comma_curves_and_small_cost_rule(self):
        data = curve_data()
        result = j.q2_seed(data)
        self.assertAlmostEqual(result['S2'], .5)
        self.assertTrue(result['passed'])
        self.assertEqual(result['n_folds'], 10)
        self.assertTrue(all(point[1] < 10 for point in j.curve_points(data, 'QE+M@')))

    def test_q2_fold_floor_and_incomplete_grid_are_explicit(self):
        self.assertFalse(j.q2_seed(curve_data(7))['evaluable'])
        data = curve_data()
        data.cells = [r for r in data.cells if not (r['split'] == 2026 and r['fold'] == 0 and
                      r['mixture'] == 'M9' and r['method'] == 'QE+DQ@1,1')]
        self.assertEqual(j.q2_seed(data)['n_folds'], 9)

    def test_q2_missing_assignment_cell_excludes_entire_fold(self):
        data = curve_data()
        rows = []
        for original in data.cells:
            if original['method'] == 'QE+M@0.1':
                continue
            for aseed in (2026, 2027, 2028):
                row = dict(original, aseed=aseed)
                rows.append(row)
                if row['method'] != 'QE-DBA':
                    rows.append(dict(row, method=row['method'].split('@')[0] + '@0.2,0.5',
                                     mAP=row['mAP'] + .1))
        data.cells = [row for row in rows if not (row['split'] == 2026 and row['fold'] == 0
                      and row['mixture'] == 'M4' and row['aseed'] == 2027
                      and row['method'] == 'QE+M@0.2,0.5')]
        # Both method names survive in every mixture. Only a cell-key check can
        # detect this incomplete point instead of silently comparing unequal grids.
        result = j.q2_seed(data)
        self.assertEqual(result['n_folds'], 9)
        self.assertEqual(len(result['incomplete_folds']), 1)
        self.assertEqual((result['incomplete_folds'][0]['split'], result['incomplete_folds'][0]['fold']), (2026, 0))
        self.assertIn('配对分配单元', result['incomplete_folds'][0]['reason'])
        expected = j.q2_seed(j.SeedData({}, cells=[row for row in rows
                            if (row['split'], row['fold']) != (2026, 0)]))
        self.assertEqual(result['S2'], expected['S2'])

    def test_q2_selection_grid_detects_point_absent_from_all_cells(self):
        data = curve_data()
        data.selections = [dict(split=2026, fold=0, r20_table=[
            {'lambda': 1., 'eta': 1.}, {'lambda': .2, 'eta': .5}])]
        result = j.q2_seed(data)
        self.assertEqual(result['n_folds'], 0)
        self.assertEqual(len(result['incomplete_folds']), 10)
        self.assertFalse(result['evaluable'])
        self.assertFalse(result['passed'])

    def test_q3_rank_auc_mse_isotonic_uses_fit_rows(self):
        items, fit = q3_columns(1)
        result = j.q3_fold(items, fit)
        self.assertTrue(result['evaluable'])
        self.assertGreater(result['delta_rho'], .1)
        self.assertEqual(result['MSE']['raw_DQ'], 0)
        fit['u'] = np.zeros_like(fit['u'])
        altered = j.q3_fold(items, fit)
        self.assertAlmostEqual(altered['MSE']['isotonic_DQ'], float(np.mean(items['u'] ** 2)))
        self.assertEqual(altered['affine']['label'], '不可部署参考')

    def test_all_q3_na_rules(self):
        items, fit = q3_columns(1)
        for key, change, expected in [('short', None, '行数'), ('r_M', np.zeros(30), '常数'),
                                      ('u', np.tile(np.arange(4) / 4, 8)[:30], '不同取值')]:
            values = copy.deepcopy(items)
            if key == 'short': values = {k: v[:19] for k, v in values.items()}
            else: values[key] = change
            with self.subTest(key=key):
                self.assertIn(expected, j.q3_fold(values, fit)['reason'])
        values = copy.deepcopy(items); values['u'] = np.linspace(.6, .9, 30)
        result = j.q3_fold(values, fit)
        self.assertTrue(result['evaluable']); self.assertIsNone(result['AUC_difference'])
        self.assertEqual(result['AUC_reason'], '单类')

    def test_q3_spearman_na_retains_independently_defined_diagnostics(self):
        items, fit = q3_columns(1)
        cases = {'short': {key: value[:19] for key, value in items.items()},
                 'constant_gate': dict(items, r_M=np.full(30, .4)),
                 'discrete_target': dict(items, u=np.tile([0., .25, .75, 1.], 8)[:30])}
        from sklearn.metrics import roc_auc_score
        for name, values in cases.items():
            with self.subTest(name=name):
                result = j.q3_fold(values, fit)
                self.assertFalse(result['evaluable'])
                self.assertIsNone(result['delta_rho'])
                for signal, field in [('r_M', 'M'), ('r_DQ', 'DQ')]:
                    self.assertEqual(result['AUC_' + field],
                                     roc_auc_score(values['u'] >= .5, values[signal]))
                    self.assertEqual(result['MSE']['raw_' + field],
                                     float(np.mean((values[signal] - values['u']) ** 2)))
                    self.assertIsNotNone(result['MSE']['isotonic_' + field])
                    self.assertIsNotNone(result['reliability_' + field])
                self.assertIsNotNone(result['MSE']['affine_M'])
                self.assertEqual(result['affine']['label'], '不可部署参考')

    def test_q3_na_diagnostics_apply_own_empty_nonfinite_single_class_rules(self):
        items, fit = q3_columns(1)
        values = dict(items, r_DQ=np.full(30, np.nan))
        result = j.q3_fold(values, fit)
        self.assertFalse(result['evaluable'])
        self.assertIsNotNone(result['AUC_M'])
        self.assertIsNone(result['AUC_DQ'])
        self.assertIsNotNone(result['MSE']['raw_M'])
        self.assertIsNone(result['MSE']['raw_DQ'])
        values = dict(items, u=np.ones(30))
        result = j.q3_fold(values, fit)
        self.assertFalse(result['evaluable'])
        self.assertIsNone(result['AUC_M'])
        self.assertEqual(result['AUC_reason'], '单类')
        self.assertIsNotNone(result['MSE']['raw_M'])
        result = j.q3_fold({key: value[:0] for key, value in items.items()}, fit)
        self.assertFalse(result['evaluable'])
        self.assertEqual(result['AUC_reason'], '无评估行')
        self.assertIsNone(result['MSE']['raw_M'])
        self.assertIsNone(result['reliability_M'])

    def test_q3_seed_fold_limit_and_positive_fraction(self):
        items, fit = q3_columns(7)
        self.assertFalse(j.q3_seed(j.SeedData({}, items=items, fitrows=fit))['evaluable'])
        for bad, expected in [(2, True), (3, False)]:
            items, fit = q3_columns(10, bad)
            self.assertEqual(j.q3_seed(j.SeedData({}, items=items, fitrows=fit))['passed'], expected)

    def test_reliability_skips_empty_equal_width_bins(self):
        result = j.reliability(np.array([0., .2, 1.]), np.array([0., .5, 1.]))
        self.assertEqual([r['bin'] for r in result['bins']], [0, 2, 9])
        self.assertAlmostEqual(result['ECE'], .1)


class RouteFactorialTests(unittest.TestCase):
    def test_all_routes_evaluability_notes_and_rgbnt_note(self):
        for truth, expected in [((1, 0, 0), 'P1-full'), ((0, 1, 0), 'P1-cal'),
                                ((0, 0, 1), 'stop'), ((0, 0, 0), 'P1-inputs')]:
            args = [dict(evaluable=True, passed=bool(x)) for x in truth]
            self.assertEqual(j.choose_route(*args)['route'], expected)
        args = [dict(evaluable=False, passed=True, reason='少于8折')] * 3
        got = j.choose_route(*args, rgbnt_harm=True)
        self.assertEqual(got['route'], 'P1-inputs')
        self.assertTrue(all(name in got['display'] for name in ('Q1', 'Q2', 'Q3', '(RGBNT有损)')))

    def test_three_seed_requirement_is_all_not_mean(self):
        rows = {s: {'Q1': dict(evaluable=True, passed=s != 103)} for s in j.SEEDS}
        self.assertFalse(j.combine_seed_criteria(rows, 'Q1')['passed'])

    def test_truth_and_wc_factorial_arithmetic(self):
        class Values:
            def linear(self, coefficient, group='A', metric='AP', bootstrap=True):
                v = {'QE+M': 1, 'QE+OrcE': 3, 'QE+OrcA': 4, 'QE+Orc': 9,
                     'QE+M-wc': .4, 'QE+M-cc': .3, 'QE-DBA': 0}
                return {'mean': sum(v[k] * value for k, value in coefficient.items())}
        truth = j.truth_factorial(Values())['contrasts']
        self.assertEqual(truth['interaction']['AP']['mean'], 3)
        self.assertEqual(truth['symmetric_gate']['AP']['mean'], 3.5)
        self.assertEqual(truth['symmetric_association']['AP']['mean'], 4.5)
        wc = j.contribution_factorial(Values(), 'QE+M')['contrasts']
        self.assertAlmostEqual(wc['wrong_contribution_effect']['A']['AP']['mean'], .6)
        self.assertAlmostEqual(wc['correct_contribution_effect']['B']['R10']['mean'], .7)
        self.assertAlmostEqual(wc['interaction']['A']['AP']['mean'], .3)

    def test_loss_summary_counts_and_entrant_weighted_averages(self):
        rows = [dict(method='QE+M', K=10, lost_count=2, gained_count=1, k1_count=1,
                     e1=1, e2=1, e3=0, e4=0, n_ir_entrants=n, mean_u=u,
                     mean_corr=u * 2, mean_wrong=-u) for n, u in [(1, .1), (3, .9)]]
        result = j.loss_summary(rows)['QE+M|K10']
        self.assertEqual(result['lost_count'], 4)
        self.assertEqual(result['n_ir_entrants'], 4)
        self.assertAlmostEqual(result['mean_u'], .7)
        self.assertAlmostEqual(result['mean_wrong'], -.7)

    def test_nested_gate_selection_and_fit_timing_summary(self):
        gate = dict(dq_status='fit', mean_u=.2, mean_u_given_E1=.4, E_rate=.5, selfcheck_max_abs=1e-9,
                    timings=dict(u_seconds=.1, dq_fit_seconds=.4, src2N_fit_seconds=.2),
                    r20_selection={'M': {'R1': dict(**{'lambda': .5}, eta=1, feasible=True)},
                                   'DQ': {'R1': dict(**{'lambda': .7}, eta=2, feasible=False)}})
        result = j.gate_summary([gate])
        self.assertEqual(result['selections']['QE+DQ~R1']['infeasible'], 1)
        self.assertEqual(result['selections']['QE+M~R1']['distribution'], {'0.5,1': 1})
        self.assertEqual(result['dq_to_src2N_fit_ratio'], 2)


class CameraTests(unittest.TestCase):
    def test_gate_feature_reconstruction_and_gallery_weighted_replacements(self):
        n = 6
        items = dict(split=np.full(n, 2026), fold=np.zeros(n), E=np.ones(n, bool),
                     evalset=np.full(n, 'half'), mixture=np.array(['M4', 'M9', 'M9', 'M9', 'Mcam1', 'Mcam1']),
                     aseed=np.full(n, 2026), f1F=np.array([.1, .3, .3, .3, .9, .9]),
                     delta=np.full(n, .2), kappa=np.array([.1, .9, .9, .9, .6, .6]), pI=np.full(n, .4))
        model = dict(coef=[[1., 2., 3., 4.]], intercept=[-1.])
        gate = dict(split=2026, fold=0, src2N=model, dq=model,
                    standardization=dict(mu_x=[0., 0.], sd_x=[1., 1.], mu_c2=[0., 0.], sd_c2=[1., 1.]))
        items['r_M'] = j.gate_probability(items, gate)
        items['r_DQ'] = items['r_M'].copy()
        rows = j.camera_attribution(items, [gate])
        values = rows[0]['replacement_values']
        self.assertAlmostEqual(values['f1F'], .25)
        self.assertAlmostEqual(values['kappa'], .5)  # Two galleries, not four item rows.
        self.assertEqual(len(rows[0]['heads']['src2N']['mean_r']), 8)
        mcam_rows = j.subset_columns(items, items['mixture'] == 'Mcam1')
        replacements = {'kappa': .5}
        matrices = []
        column_stack = np.column_stack

        def capture_matrix(columns):
            matrix = column_stack(columns)
            matrices.append(matrix)
            return matrix

        with patch.object(j.np, 'column_stack', side_effect=capture_matrix):
            expected = j.gate_probability(mcam_rows, gate, replacements=replacements).mean()
        matrix, = matrices
        np.testing.assert_array_equal(matrix, np.stack([
            mcam_rows['f1F'], mcam_rows['delta'], np.full(len(mcam_rows['E']), replacements['kappa']),
            mcam_rows['pI'],
        ], axis=1))
        self.assertEqual(rows[0]['heads']['src2N']['mean_r']['kappa'], expected)

    def test_camhomo_context_includes_zero_receiver_gallery_and_insufficient_cams(self):
        items = dict(split=np.array([2026, 2026]), fold=np.array([0, 0]), E=np.array([1, 1]),
                     evalset=np.array(['half', 'half']), mixture=np.array(['M4', 'Mcam1']), aseed=np.array([2026, 2026]),
                     f1F=np.array([.1, .8]), delta=np.array([.2, .2]), kappa=np.array([.1, .7]), pI=np.array([.4, .4]))
        model = dict(coef=[[1., 2., 3., 4.]], intercept=[-1.])
        gate = dict(split=2026, fold=0, src2N=model, dq=None,
                    standardization=dict(mu_x=[0., 0.], sd_x=[1., 1.], mu_c2=[0., 0.], sd_c2=[1., 1.]))
        items['r_M'] = j.gate_probability(items, gate); items['r_DQ'] = np.full(2, np.nan)
        cameras = [dict(split=2026, fold=0, evalset='half', mixture=mix, aseed=2026,
                        kappa=kappa, pI=.4, n_bothcam_ids=3) for mix, kappa in [('M4', .1), ('M9', .9)]]
        result = j.camera_attribution(items, [gate], cameras)
        self.assertAlmostEqual(result[0]['replacement_values']['kappa'], .5)
        cameras[0]['n_bothcam_ids'] = 2
        result = j.camera_attribution(items, [gate], cameras)
        self.assertEqual(result[0]['status'], '开发集不可识别')
        self.assertEqual(result[0]['reason'], '样本不足')

    def test_insufficient_camera_fold_is_not_aggregated(self):
        cameras = [dict(split=2026, fold=0, evalset='half', mixture='Mcam1', aseed=2026,
                        n_bothcam_ids=2, h=.8, h_I=.3, h_within=1., h_cross=0., z=5, flag='insufficient')]
        result = j.camera_diagnostics(j.SeedData({}, camhomo=cameras))
        self.assertEqual(result['Mcam']['Mcam1']['label'], '样本不足')
        self.assertIsNone(result['Mcam']['Mcam1']['methods']['QE+M']['metrics']['AP']['mean'])
        self.assertEqual(result['mixtures']['Mcam1']['h'], .8)
        self.assertEqual(result['mixtures']['Mcam1']['insufficient_fraction'], 1.)


def camera_fixture(mcam_kappa=(.85, .85), b_kappa=(.8, .8), row_counts=(1, 9)):
    """Two fits, five A/three B mixes and all three assignment galleries."""
    columns = collections.defaultdict(list); gates = []; cameras = []
    for fold in range(2):
        coefficient = 20. if fold == 0 else 40.
        gate = dict(split=2026, fold=fold, src2N=dict(coef=[[0., 0., coefficient, 0.]], intercept=[-.95 * coefficient]),
                    dq=dict(coef=[[0., 0., 0., 0.]], intercept=[0.]),
                    standardization=dict(mu_x=[0., 0.], sd_x=[1., 1.], mu_c2=[0., 0.], sd_c2=[1., 1.]))
        gates.append(gate)
        for mix in (*j.A, *j.B, 'Mcam1', 'Mcam2'):
            kappa = 1. if mix in j.A else b_kappa[fold] if mix in j.B else mcam_kappa[fold]
            for aseed in (2026, 2027, 2028):
                camera = dict(split=2026, fold=fold, evalset='half', mixture=mix, aseed=aseed,
                              kappa=kappa, pI=.7, n_bothcam_ids=3, flag='insufficient' if mix.startswith('Mcam') else 'ok',
                              z=2., h=.5, h_within=.5, h_cross=.5)
                cameras.append(camera)
                n = row_counts[fold] if mix.startswith('Mcam') else 1
                for index in range(n):
                    for key, value in dict(split=2026, fold=fold, evalset='half', mixture=mix, aseed=aseed,
                                           E=True, f1F=.5, delta=.4, kappa=kappa, pI=.7).items():
                        columns[key].append(value)
    items = {key: np.asarray(value) for key, value in columns.items()}
    items['r_M'] = np.empty(len(items['E'])); items['r_DQ'] = np.empty(len(items['E']))
    for gate in gates:
        mask = items['fold'] == gate['fold']; rows = j.subset_columns(items, mask)
        items['r_M'][mask] = j.gate_probability(rows, gate)
        items['r_DQ'][mask] = j.gate_probability(rows, gate, 'dq')
    return items, gates, cameras


class CameraSupplementTests(unittest.TestCase):
    def test_reading_exact_thresholds_and_all_four_single_terms(self):
        def reading(**values):
            means = {name: 0. for name in j.CAMERA_CONFIGS}; means.update(values)
            return j.camera_reading(means)
        self.assertEqual(reading(kappa=.30, delta=.099), 'κ̂ 主导')
        self.assertEqual(reading(kappa=.30, delta=.10), '其他')
        self.assertEqual(reading(kappa=.099, delta=.30), 'Δ 主导')
        self.assertEqual(reading(kappa=.10, delta=.30), '其他')
        self.assertEqual(reading(**{'kappa': .299, 'pI': .299, 'delta': .299, 'f1F': .299, 'kappa+pI': .30}), '共同作用')
        self.assertEqual(reading(**{'f1F': .30, 'kappa+pI': .40}), '其他')
        self.assertEqual(reading(**{'f1F+delta': .30}), '共同作用')
        self.assertEqual(reading(**{'kappa+pI+f1F+delta': .30}), '共同作用')
        self.assertEqual(j.camera_reading({}), '开发集不可识别')

    def test_eight_configs_fold_equal_mean_and_gallery_weighting(self):
        items, gates, cameras = camera_fixture(mcam_kappa=(.7, .9))
        attribution = j.camera_attribution(items, gates, cameras)
        result = j.camera_support(items, gates, cameras, attribution)
        self.assertEqual(len(result['attribution_rows']), 2 * 2 * 2 * 8)
        for row in attribution:
            self.assertEqual(row['n_context_galleries'], 15)
            self.assertEqual(set(row['heads']['src2N']['mean_r']), set(j.CAMERA_CONFIGS))
            mask = (items['fold'] == row['fold']) & (items['mixture'] == row['mixture'])
            for names, config in zip(j.CAMERA_VARIANTS, j.CAMERA_CONFIGS):
                expected = j.gate_probability(j.subset_columns(items, mask), gates[row['fold']],
                                             replacements={name: row['replacement_values'][name] for name in names}).mean()
                self.assertEqual(row['heads']['src2N']['mean_r'][config], expected)
        summary = next(row for row in result['attribution_summary'] if row['mixture'] == 'Mcam1' and row['gate'] == 'r_M')
        folds = [row for row in attribution if row['mixture'] == 'Mcam1']
        expected = np.mean([row['heads']['src2N']['mean_r']['original'] for row in folds])
        wrong = np.average([row['heads']['src2N']['mean_r']['original'] for row in folds], weights=[row['n_rows'] for row in folds])
        self.assertEqual(summary['mean_r']['original'], expected)
        self.assertNotEqual(expected, wrong)
        self.assertAlmostEqual(result['support'][0]['kappa_mcam_mean'], .8)
        self.assertAlmostEqual(result['support'][0]['kappa_B_median'], .8)

    def test_three_conditions_both_mixes_partial_and_seed_unidentifiable(self):
        items, gates, cameras = camera_fixture()
        def assess(rows):
            return j.camera_support(items, gates, rows, j.camera_attribution(items, gates, rows))
        result = assess(cameras)
        self.assertEqual(result['seed_verdict'], '开发集支持')
        for row in result['support']:
            self.assertEqual((row['cond1'], row['cond2'], row['cond3']), (True, True, True))
            self.assertEqual(row['reading_M'], 'κ̂ 主导')
            self.assertEqual(row['reading_DQ'], '其他')
            self.assertEqual(row['n_eval_folds'], 2)
        partial = [dict(row, flag='ok') if row['mixture'] == 'Mcam2' and row['aseed'] == 2026 else row for row in cameras]
        result = assess(partial)
        self.assertEqual(result['seed_verdict'], '部分支持（仅 Mcam1）')
        self.assertFalse(result['support'][1]['cond3'])
        self.assertAlmostEqual(result['support'][1]['mcam_insufficient_frac'], 2 / 3)
        self.assertEqual(result['support'][1]['unmet_conditions'], ['cond3'])
        bad_z = [dict(row, z=np.nextafter(2., -np.inf)) if row['mixture'] in j.B else row for row in cameras]
        self.assertEqual(assess(bad_z)['seed_verdict'], '不支持')
        missing_b = [dict(row, flag='insufficient') if row['mixture'] in j.B else row for row in cameras]
        result = assess(missing_b)
        self.assertIsNone(result['support'][0]['cond3'])
        self.assertIn('条件 3 为 NA', ';'.join(result['support'][0]['reasons']))
        self.assertEqual(result['seed_verdict'], '不支持')
        too_few = [dict(row, n_bothcam_ids=2) for row in cameras]
        result = assess(too_few)
        self.assertEqual(result['seed_verdict'], '开发集不可识别')
        self.assertEqual(result['support'][0]['n_eval_folds'], 0)
        self.assertEqual(result['attribution_rows'], [])

    def test_b_median_uses_all_folds_and_only_original_reading_decides_cond1(self):
        items, gates, cameras = camera_fixture(mcam_kappa=(.7, .7), b_kappa=(.6, .99))
        cameras = [dict(row, n_bothcam_ids=2) if row['fold'] == 1 else row for row in cameras]
        result = j.camera_support(items, gates, cameras, j.camera_attribution(items, gates, cameras))
        self.assertEqual(result['support'][0]['n_eval_folds'], 1)
        self.assertAlmostEqual(result['support'][0]['kappa_B_median'], .795)
        self.assertFalse(result['support'][0]['cond2'])
        # The DQ reading cannot supply condition 1 when the original gate has no response.
        items, gates, cameras = camera_fixture()
        for gate in gates:
            gate['src2N'], gate['dq'] = gate['dq'], gate['src2N']
        items['r_M'], items['r_DQ'] = items['r_DQ'], items['r_M']
        result = j.camera_support(items, gates, cameras, j.camera_attribution(items, gates, cameras))
        self.assertEqual(result['support'][0]['reading_M'], '其他')
        self.assertEqual(result['support'][0]['reading_DQ'], 'κ̂ 主导')
        self.assertFalse(result['support'][0]['cond1'])
        self.assertEqual(result['seed_verdict'], '不支持')

    def test_per_fold_replacements_use_only_a_e1_rows(self):
        items, gates, cameras = camera_fixture()
        for gate in gates:
            mask = (items['fold'] == gate['fold']) & np.isin(items['mixture'], j.A)
            indexes = np.flatnonzero(mask)
            items['E'][indexes[0]] = False
            items['f1F'][indexes[0]] = 100.
            items['delta'][indexes[0]] = 100.
        # These source rows are only used for replacement statistics, so recompute
        # stored values as well to keep the fixture internally aligned.
        for gate in gates:
            mask = items['fold'] == gate['fold']; rows = j.subset_columns(items, mask)
            items['r_M'][mask] = j.gate_probability(rows, gate)
            items['r_DQ'][mask] = j.gate_probability(rows, gate, 'dq')
        result = j.camera_attribution(items, gates, cameras)
        for row in result:
            self.assertEqual(row['replacement_values']['f1F'], .5)
            self.assertAlmostEqual(row['replacement_values']['delta'], .4)

    def test_csv_contract_and_summary_ties_keep_unrounded_candidates(self):
        items, gates, cameras = camera_fixture()
        attribution = j.camera_attribution(items, gates, cameras)
        camera = j.camera_support(items, gates, cameras, attribution)
        candidate = dict(**{'lambda': .1}, eta=1., mean_dmAP=.1000000000001,
                         dmAP=[.1] * 5, dR1=[0.] * 5, dR10=[0.] * 5)
        data = j.SeedData({}, selections=[dict(split=2026, fold=0, method='QE+M~R1', tie_triggered=True,
                                              tie_objective='mean_dmAP', tie_candidates=[candidate, dict(candidate, eta=.75)])])
        ties = j.selection_ties(data)
        self.assertEqual(ties[0]['candidates'][0], candidate)
        qitems, fit = q3_columns()
        row = dict(Q1=j.q1_seed(Q1Data()), Q2=j.q2_seed(curve_data()), Q3=j.q3_seed(j.SeedData({}, items=qitems, fitrows=fit)),
                   diagnostics=dict(cameras=camera), selection_ties=ties)
        result = dict(dataset_results={'rgbnt': {101: row}}, route={'display': 'P1-full'}, camera_supported_seed_count=1)
        lines = '\n'.join(j.summary_lines(result))
        self.assertIn('只描述，不作方法结论', lines)
        self.assertIn('相机诊断=开发集支持', lines)
        self.assertIn('二维选择近并列 split=2026 fold=0 method=QE+M~R1', lines)
        self.assertIn('0.1000000000001', lines)
        with tempfile.TemporaryDirectory() as temp:
            j.write_camera_reports(result, temp)
            attribution_path = Path(temp) / 'cam_attribution.csv'
            self.assertNotIn(b'\r', attribution_path.read_bytes())
            with attribution_path.open(encoding='utf8', newline='') as stream:
                reader = csv.DictReader(stream); rows = list(reader)
                self.assertEqual(reader.fieldnames, ['seed','mixture','gate','split','fold','config','n_rows','mean_r'])
            self.assertEqual(len(rows), 64)
            self.assertEqual({row['gate'] for row in rows}, {'r_M', 'r_DQ'})
            with (Path(temp) / 'cam_support.csv').open(encoding='utf8', newline='') as stream:
                reader = csv.DictReader(stream); rows = list(reader)
                self.assertEqual(reader.fieldnames, ['seed','mixture','reading_M','reading_DQ','kappa_mcam_mean','kappa_B_median',
                                 'zB_median','mcam_insufficient_frac','cond1','cond2','cond3','verdict','n_eval_folds'])
            self.assertEqual(len(rows), 2)
            self.assertEqual({row['verdict'] for row in rows}, {'开发集支持'})


def make_unit(root, dataset='rgbt', seed=101, split=2026, gate_x_status=None):
    root = Path(root); directory = root / dataset / f's{seed}_split{split}'; directory.mkdir(parents=True)
    methods = [('QE-DBA', 50), ('QE+M', 51)]
    item_columns, fit_columns = j.ITEM_COLUMNS, j.FIT_COLUMNS
    if gate_x_status:
        methods.extend((method, 51) for method in j.P1_METHODS if gate_x_status == 'fit' or 'DQX' not in method)
        item_columns += ('r_MX', 'r_DQX')
        fit_columns += ('r_MX_fit', 'r_DQX_fit')
    per = {(split, 0, 'half', 'M4', 2026, method): record([0, 1], [17, 18], value)
           for method, value in methods}
    with (directory / 'r20_t_perq_dev.pkl').open('wb') as f:
        pickle.dump(dict(meta=dict(tag='t',split_seeds=[split],assign_seeds=[2026],mixes=['M4'],methods=['QE-DBA','QE+M'],script_sha256='0'*64,test_mode=False), records=per), f)
    rows = []
    for key, rec in per.items():
        rows.append(dict(split=split, fold=0, evalset='half', mixture='M4', aseed=2026, method=key[-1],
                         mAP=float(rec['AP'].mean()), R1=100., R5=100., R10=100., mINP=float(rec['mINP'].mean())))
    selection = []
    if gate_x_status:
        for signal in ('MX', 'DQX') if gate_x_status == 'fit' else ('MX',):
            rows.append(dict(rows[0], method=f'QE+{signal}@1,1'))
        selection = [dict(split=split, fold=0, method=method, r20_table=[{'lambda':1, 'eta':1}],
                          tie_triggered=False, tie_objective='mean_dmAP', tie_candidates=[])
                     for method in ['QE+M~R1'] + [name for name, _ in methods if '~R' in name]]
    for name, data in [('cells', rows), ('diag_cells', rows)]:
        with (directory / f'r12_t_{name}.csv').open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0])); writer.writeheader(); writer.writerows(data)
    (directory / 'r12_t_selection.json').write_text(json.dumps(selection), encoding='utf-8')
    for name, columns in [('items', item_columns), ('fitrows', fit_columns)]:
        np.savez(directory / f'r20_t_{name}.npz', **{c: np.array([], dtype=float) for c in columns})
    (directory / 'r20_t_items_schema.json').write_text(json.dumps(dict(columns=item_columns, fitrows_columns=fit_columns)), encoding='utf-8')
    gates = [dict(split=split, fold=0, dq_status='unfit', src2N=dict(coef=[[1, 1, 1, 1]], intercept=[0]), ka=20, dq=None,
                  standardization=dict(mu_x=[0,0],sd_x=[1,1],mu_c2=[0,0],sd_c2=[1,1]),
                  chosen={'QE+Const':.5},r20_selection={},n_rows=2,mean_u=0,mean_u_given_E1=None,E_rate=0,
                  selfcheck_max_abs=None,timings=dict(u_seconds=0,dq_fit_seconds=0,src2N_fit_seconds=0))]
    if gate_x_status:
        model = dict(coef=[[1]*7], intercept=[0])
        gates[0].update(srcX=model, dqX=model if gate_x_status == 'fit' else None, dqX_status=gate_x_status,
                        design_columns_X=[0, 5, 2, 6, 7], dqX_selfcheck_max_abs=0.)
        gates[0]['timings'].update(srcX_fit_seconds=.1, dqX_fit_seconds=.2)
    (directory / 'r20_t_gate.json').write_text(json.dumps(gates), encoding='utf-8')
    (directory / 'r20_t_lossdecomp.csv').write_text('split,fold,evalset,mixture,aseed,method,K,lost_count,gained_count,k1_count,e1,e2,e3,e4,n_ir_entrants,mean_u,mean_corr,mean_wrong\n', encoding='utf-8')
    (directory / 'manifest.json').write_text(json.dumps(dict(parameters=dict(dataset=dataset, train_seed=seed))), encoding='utf-8')
    (directory / 'driver_run_record.json').write_text(json.dumps(dict(wall_seconds=1, peak_rss_bytes=None)), encoding='utf-8')
    return directory


class FileTests(unittest.TestCase):
    def test_p1_smoke_validates_extended_schema_and_omits_decision(self):
        for status in ('fit', 'unfit'):
            with self.subTest(status=status), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                directory = make_unit(root/'p1', gate_x_status=status)
                result = j.run_p1(root/'p1', root/'report', smoke=True)
                self.assertTrue(result['schema_valid'])
                self.assertNotIn('decision', result)
                lines = (root/'report/summary.md').read_text(encoding='utf-8').splitlines()
                self.assertEqual(lines[:2], [j.P1_FIRST_LINE, '合成/冒烟格式检查：通过'])
                cells = directory/'r12_t_cells.csv'
                cells.write_text('\n'.join(line for line in cells.read_text().splitlines()
                                           if 'QE+MX@' not in line)+'\n', encoding='utf-8')
                with self.assertRaisesRegex(ValueError, 'Incomplete P1 cells'):
                    j.run_p1(root/'p1', root/'report', smoke=True)

    def test_reproduction_check_uses_all_numeric_columns_and_aligns_cell_keys(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            files = []
            for stage in ('p0', 'p1'):
                path = root/stage/'rgbt/s101_split2026/r12_t_cells.csv'
                path.parent.mkdir(parents=True)
                names = j.REPRODUCTION_METHODS if stage == 'p0' else reversed(j.REPRODUCTION_METHODS)
                path.write_text(','.join(j.CELL_KEY+('mAP','extra_metric'))+'\n' +
                                ''.join(f'2026,0,half,M4,2026,{name},50,1\n' for name in names))
                files.append(path)
            before = files[0].read_bytes()
            first = j.reproduction_check(root/'p1', root/'p0')
            self.assertTrue(first['consistent'])
            self.assertEqual(first['max_abs_difference'], 0)
            files[1].write_text(files[1].read_text().replace('QE+M~R1,50,1', 'QE+M~R1,50,1.125'))
            second = j.reproduction_check(root/'p1', root/'p0')
            self.assertFalse(second['consistent'])
            self.assertEqual(second['mismatches'], [dict(unit='rgbt/s101_split2026',
                method='QE+M~R1', column='extra_metric', max_abs_difference=.125)])
            self.assertEqual(files[0].read_bytes(), before)

    def test_schema_smoke_has_no_criteria_or_route_and_retains_first_line(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); make_unit(root / 'p0')
            result = j.run(root / 'p0', root / 'out', smoke=True)
            self.assertTrue(result['schema_valid'])
            self.assertNotIn('route', result); self.assertNotIn('criteria', result)
            self.assertEqual((root / 'out/summary.md').read_text(encoding='utf-8').splitlines()[0], j.FIRST_LINE)

    def test_missing_schema_invalid_columns_test_mode_and_cell_mismatch_fail(self):
        for bad in ('schema', 'columns', 'test', 'cell'):
            with self.subTest(bad=bad), tempfile.TemporaryDirectory() as temp:
                directory = make_unit(temp)
                if bad == 'schema': (directory / 'r20_t_items_schema.json').unlink()
                elif bad == 'columns': np.savez(directory / 'r20_t_items.npz', E=np.zeros(0))
                elif bad == 'cell':
                    path = directory / 'r12_t_cells.csv'
                    path.write_text(path.read_text().replace('50.0', '49.0'), encoding='utf-8')
                else:
                    path = directory / 'r20_t_perq_dev.pkl'
                    with path.open('rb') as f: value = pickle.load(f)
                    value['meta']['test_mode'] = True
                    with path.open('wb') as f: pickle.dump(value, f)
                with self.assertRaises(ValueError): j.read_unit(directory)

    def test_duplicate_unit_keys_and_missing_full_seed_cohort_fail(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); make_unit(root / 'p0')
            data, _ = j.load_development(root / 'p0')
            with self.assertRaisesRegex(ValueError, 'both datasets'): j.evaluate(data)
            directory = make_unit(root / 'p0', split=2027)
            path = directory / 'r20_t_perq_dev.pkl'
            with path.open('rb') as f: per = pickle.load(f)
            per['records'] = {(2026,) + key[1:]: value for key, value in per['records'].items()}
            with path.open('wb') as f: pickle.dump(per, f)
            # A misplaced query envelope cannot silently merge into another unit.
            with self.assertRaises(ValueError): j.load_development(root / 'p0')


class P1DecisionTests(unittest.TestCase):
    def test_extended_frontier_and_predictability_use_the_requested_signals(self):
        data = curve_data()
        main_cells = [r for r in data.cells if r['method'] == 'QE+M@1,1']
        data.cells += [dict(r, method='QE+MX@1,1', mAP=52.) for r in main_cells]
        data.cells += [dict(r, method='QE+DQX@1,1', mAP=53.) for r in main_cells]
        self.assertEqual(j.q2_seed(data, ('QE+MX@','QE+DQX@'))['S2'], 1.)
        self.assertEqual(j.q2_seed(data, ('QE+M@','QE+DQX@'))['S2'], 2.)

        u = np.tile(np.linspace(0.,1.,30), 2)
        fold = np.repeat([0,1], 30)
        data.items = dict(split=np.full(60, 2026), fold=fold, E=np.ones(60), u=u,
                          r_M=1-u, r_DQ=u**2, r_MX=u**2, r_DQX=np.where(fold==0, u, np.nan))
        data.fitrows = dict(split=data.items['split'], fold=fold, u=u,
                            **{f'r_{head}_fit':data.items[f'r_{head}'] for head in ('M','DQ','MX','DQX')})
        result = j.predictability_x(data)
        self.assertAlmostEqual(result['mean_delta_rho']['MX-M'], 2.)
        self.assertAlmostEqual(result['mean_delta_rho']['DQX-DQ'], 0.)
        self.assertAlmostEqual(result['mean_heads']['MX']['isotonic_mse'], 0.)
        self.assertAlmostEqual(result['per_fold'][1]['heads']['MX']['spearman'], 1.)
        self.assertIsNone(result['per_fold'][1]['contrasts']['DQX-MX']['delta_rho'])

    def test_decision_table_and_reproduction_override(self):
        stopped = '候选一作为方法停止'
        cases = [
            (True, True, False, '候选一继续', False),
            (True, False, True, stopped, True),
            (True, False, False, stopped, False),
            (False, True, True, stopped, False),
        ]
        for x1, x2, i, text, register in cases:
            criteria = {name: dict(evaluable=True, passed=passed, reason=None)
                        for name, passed in zip(('X1','X2','I'), (x1,x2,i))}
            decision = j.p1_decision(criteria, True, True)
            self.assertTrue(decision['text'].startswith(text))
            self.assertEqual('扩展输入改善原门控，单独登记，另行裁决' in decision['notes'], register)
            self.assertIn('第二数据集有损', decision['notes'])
            self.assertEqual(j.p1_decision(criteria, True, False), dict(text='复现核对不一致，先核查', notes=[]))
        criteria['X1'] = dict(evaluable=False, passed=False, reason='可评估折 < 8')
        self.assertIn('X1 不可评估：可评估折 < 8', j.p1_decision(criteria, False, True)['notes'])

    def test_x1_x2_and_i_use_each_comparisons_main_and_complete_folds(self):
        records = {}
        for split in range(2026, 2031):
            for fold in (0, 1):
                for mix in j.A+j.B:
                    for method, ap in [('QE-DBA',50), ('QE+M~R1',51),
                                       ('QE+MX~R1',52 if mix in j.A else 53), ('QE+DQX~R1',53 if mix in j.A else 52)]:
                        records[split,fold,'half',mix,2026,method] = record([fold], [fold], ap)
        data = j.SeedData(records)
        values = {name: j.q1_seed(data, 'QE+'+left+'~R1', 'QE+'+right+'~R1')
                  for name, (left, right) in j.P1_COMPARISONS.items()}
        self.assertEqual([values[name]['delta_G']['mean'] for name in ('X1','X2','I')], [2.,1.,1.])
        self.assertEqual([values[name]['passed'] for name in ('X1','X2','I')], [True,False,True])
        self.assertEqual(values['X2']['B_safety']['relative_main_dmAP']['mean'], -1.)
        sparse = {key: row for key, row in records.items() if key[0] < 2029 or key[5] != 'QE+DQX~R1'}
        self.assertFalse(j.q1_seed(j.SeedData(sparse), 'QE+DQX~R1', 'QE+M~R1')['evaluable'])


def association_fit_record(split, fold):
    grid = [dict(k1=k1,w=w,kappa=kappa,ll=-.5) for k1 in (10,20) for w in (0.,.1,.2,.3,.5)
            for kappa in (5,10,20,30,45,60,80,120)]
    return dict(split=split,fold=fold,kappa_a=20,
        A=dict(kappa=21.,theta=[0.,0.,0.,1.,0.],mu=[0.]*5,sd=[1.]*5,success=True,nit=3,
               objective_initial=1.,objective_final=.505,ll_initial=-1.,ll_final=-.5,seconds=.1,n_rows=2),
        J=dict(k1=10,w=0.,kappa=20,ll=-.5,grid=grid,n_rows=2,seconds=.1))


def make_a0_unit(root, p0_root, dataset, seed, split, delta_a=.06, delta_j=.01):
    relative = Path(dataset)/f's{seed}_split{split}'
    directory = Path(root)/relative;directory.mkdir(parents=True)
    reference = Path(p0_root)/relative;reference.mkdir(parents=True)
    rows = []
    for fold in (0,1):
        for mix in j.A+j.B:
            for aseed in (2026,2027,2028):
                for source in (0,1):
                    row = dict(split=split,fold=fold,evalset='half',mixture=mix,aseed=aseed,gidx=fold*2+source,
                               raw_pid=100+fold,E=float(source),r_M=.5)
                    for signal,delta in (('M',0.),('A',delta_a),('J',delta_j)):
                        u = .2+delta if source else 0.
                        row.update({f'u_{signal}':u,f'top1_{signal}':float(source and signal=='A'),
                                    f'll_{signal}':np.log(u) if source else np.nan})
                    rows.append(row)
    columns = {name:np.array([row[name] for row in rows]) for name in j.ASSOC_ITEM_COLUMNS}
    np.savez_compressed(directory/'r20_t_assoc_items.npz',**columns)
    np.savez_compressed(reference/'r20_t_items.npz',**{name:columns[name] for name in j.ASSOC_ITEM_KEY},
                        E=columns['E'],u=columns['u_M'])
    (directory/'r20_t_assoc_items_schema.json').write_text(json.dumps(dict(columns=list(columns),
        rows=len(rows),script_sha256='a'*64)),encoding='utf-8')
    (directory/'r20_t_assoc.json').write_text(json.dumps([association_fit_record(split,fold) for fold in (0,1)]))
    (directory/'manifest.json').write_text(json.dumps(dict(parameters=dict(dataset=dataset,train_seed=seed))))
    return directory


def make_a1_unit(root):
    directory = make_unit(root)
    path = directory/'r20_t_perq_dev.pkl'
    payload = pickle.loads(path.read_bytes())
    for method in j.ASSOC_METHODS:
        payload['records'][2026,0,'half','M4',2026,method] = record([0,1],[17,18],52)
    path.write_bytes(pickle.dumps(payload))
    rows = j.read_csv(directory/'r12_t_cells.csv')
    rows.extend(dict(rows[0],method=method,mAP=52.,mINP=52.) for method in j.ASSOC_METHODS)
    rows.extend(dict(rows[0],method=f'QE+{signal}@1,1') for signal in ('A','J'))
    for suffix in ('cells','diag_cells'):
        path = directory/f'r12_t_{suffix}.csv'
        values = rows if suffix=='cells' else [dict(row,mass_correct=.2,mass_wrong=.3,coverage=.2) for row in rows]
        with path.open('w',newline='',encoding='utf-8') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(values[0]));writer.writeheader();writer.writerows(values)
    selected = [dict(split=2026,fold=0,method=method,r20_table=[{'lambda':1,'eta':1}],
                     r20_lambda=1.,r20_eta=1.,r20_feasible=True,tie_triggered=False,
                     tie_objective='mean_dmAP',tie_candidates=[])
                for method in ('QE+M~R1',)+tuple(name for name in j.ASSOC_METHODS if '~' in name)]
    (directory/'r12_t_selection.json').write_text(json.dumps(selected))
    (directory/'r20_t_assoc.json').write_text(json.dumps([association_fit_record(2026,0)]))
    return directory


class AssociationJudgeTests(unittest.TestCase):
    def test_a0_hierarchical_means_use_equal_galleries_mixtures_and_folds(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = make_a0_unit(Path(temp)/'a0',Path(temp)/'p0','rgbt',101,2026)
            items = j.read_columns(directory/'r20_t_assoc_items.npz',j.ASSOC_ITEM_COLUMNS)
            # Repeat one gallery's observations, then give the two assignments different gains.
            mask = (items['fold']==0)&(items['mixture']=='M4')&(items['aseed']==2026)
            items = {name:np.concatenate([value,np.repeat(value[mask],8)]) for name,value in items.items()}
            e1 = items['E']==1
            items['u_A'][:] = items['u_M']
            items['u_A'][e1&(items['fold']==0)&(items['mixture']=='M4')&(items['aseed']==2026)] += .3
            items['ll_A'][e1] = np.log(items['u_A'][e1])
            result = j.assoc_seed_statistics(items,[])
            # M4's assignment average is .1, five mixtures give .02, two folds give .01.
            self.assertAlmostEqual(result['per_fold'][0]['metrics']['delta_u_A'],.02)
            self.assertAlmostEqual(result['metrics']['delta_u_A'],.01)
            self.assertAlmostEqual(result['per_fold'][0]['metrics']['mass_correct_M'],.1)
            self.assertAlmostEqual(result['per_fold'][0]['metrics']['mass_wrong_M'],.4)
            self.assertFalse(result['criteria']['A']['evaluable'])

    def test_a0_all_decisions_thresholds_and_reproduction(self):
        for passed_a,passed_j,consistent,code in [
            (True,False,True,'proceed_A1'),(False,True,True,'stop_4a_4b_reached'),
            (False,False,True,'stop'),(True,True,False,'check_reproduction')]:
            self.assertEqual(j.a0_decision(passed_a,passed_j,consistent)['code'],code)
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);a0=root/'a0';p0=root/'p0'
            for dataset in ('rgbt','rgbnt'):
                for seed in j.SEEDS:
                    for split in range(2026,2031):
                        make_a0_unit(a0,p0,dataset,seed,split,delta_a=.06,delta_j=.049)
            with patch('sys.stdout',new_callable=__import__('io').StringIO):
                result=j.run_a0(a0,root/'report',p0)
            self.assertEqual(result['decision']['code'],'proceed_A1')
            self.assertTrue(result['reproduction']['consistent'])
            self.assertEqual(result['reproduction']['max_abs_difference'],0)
            row=result['dataset_results']['rgbt'][101]
            self.assertEqual(row['criteria']['A']['positive_folds'],10)
            self.assertFalse(row['criteria']['J']['passed'])
            columns = j.concatenate_columns([unit['items'] for unit in j.load_assoc_items(a0)
                                              if unit['dataset']=='rgbt' and unit['seed']==101])
            columns['u_M'][:] = 0
            columns['u_A'][:] = np.where(columns['E']==1,.05,0)
            boundary = j.assoc_seed_statistics(columns,[])
            self.assertTrue(boundary['criteria']['A']['passed'])
            columns['u_A'][:] = np.where(columns['E']==1,.049,0)
            self.assertFalse(j.assoc_seed_statistics(columns,[])['criteria']['A']['passed'])
            columns['u_M'][:] = np.where(columns['E']==1,.2,0)
            fold_keys = sorted(set(zip(columns['split'],columns['fold'])))
            for n_positive in (6,7):
                positive_folds = set(fold_keys[:n_positive])
                columns['u_A'][:] = [(.5 if key in positive_folds else .19) if source else 0.
                                     for key,source in zip(zip(columns['split'],columns['fold']),columns['E'])]
                criterion = j.assoc_seed_statistics(columns,[])['criteria']['A']
                self.assertGreater(criterion['mean_delta_u'],.05)
                self.assertEqual(criterion['positive_folds'],n_positive)
                self.assertEqual(criterion['passed'],n_positive==7)
            self.assertEqual(len(row['fits']['per_fold']),10)
            self.assertEqual((root/'report/summary.md').read_text(encoding='utf-8').splitlines()[0],j.A0_FIRST_LINE)
            file=next(p0.rglob('r20_t_items.npz'))
            values=j.read_columns(file,j.ASSOC_ITEM_KEY+('E','u'))
            values['u'][1]+=2e-12;np.savez(file,**values)
            units=j.load_assoc_items(a0)
            check=j.assoc_reproduction(a0,p0,units)
            self.assertFalse(check['consistent'])
            self.assertEqual(check['inconsistent_rows'],1)
            self.assertGreater(check['max_abs_difference'],1e-12)
            values={name:value[1:] for name,value in values.items()};np.savez(file,**values)
            self.assertEqual(j.assoc_reproduction(a0,p0,units)['missing_keys'],1)

    def test_a1_y1_y2_y3_use_requested_comparisons_and_frozen_q1(self):
        records={}
        for split in range(2026,2031):
            for fold in (0,1):
                for mix in j.A+j.B:
                    methods={'QE-DBA':50.,'QE+M':50.,'QE+M~R1':50.,'QE+M~R2':50.}
                    methods.update({method:(52. if method.startswith('QE+A') else 51.) if mix in j.A else 50.
                                    for method in j.ASSOC_METHODS})
                    for method,value in methods.items():
                        records[split,fold,'half',mix,2026,method]=record([fold],[fold],value)
        seed_data=j.SeedData(records)
        data={dataset:{seed:seed_data for seed in j.SEEDS} for dataset in ('rgbt','rgbnt')}
        reproduction=dict(consistent=True,matched_units=30,max_abs_difference=0.,mismatches=[],structural_mismatches=[])
        with patch.object(j,'camera_diagnostics',return_value={}):
            result=j.evaluate_a1(data,reproduction)
        row=result['dataset_results']['rgbt'][101]
        self.assertEqual([row[name]['delta_G']['mean'] for name in ('Y1','Y2','Y3')],[2.,1.,1.])
        self.assertTrue(all(result['criteria'][name]['passed'] for name in ('Y1','Y2','Y3')))
        self.assertEqual(result['decision']['code'],'continue_4a')
        self.assertEqual(j.a1_summary(result)[0],j.A1_FIRST_LINE)
        self.assertEqual(set(row['frontiers']),{'A-M','J-M','A-J'})
        sparse={key:value for key,value in records.items() if key[0]<2029 or key[-1]!='QE+A~R1'}
        self.assertFalse(j.q1_seed(j.SeedData(sparse),'QE+A~R1','QE+M~R1')['evaluable'])

    def test_a1_decision_table_and_reproduction_override(self):
        for y1,y2,y3,expected in [(True,True,False,'continue_4a'),(True,False,True,'user_decision_4a_4b'),
                                   (False,True,True,'user_decision_4b'),(False,False,False,'stop')]:
            criteria={name:dict(evaluable=True,passed=value,reason=None)
                      for name,value in zip(('Y1','Y2','Y3'),(y1,y2,y3))}
            decision=j.a1_decision(criteria,True,True)
            self.assertEqual(decision['code'],expected)
            self.assertIn('第二数据集有损',decision['notes'])
            self.assertEqual(j.a1_decision(criteria,False,False)['text'],'复现核对不一致，先核查')
        criteria['Y1']=dict(evaluable=False,passed=False,reason='可评估折 < 8')
        self.assertTrue(any('不可评估' in value for value in j.a1_decision(criteria,False,True)['notes']))

    def test_a1_smoke_checks_new_methods_curves_columns_and_fits(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);directory=make_a1_unit(root/'a1')
            with patch('sys.stdout',new_callable=__import__('io').StringIO):
                result=j.run_a1(root/'a1',root/'report',smoke=True)
            self.assertTrue(result['schema_valid'])
            self.assertNotIn('decision',result);self.assertNotIn('criteria',result)
            self.assertIn('合成/冒烟格式检查：通过',(root/'report/summary.md').read_text(encoding='utf-8'))
            path=directory/'r12_t_cells.csv';original=path.read_bytes()
            rows=j.read_csv(path)
            with path.open('w',newline='',encoding='utf-8') as stream:
                writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader()
                writer.writerows(row for row in rows if row['method']!='QE+A@1,1')
            with self.assertRaisesRegex(ValueError,'association'):j.read_unit(directory,assoc=True)
            path.write_bytes(original)
            path=directory/'r12_t_diag_cells.csv';text=path.read_text();path.write_text(text.replace('mass_correct','missing_mass'))
            with self.assertRaisesRegex(ValueError,'diagnostics'):j.read_unit(directory,assoc=True)
            path.write_text(text)
            rows=j.read_csv(path)
            with path.open('w',newline='',encoding='utf-8') as stream:
                writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader()
                writer.writerows(row for row in rows if row['method']!='QE+J')
            with self.assertRaisesRegex(ValueError,'diagnostic methods'):j.read_unit(directory,assoc=True)
            path.write_text(text)
            path=directory/'r20_t_assoc.json';fits=json.loads(path.read_text());fits[0]['A']['sd']=[1.]
            path.write_text(json.dumps(fits))
            with self.assertRaisesRegex(ValueError,'association'):j.read_unit(directory,assoc=True)


if __name__ == '__main__':
    unittest.main()
