"""Synthetic numerical and output-contract checks for development diagnostics."""
from pathlib import Path
import ast
import csv
import hashlib
import json
import os
import pickle
import random
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest

import numpy as np
from sklearn.linear_model import LogisticRegression

CODE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(Path(__file__).parent))
SOURCE = CODE / 'tools/p4/transfer/r20_dq.py'
OLD = CODE / 'tools/p4/transfer/r19_variants.py'
WRAPPER = CODE / 'tools/p4/r18/run_frozen.py'
LEGACY = ['B*', 'QE-DBA', 'QE+M', 'QE+Const']
METHODS = ('B* QE-DBA QE+M QE+DQ QE+M~R1 QE+DQ~R1 QE+M~R2 QE+DQ~R2 QE+Const QE+EM '
           'QE+Orc QE+OrcE QE+OrcU QE+OrcA QE+M-wc QE+M-cc QE+DQ-wc QE+DQ-cc').split()
OPTIONS = ['--dq_gate', '--calib', '--curves2d', 'M', 'DQ', 'OrcU', '--curves1d', 'OrcE',
           '--lam_curve', '--topk_protect', '10', '--dev_ext_metrics', '--perq_dev',
           '--dump_items', '--dump_gate', '--loss_decomp']
X_METHODS = 'QE+MX QE+DQX QE+MX~R1 QE+DQX~R1 QE+MX~R2 QE+DQX~R2'.split()
ASSOC_METHODS = 'QE+A QE+A~R1 QE+A~R2 QE+J QE+J~R1 QE+J~R2'.split()
BASELINE = '278ccbc32093d1a2f8584e73b01c338cc2ef5800'


def helpers(r_max=1.0):
    wanted = {'order_rows', 'ap_r1', 'ext_metrics', 'softmax_rows', 'gallery_struct', 'gal_ctx',
              'gal_ctx2', 'post_update', 'effective_weights', 'donor_quality', 'r20_weights',
              'protect_topk', 'loss_decomposition', 'camera_homophily', 'fit_soft_gate',
              'gate_x_design', 'is_r20_curve'}
    wanted.update(('strict_descending_ranks', 'pair_features', 'assoc_objective', 'fit_assoc_logits',
                   'kr_gallery', 'jaccard_min_sum', 'jaccard_min_sum_sparse', 'jaccard_assoc',
                   'fit_jaccard_assoc', 'association_probabilities', 'assoc_item_rows', 'summarize', 'es_group'))
    tree = ast.parse(SOURCE.read_text(encoding='utf-8'))
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in wanted]
    assert {n.name for n in nodes} == wanted
    nodes += [n for n in tree.body if isinstance(n, ast.Assign) and
              any(isinstance(t, ast.Name) and t.id == 'GATE_X_COLUMNS' for t in n.targets)]
    scope = dict(np=np, time=time, json=json, ka=1.0,
                 args=SimpleNamespace(r_max=r_max, tie_break='bstar'))
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(SOURCE), 'exec'), scope)
    return scope


def csv_rows(path):
    with Path(path).open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


class WeightAndGateTests(unittest.TestCase):
    def test_gate_x_design_and_soft_binary_predictions(self):
        h = helpers()
        rng = np.random.default_rng(61)
        features, ctx = rng.normal(size=(100, 9)), rng.normal(size=(100, 2))
        design = h['gate_x_design'](features, ctx)
        np.testing.assert_array_equal(design, np.column_stack([features[:, i] for i in [0, 5, 2, 6, 7]] +
                                                             [ctx[:, 0], ctx[:, 1]]))
        labels = features[:, 5] > 0
        source = LogisticRegression(C=1., max_iter=2000).fit(design, labels)
        soft, result = h['fit_soft_gate'](design, labels.astype(float), labels, source, LogisticRegression)
        self.assertEqual(result['dq_status'], 'fit')
        np.testing.assert_allclose(soft.predict_proba(design), source.predict_proba(design), atol=1e-6, rtol=0)

    def test_extended_curves_use_distinct_prefixes(self):
        is_curve = helpers()['is_r20_curve']
        for signal in ('M', 'DQ', 'MX', 'DQX'):
            self.assertTrue(is_curve('QE+' + signal + '@0.1,1'))
        self.assertFalse(is_curve('QE+MX@0.1'))
        self.assertFalse(is_curve('QE+MX~R1'))
        self.assertFalse('QE+MX@0.1,1'.startswith('QE+M@'))

    def test_effective_weights_match_post_update_and_do_not_mutate_inputs(self):
        h = helpers(.6)
        P = np.array([[.9, .3, .7, .2], [.1, .8, .4, .6]])
        J, Fi = np.array([1, 2]), np.array([0, 3])
        W = np.array([[.6, .4], [.1, .2]])
        original = W.copy(); actual = h['effective_weights'](W)
        expected = P.copy()
        expected[:, J] = (1-actual.sum(1))[None, :]*P[:, J] + P[:, Fi]@actual.T
        np.testing.assert_array_equal(h['post_update'](P, J, Fi, W), expected)
        np.testing.assert_array_equal(original, W)
        np.testing.assert_allclose(actual.sum(1), [.6, .3], atol=1e-15, rtol=0)

    def test_truth_weights_wc_cc_and_unchanged_non_ir_scores(self):
        h = helpers(.6)
        association = np.array([[.75, .25], [.4, .6]])
        same = np.array([[True, False], [False, False]])
        g = dict(J=np.array([1, 2]), Fi=np.array([0, 3]), SF=same,
                 y_src=same.any(1), CF=np.array([[.7, .2], [.1, .4]]))
        rM, rDQ = np.array([.8, .3]), np.array([.9, .2])
        main = rM[:, None]*association
        names = ['QE+DQ', 'QE+OrcE', 'QE+OrcU', 'QE+OrcA', 'QE+M-wc', 'QE+M-cc', 'QE+DQ-wc', 'QE+DQ-cc']
        result, E, u = h['r20_weights'](g, association, rM, rDQ, main, names)
        np.testing.assert_array_equal(E, [1, 0]); np.testing.assert_array_equal(u, [.75, 0])
        np.testing.assert_array_equal(result['QE+OrcE'], [[.75, .25], [0, 0]])
        np.testing.assert_array_equal(result['QE+OrcU'], [[.5625, .1875], [0, 0]])
        np.testing.assert_array_equal(result['QE+OrcA'], [[.8, 0], [.12, .18]])
        for base, raw in [('QE+M', main), ('QE+DQ', rDQ[:, None]*association)]:
            np.testing.assert_allclose(result[base+'-wc']+result[base+'-cc'], h['effective_weights'](raw), atol=1e-12, rtol=0)
            np.testing.assert_array_equal(result[base+'-wc'][~same], 0)
        self.assertTrue(np.all(result['QE+OrcU'].sum(1) <= result['QE+OrcE'].sum(1)))
        P = np.array([[.9, .3, .7, .2]])
        for weights in result.values():
            updated = h['post_update'](P, g['J'], g['Fi'], weights)
            np.testing.assert_array_equal(updated[:, [0, 3]], P[:, [0, 3]])

    def test_soft_binary_targets_match_existing_head_and_wrapper_does_not_replace(self):
        from tools.p4.r18.run_frozen import guarded_class
        h = helpers(); rng = np.random.default_rng(62)
        design = rng.normal(size=(120, 4)); labels = design[:, 0]+.3*design[:, 3] > 0
        head = LogisticRegression(C=1.0, max_iter=2000).fit(design, labels)
        events = []; guarded = guarded_class(SOURCE, events)
        numpy_before, python_before = pickle.dumps(np.random.get_state()), random.getstate()
        fit, record = h['fit_soft_gate'](design, labels.astype(float), labels, head, guarded)
        self.assertEqual(record['dq_status'], 'fit')
        self.assertLess(record['selfcheck_max_abs'], 1e-6)
        self.assertLess(np.max(np.abs(fit.predict_proba(design)-head.predict_proba(design))), 1e-6)
        self.assertFalse(hasattr(fit, '_r18_constant_label')); self.assertEqual(events, [])
        self.assertEqual(pickle.dumps(np.random.get_state()), numpy_before)
        self.assertEqual(random.getstate(), python_before)

    def test_unfit_targets_emit_no_dq_weights(self):
        h = helpers(); rng = np.random.default_rng(2)
        X = rng.normal(size=(40, 4)); y = np.arange(40)%2 == 0
        head = LogisticRegression(C=1.0, max_iter=2000).fit(X, y)
        fit, record = h['fit_soft_gate'](X, np.zeros(40), y, head, LogisticRegression)
        self.assertIsNone(fit); self.assertEqual(record['dq_status'], 'unfit')
        self.assertLess(record['selfcheck_max_abs'], 1e-6)
        same = np.array([[True, False]])
        g = dict(J=np.array([1]), Fi=np.array([0, 2]), SF=same, y_src=same.any(1))
        weights, _, _ = h['r20_weights'](g, np.array([[.7, .3]]), np.array([.5]), None,
                                       np.array([[.35, .15]]), ['QE+DQ', 'QE+DQ-wc', 'QE+OrcE'])
        self.assertEqual(set(weights), {'QE+OrcE'})

    def test_top_protection_preserves_reference_hits_and_other_scores(self):
        h = helpers(); rng = np.random.default_rng(82)
        P = np.round(rng.uniform(0, 1, (20, 35)), 2); bstar = rng.uniform(0, 1, P.shape)
        updated = rng.uniform(0, 1, P.shape)
        positive = np.zeros(P.shape, bool); positive[np.arange(20), rng.integers(0, 35, 20)] = True
        for K in (5, 10):
            protected = h['protect_topk'](P, updated, bstar, K)
            order = h['order_rows'](P, bstar)
            np.testing.assert_array_equal(h['order_rows'](protected, bstar)[:, :K], order[:, :K])
            mask = np.ones(P.shape, bool); mask[np.arange(20)[:, None], order[:, :K]] = False
            np.testing.assert_array_equal(protected[mask], updated[mask])
            np.testing.assert_array_equal(h['ap_r1'](protected, positive, bstar)[1], h['ap_r1'](P, positive, bstar)[1])
            new, old = h['ext_metrics'](protected, positive, bstar), h['ext_metrics'](P, positive, bstar)
            np.testing.assert_array_equal(new[0], old[0])
            if K == 10: np.testing.assert_array_equal(new[1], old[1])

    def test_loss_decomposition_all_four_categories_and_k1(self):
        h = helpers()
        examples = [
            ('e1', [0, 1, 0, 2], [1], [[False, True]], [[.8, 0]], [False, False, False, True], 0),
            ('e2', [0, 1, 0, 2], [1], [[True, False]], [[.8, 0]], [False, False, False, True], 1),
            ('e3', [0, 1, 0, 1], [1, 3], [[True, False], [False, True]], [[0, 0], [0, 1]], [False, False, True, True], 1),
            ('e4', [0, 2, 0, 1], [3], [[False, True]], [[0, 1]], [False, False, True, True], 0),
        ]
        for category, av, J, SF, W, positive, k1 in examples:
            with self.subTest(category=category):
                P = np.array([[.9, .5, .1, .6]])
                same = np.asarray(SF, bool); J, Fi = np.asarray(J), np.array([0, 2])
                g = dict(J=J, Fi=Fi, SF=same, y_src=same.any(1), CF=np.full(same.shape, .2))
                updated = h['post_update'](P, J, Fi, np.asarray(W))
                result = h['loss_decomposition'](P, updated, P, np.asarray([positive]), np.asarray(av), g, np.asarray(W), 2)
                self.assertEqual(result['lost_count'], 1)
                self.assertEqual(result['gained_count'], 0)
                self.assertEqual(result[category], 1)
                self.assertEqual(sum(result[x] for x in ('e1', 'e2', 'e3', 'e4')), 1)
                self.assertEqual(result['k1_count'], k1)
                if category == 'e1': self.assertGreater(result['mean_wrong'], 0); self.assertEqual(result['mean_corr'], 0)
                if category == 'e2': self.assertGreater(result['mean_corr'], 0); self.assertEqual(result['mean_wrong'], 0)
                if category == 'e3': self.assertEqual(result['mean_corr']+result['mean_wrong'], 0)
                if category == 'e4': self.assertEqual(result['n_ir_entrants'], 0)

    def test_camera_conditional_permutation_and_insufficient_flag(self):
        h = helpers(); n = 24
        cameras = np.array(['cam1']*n + ['cam2']*n)
        av = np.array([1]*n + [0]*n); ids = np.arange(2*n)
        C = (cameras[:, None] == cameras[None, :]).astype(float)
        result = h['camera_homophily'](C, av, cameras, ids, [2026, 2026, 0, 2020])
        self.assertEqual(result['flag'], 'insufficient'); self.assertEqual(result['n_informative_cams'], 0)
        self.assertEqual(result['z'], 0); self.assertEqual(result['permutation_sd'], 0)
        self.assertEqual(result['h_I'], h['gal_ctx'](C, av))
        n = 80; ids = np.repeat(np.arange(n), 2); cameras = np.tile(['cam1', 'cam2'], n)
        av = np.repeat(np.array([1]*(n//2)+[0]*(n//2)), 2)
        C = np.where(ids[:, None] == ids[None, :], .99, .0); np.fill_diagonal(C, 1)
        numpy_before = pickle.dumps(np.random.get_state()); python_before = random.getstate()
        result = h['camera_homophily'](C, av, cameras, ids, [2026, 2026, 1, 2020])
        repeated = h['camera_homophily'](C, av, cameras, ids, [2026, 2026, 1, 2020])
        self.assertEqual(result, repeated); self.assertEqual(result['flag'], 'ok')
        self.assertEqual(result['n_bothcam_ids'], n); self.assertGreater(result['z'], 4.0)
        self.assertEqual(result['h_I'], h['gal_ctx'](C, av))
        self.assertEqual(pickle.dumps(np.random.get_state()), numpy_before); self.assertEqual(random.getstate(), python_before)


class AssociationFunctionTests(unittest.TestCase):
    def test_summary_association_methods_reuse_draws_with_and_without_gate_x(self):
        from unittest.mock import patch

        original_rng = np.random.default_rng
        def count_draws(gate_x, association):
            h = helpers()
            counts = dict(generators=0, numbers=0)
            def rng(seed):
                counts['generators'] += 1
                generator = original_rng(seed)
                def integers(*args):
                    values = generator.integers(*args)
                    counts['numbers'] += values.size
                    return values
                return SimpleNamespace(integers=integers)
            methods = ['B*', 'QE+M']
            if association:
                methods += ASSOC_METHODS + ['QE+A@1,1', 'QE+J@1,1']
            h.update(ASSOC_METHODS=ASSOC_METHODS, ASSOC_RETRIEVAL=association, qraw=np.array([1, 2]),
                     rows_out=[], diag_out=[], perq={})
            h['args'] = SimpleNamespace(gate_x=gate_x, test_npz=None, dev_ext_metrics=False)
            for mixture in ('M4', 'M4id'):
                for method in methods:
                    h['rows_out'].append(dict(evalset='half', mixture=mixture, method=method, dmAP=0., dR1=0., mAP=40.))
                    if '@' not in method:
                        h['perq']['half', mixture, method] = {0: [(0., 0.)], 1: [(1., 0.)]}
            with patch.object(np.random, 'default_rng', side_effect=rng):
                self.assertEqual(len(h['summarize']()), 2 * len(methods))
            return counts
        for gate_x in (False, True):
            with self.subTest(gate_x=gate_x):
                old, new = count_draws(gate_x, False), count_draws(gate_x, True)
                self.assertEqual(old['numbers'], 4000 if gate_x else 16000)
                self.assertEqual(new, old)

    def test_pair_features_hand_computation_ties_empty_and_short_neighbourhood(self):
        h = helpers()
        C = np.array([[1,.8,.6,.8,.99], [.8,1,.7,.9,.99], [.6,.7,1,.2,.99],
                      [.8,.9,.2,1,.99], [.99,.99,.99,.99,1]])
        original = C.copy()
        av = np.array([1,0,1,0,2])
        actual = h['pair_features'](C, av)
        expected = dict(rk=[[0,0],[0,np.log(2)]],
            rr=[[np.log(2),np.log(2)],[np.log(3),np.log(3)]], mu=[[1,0],[0,0]],
            snn=np.full((2,2),.2), hub=[[np.log(3),0],[np.log(3),0]])
        self.assertEqual(tuple(actual), ('rk','rr','mu','snn','hub'))
        for name, values in expected.items():
            np.testing.assert_allclose(actual[name], values, atol=1e-15, rtol=0)
        np.testing.assert_array_equal(C, original)
        for availability, shape in [(np.ones(5), (5,0)), (np.zeros(5), (0,5)), (np.full(5,2), (0,0))]:
            for value in h['pair_features'](C, availability).values():
                self.assertEqual(value.shape, shape)
        C = np.ones((14,14)); av = np.zeros(14, dtype=int); av[[0,11]] = 1
        values = h['pair_features'](C,av)
        self.assertEqual(values['snn'][0,-1], .9)
        self.assertEqual(values['snn'][1,-1], 1.)
        self.assertEqual(values['mu'].sum(), 1.)
        self.assertEqual(values['mu'][0,0], 1.)
        np.testing.assert_array_equal(values['rk'], 0)
        np.testing.assert_array_equal(values['rr'], 0)

    def test_analytic_gradient_matches_finite_differences(self):
        h = helpers()
        rng = np.random.default_rng(21)
        batches = [(rng.normal(size=(4,width)), rng.normal(size=(4,width,5)),
                    np.arange(width)[None,:] % 2 == np.arange(4)[:,None] % 2) for width in (3,5)]
        params = np.r_[2., rng.normal(size=5)]
        value, analytic = h['assoc_objective'](params,batches,.01)
        step = 1e-5
        numeric = np.array([(h['assoc_objective'](params + step*axis,batches,.01)[0] -
                             h['assoc_objective'](params - step*axis,batches,.01)[0])/(2*step)
                            for axis in np.eye(6)])
        self.assertTrue(np.isfinite(value))
        self.assertLess(np.linalg.norm(analytic-numeric)/max(np.linalg.norm(analytic),np.linalg.norm(numeric)),1e-6)

    def test_zero_theta_and_w_preserve_the_current_association_bitwise(self):
        h = helpers()
        C = np.array([[1,.3,.5],[.3,1,.2],[.5,.2,1.]])
        av = np.array([1,0,0]); cf = C[:1,1:]; kappa = 20
        fits = dict(A=dict(kappa=kappa,theta=[0.]*5,mu=[.1]*5,sd=[1.]*5),
                    J=dict(kappa=kappa,w=0.,k1=10))
        probabilities = h['association_probabilities'](C,av,cf,fits)
        baseline = h['softmax_rows'](kappa*cf,np.ones_like(cf,bool))
        for p in probabilities.values(): np.testing.assert_array_equal(p,baseline)
        psi = np.stack(tuple(h['pair_features'](C,av).values()),axis=-1)
        same = np.array([[False,True]])
        objective,_ = h['assoc_objective'](np.r_[kappa,np.zeros(5)],[(cf,psi,same)],.01)
        self.assertAlmostEqual(objective,-np.log((baseline*same).sum()),places=13)

    def test_snn_learning_standardization_and_unconverged_terminal_parameters(self):
        from unittest.mock import patch
        h = helpers()
        psi = np.zeros((4,5)); psi[0,3] = 1
        rows = [(np.zeros(4),psi,np.array([True,False,False,False]))]*12
        fit = h['fit_assoc_logits'](rows,20)
        self.assertGreater(fit['theta'][3],0)
        self.assertGreater(fit['ll_final'],fit['ll_initial'])
        self.assertTrue(fit['success'])
        self.assertEqual(fit['mu'][3],.25)
        np.testing.assert_array_equal(np.array(fit['sd'])[[0,1,2,4]],1)
        self.assertGreaterEqual(fit['seconds'],0)
        def unfinished(function,initial,**kwargs):
            self.assertEqual(kwargs['method'],'L-BFGS-B')
            self.assertEqual(kwargs['options'],dict(maxiter=500,gtol=1e-8))
            self.assertEqual(kwargs['bounds'][0],(1,300))
            params = initial.copy();params[1] = .1
            return SimpleNamespace(x=params,fun=function(params,*kwargs['args'])[0],success=False,nit=2,message='synthetic stop')
        with patch('scipy.optimize.minimize',side_effect=unfinished):
            stopped = h['fit_assoc_logits'](rows,20)
        self.assertFalse(stopped['success'])
        self.assertEqual(stopped['theta'][0],.1)

    def test_jaccard_matches_direct_min_sum_and_grid_tie_order(self):
        h = helpers()
        rng = np.random.default_rng(22); X = rng.normal(size=(25,7)); X /= np.linalg.norm(X,axis=1,keepdims=True)
        C = X@X.T; av = np.array([0,1,2,0,1]*5); original = C.copy()
        H = np.flatnonzero(av!=2)
        affinity = C[np.ix_(H,H)]; np.fill_diagonal(affinity,1)
        for k1 in (10,20):
            V,_ = h['kr_gallery'](H,k1,affinity)
            mass = h['jaccard_min_sum'](V[av[H]==1],V[av[H]==0])
            np.testing.assert_allclose(h['jaccard_assoc'](C,av,k1),mass/(2-mass),atol=1e-15,rtol=0)
        np.testing.assert_array_equal(C,original)
        c = np.zeros((2,3)); same = np.ones_like(c,bool)
        selected = h['fit_jaccard_assoc']([(c,{10:c,20:c},same)])
        self.assertEqual((selected['w'],selected['k1'],selected['kappa']),(0,10,5))
        self.assertEqual(len(selected['grid']),80)
        for availability, shape in [(np.ones(25),(25,0)),(np.zeros(25),(0,25))]:
            self.assertEqual(h['jaccard_assoc'](C,availability,10).shape,shape)


class ArchiveOutputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import test_r17 as fixture
        from test_r20_driver import make_fixture
        cls.tmp = tempfile.TemporaryDirectory(prefix='r20_dq_arrays_'); cls.root = Path(cls.tmp.name)
        spec = json.loads(make_fixture(cls.root/'fixture', n_ids=24, dim=8).read_text())
        cfg = spec['datasets']['rgbt']['101']; cls.dev = Path(cfg['dev']); cls.train = Path(cfg['train_ir'])
        cls.archive = {k: v for k, v in np.load(cls.dev, allow_pickle=False).items()}
        cls.cam = cls.root/'dev_only.npz'
        with np.load(spec['datasets']['rgbnt']['101']['cams'], allow_pickle=False) as z:
            np.savez_compressed(cls.cam, dev_cams=z['dev_cams'], test_cams=np.array([], dtype=str))
        rng = np.random.default_rng(310); blank = (rng.normal(size=8), rng.normal(size=8))
        cls.heldout = cls.root/'heldout.npz'; np.savez_compressed(cls.heldout, **fixture.make_archive(rng, 12, 600000, 8, blank))
        cls.outputs = {}; cls.timings = {}
        for mode in ('development', 'heldout'):
            for script, label in ((OLD, 'old'), (SOURCE, 'plain')):
                cls.outputs[mode+'_'+label] = cls.run_script(mode+'_'+label, script, LEGACY,
                    extra=['--test_npz', str(cls.heldout), '--test_seed', '7001'] if mode == 'heldout' else [])
        cls.outputs['expanded'] = cls.run_script('expanded', SOURCE, METHODS,
            extra=OPTIONS + ['--split_seeds', '2026', '2027'])
        cls.outputs['camera'] = cls.run_script('camera', SOURCE, METHODS,
            extra=OPTIONS + ['--split_seeds', '2026', '2027', '--item_cams', str(cls.cam), '--cam_homophily'],
            mixes=['M4', 'M4id', 'Mcam1', 'Mcam2'], wrapper=True)

    @classmethod
    def run_script(cls, label, script, methods, extra=(), mixes=('M4', 'M4id'), wrapper=False, dev=None, train=None):
        out = cls.root/label; out.mkdir()
        dev, train = cls.dev if dev is None else Path(dev), cls.train if train is None else Path(train)
        command = [sys.executable, '-B']
        if wrapper:
            command += [str(WRAPPER), '--expect_sha', hashlib.sha256(script.read_bytes()).hexdigest(), '--log', str(out/'wrapper.json'), '--']
        command += [str(script), '--b12', '.', '--feats', str(dev.parent), '--base', dev.stem, '--adapter', dev.stem,
                    '--assign', 'none', '--out', str(out), '--tag', 'synthetic', '--folds', '2', '--split_seeds', '2026',
                    '--assign_seeds', '2026', '--mixes', *mixes, '--methods', *methods, '--skip_joint', '--grid_preset', 'dev',
                    '--select_rule', 'constrained', '--r_max', '0.999999', '--tie_break', 'bstar', '--link_map', 'train_lda',
                    '--train_ir_npz', str(train), *map(str, extra)]
        env = dict(os.environ, PYTHONUTF8='1', PYTHONIOENCODING='utf-8', PYTHONDONTWRITEBYTECODE='1',
                   OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
        env['PYTHONPATH'] = str(CODE) + os.pathsep + env.get('PYTHONPATH', '')
        start = time.perf_counter()
        result = subprocess.run(command, cwd=CODE, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=300)
        cls.timings[label] = time.perf_counter()-start
        (out/'command.json').write_text(json.dumps(command, ensure_ascii=False, indent=2), encoding='utf-8')
        (out/'subprocess.log').write_bytes(result.stdout)
        if result.returncode:
            raise AssertionError(result.stdout.decode('utf-8', 'replace')[-8000:])
        return out

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_default_development_and_heldout_files_are_byte_identical(self):
        for mode in ('development', 'heldout'):
            for suffix in ('cells.csv', 'diag_cells.csv', 'selection.json', 'summary.csv'):
                a = self.outputs[mode+'_old']/('r12_synthetic_'+suffix)
                b = self.outputs[mode+'_plain']/('r12_synthetic_'+suffix)
                self.assertEqual(a.read_bytes(), b.read_bytes(), (mode, suffix))

    def test_all_options_and_camera_mixtures_preserve_legacy_rows(self):
        key = lambda r: tuple(r[k] for k in ('split', 'fold', 'evalset', 'mixture', 'aseed', 'method'))
        for suffix in ('cells.csv', 'diag_cells.csv'):
            original = {key(r): r for r in csv_rows(self.outputs['development_old']/('r12_synthetic_'+suffix))}
            expanded = {key(r): r for r in csv_rows(self.outputs['expanded']/('r12_synthetic_'+suffix))}
            camera = {key(r): r for r in csv_rows(self.outputs['camera']/('r12_synthetic_'+suffix))}
            for k, row in original.items():
                self.assertEqual({f: expanded[k][f] for f in row}, row)
            for k, row in expanded.items():
                self.assertEqual(camera[k], row)

    def test_gate_x_preserves_baseline_outputs_and_appends_only_extended_columns(self):
        baseline_script = self.root/'baseline_r20_dq.py'
        baseline_script.write_bytes(subprocess.check_output(
            ['git', 'show', BASELINE+':IRRA-main/tools/p4/transfer/r20_dq.py'], cwd=CODE))
        extras = ['--split_seeds', '2026', '2027', '--item_cams', str(self.cam), '--cam_homophily']
        mixes = ['M4', 'M4id', 'Mcam1', 'Mcam2']
        baseline = self.run_script('v21_camera', baseline_script, METHODS, OPTIONS+extras, mixes, wrapper=True)
        current = self.outputs['camera']
        options = OPTIONS.copy()
        options[options.index('--curves1d'):options.index('--curves1d')] = ['MX', 'DQX']
        extended = self.run_script('v3_camera', SOURCE, METHODS+X_METHODS,
                                   options+extras+['--gate_x'], mixes, wrapper=True)
        for path in baseline.glob('r12_*.csv'):
            self.assertEqual(path.read_bytes(), (current/path.name).read_bytes(), path.name)
            if path.name.endswith(('cells.csv', 'summary.csv')):
                existing = [row for row in csv_rows(extended/path.name)
                            if not row['method'].startswith(('QE+MX', 'QE+DQX'))]
                self.assertEqual(existing, csv_rows(path))
        for name in ('r20_synthetic_lossdecomp.csv', 'r20_synthetic_camhomo.csv'):
            self.assertEqual((baseline/name).read_bytes(), (current/name).read_bytes())
            self.assertEqual((baseline/name).read_bytes(), (extended/name).read_bytes())
        name = 'r12_synthetic_selection.json'
        self.assertEqual((baseline/name).read_bytes(), (current/name).read_bytes())
        selection = json.loads((extended/name).read_text())
        self.assertEqual([r for r in selection if r['method'] not in X_METHODS], json.loads((baseline/name).read_text()))
        self.assertEqual({r['method'] for r in selection if r['method'] in X_METHODS}, set(X_METHODS[2:]))
        for suffix, added in [('items', ['r_MX', 'r_DQX']), ('fitrows', ['r_MX_fit', 'r_DQX_fit'])]:
            name = f'r20_synthetic_{suffix}.npz'
            with np.load(baseline/name) as old, np.load(current/name) as plain, np.load(extended/name) as new:
                self.assertEqual(plain.files, old.files)
                self.assertEqual(new.files, old.files + added)
                for field in old.files:
                    self.assertEqual(old[field].tobytes(), plain[field].tobytes(), field)
                    self.assertEqual(old[field].tobytes(), new[field].tobytes(), field)
        name = 'r20_synthetic_perq_dev.pkl'
        old, plain, new = [pickle.loads((out/name).read_bytes()) for out in (baseline, current, extended)]
        self.assertEqual(set(old['records']), set(plain['records']))
        self.assertEqual(set(new['records'])-set(old['records']),
                         {(*key[:-1], method) for key in old['records'] for method in X_METHODS})
        for key, record in old['records'].items():
            for field, value in record.items():
                self.assertEqual(plain['records'][key][field].tobytes(), value.tobytes())
                self.assertEqual(new['records'][key][field].tobytes(), value.tobytes())
        for gates in (current, extended):
            name = 'r20_synthetic_gate.json'
            for old_gate, gate in zip(json.loads((baseline/name).read_text()), json.loads((gates/name).read_text())):
                self.assertEqual({k: gate[k] for k in old_gate if k not in ('timings', 'r20_selection')},
                                 {k: v for k, v in old_gate.items() if k not in ('timings', 'r20_selection')})
                self.assertEqual({k: gate['r20_selection'][k] for k in ('M', 'DQ')}, old_gate['r20_selection'])
                if gates == extended:
                    self.assertEqual(gate['design_columns_X'], [0, 5, 2, 6, 7])
                    self.assertEqual(gate['dqX_status'], 'fit')
                    self.assertEqual(len(gate['dqX']['coef'][0]), 7)

    def test_per_query_global_indices_metrics_and_curve_exclusion(self):
        out = self.outputs['expanded']
        with (out/'r20_synthetic_perq_dev.pkl').open('rb') as stream:
            payload = pickle.load(stream)
        records = payload['records']; self.assertTrue(records)
        self.assertEqual(payload['meta']['script_sha256'], hashlib.sha256(SOURCE.read_bytes()).hexdigest())
        cell = {tuple([int(r['split']), int(r['fold']), r['evalset'], r['mixture'], int(r['aseed']), r['method']]): r
                for r in csv_rows(out/'r12_synthetic_cells.csv')}
        by_split = {}
        for key, row in records.items():
            self.assertEqual(len(key), 6); self.assertNotIn('@', key[-1])
            q = row['q']; np.testing.assert_array_equal(row['qid'], self.archive['clean/query_raw_pids'][q])
            for metric in ('AP', 'R1', 'R5', 'R10', 'mINP'):
                value = float(np.mean(row[metric]))*(100 if metric in ('R1', 'R5', 'R10') else 1)
                self.assertAlmostEqual(value, float(cell[key]['mAP' if metric == 'AP' else metric]), places=12)
            if key[-1] == 'QE-DBA' and key[3] == 'M4':
                by_split.setdefault(key[0], set()).update(q.tolist())
        self.assertEqual(set(by_split), {2026, 2027})
        self.assertEqual(by_split[2026], by_split[2027])
        self.assertEqual(by_split[2026], set(range(len(self.archive['clean/txt_pids']))))
        with (out/'r12_synthetic_perq.pkl').open('rb') as stream:
            self.assertTrue(all('@' not in key[-1] for key in pickle.load(stream)))

    def test_association_parity_with_r20_head_and_diagnostic_only_outputs(self):
        baseline_script = self.root/'r20_at_f948dfaf.py'
        baseline_script.write_bytes(subprocess.check_output(['git','show',
            'f948dfaf7338a00735f9d95b039d533341c3ee8f:IRRA-main/tools/p4/transfer/r20_dq.py'],cwd=CODE))
        plain = self.run_script('r21_baseline_plain',baseline_script,LEGACY)
        for path in plain.glob('r12_*.csv'):
            self.assertEqual(path.read_bytes(),(self.outputs['development_plain']/path.name).read_bytes(),path.name)
        assoc_flags = ['--assoc_learn','--assoc_jacc']
        flags = self.run_script('r21_flags_only',SOURCE,LEGACY,assoc_flags)
        for path in plain.glob('r12_*.csv'):
            self.assertEqual(path.read_bytes(),(flags/path.name).read_bytes(),path.name)
        self.assertEqual((plain/'r12_synthetic_selection.json').read_bytes(),(flags/'r12_synthetic_selection.json').read_bytes())
        options = OPTIONS.copy()
        options[options.index('--curves1d'):options.index('--curves1d')] = ['MX','DQX']
        common = options+['--gate_x','--item_cams',str(self.cam),'--cam_homophily']
        mixes = ['M4','M4id','Mcam1','Mcam2']
        original = self.run_script('r21_p1_baseline',baseline_script,METHODS+X_METHODS,common,mixes,wrapper=True)
        expanded_options = common.copy()
        expanded_options[expanded_options.index('--curves1d'):expanded_options.index('--curves1d')] = ['A','J']
        expanded = self.run_script('r21_assoc_expanded',SOURCE,METHODS+X_METHODS+ASSOC_METHODS,
                                   expanded_options+assoc_flags,mixes,wrapper=True)
        is_new = lambda name: name in ASSOC_METHODS or name.startswith(('QE+A@','QE+J@'))
        for path in original.glob('r12_*.csv'):
            if path.name.endswith(('cells.csv','summary.csv','neardup.csv')):
                rows = [row for row in csv_rows(expanded/path.name) if not is_new(row['method'])]
                self.assertEqual(rows,csv_rows(path),path.name)
            else:
                self.assertEqual(path.read_bytes(),(expanded/path.name).read_bytes(),path.name)
        old_selection = json.loads((original/'r12_synthetic_selection.json').read_text())
        selection = json.loads((expanded/'r12_synthetic_selection.json').read_text())
        self.assertEqual([row for row in selection if not is_new(row['method'])],old_selection)
        for row in selection:
            if row['method'] in ASSOC_METHODS:
                self.assertTrue({'tie_triggered','tie_objective','tie_candidates'} <= row.keys())
        cells = csv_rows(expanded/'r12_synthetic_cells.csv')
        self.assertTrue(set(ASSOC_METHODS) <= {row['method'] for row in cells})
        for signal in ('A','J'):
            self.assertEqual(len({row['method'] for row in cells if row['method'].startswith('QE+'+signal+'@')}),50)
        for row in csv_rows(expanded/'r12_synthetic_diag_cells.csv'):
            if row['method'] in ASSOC_METHODS:
                self.assertTrue({'mass_correct','mass_wrong','coverage'} <= row.keys())
        for suffix in ('items','fitrows'):
            with np.load(original/f'r20_synthetic_{suffix}.npz') as old,np.load(expanded/f'r20_synthetic_{suffix}.npz') as new:
                self.assertEqual(old.files,new.files)
                for field in old.files:self.assertEqual(old[field].tobytes(),new[field].tobytes())
        old,new = [pickle.loads((out/'r20_synthetic_perq_dev.pkl').read_bytes())['records'] for out in (original,expanded)]
        self.assertEqual({key[-1] for key in new if key not in old},set(ASSOC_METHODS))
        for key,record in old.items():
            for field,value in record.items():self.assertEqual(new[key][field].tobytes(),value.tobytes())
        for key,record in new.items():
            if key[-1] in ASSOC_METHODS:
                cell = next(row for row in cells if tuple([int(row['split']),int(row['fold']),row['evalset'],row['mixture'],int(row['aseed']),row['method']]) == key)
                self.assertAlmostEqual(record['AP'].mean(),float(cell['mAP']),places=12)
        loss = csv_rows(expanded/'r20_synthetic_lossdecomp.csv')
        self.assertTrue({'QE+A','QE+J'} <= {row['method'] for row in loss})
        self.assertEqual([row for row in loss if row['method'] not in ASSOC_METHODS],
                         csv_rows(original/'r20_synthetic_lossdecomp.csv'))
        for label,enabled in [('r21_diag_both',assoc_flags),('r21_diag_A',['--assoc_learn'])]:
            diag = self.run_script(label,SOURCE,LEGACY,enabled+['--assoc_diag_only','--dump_gate','--dump_items','--perq_dev','--loss_decomp'])
            artifacts = {path.name for path in diag.glob('r*_synthetic_*')}
            self.assertEqual(artifacts, {f'r20_synthetic_{suffix}' for suffix in
                ('assoc_items.npz','assoc_items_schema.json','assoc.json','gate.json')})
            schema = json.loads((diag/'r20_synthetic_assoc_items_schema.json').read_text())
            self.assertEqual(schema['script_sha256'],hashlib.sha256(SOURCE.read_bytes()).hexdigest())
            with np.load(diag/'r20_synthetic_assoc_items.npz') as items:
                self.assertEqual(schema['rows'],len(items['E']))
                self.assertTrue(np.all(np.isnan(items['ll_M'][items['E']==0])))
                if len(enabled)==1:
                    for field in ('u_J','top1_J','ll_J'):self.assertTrue(np.all(np.isnan(items[field])))
                with np.load(self.outputs['expanded']/'r20_synthetic_items.npz') as reference:
                    keys = ['split','fold','evalset','mixture','aseed','gidx']
                    index = {key:i for i,key in enumerate(zip(*(reference[name] for name in keys)))}
                    order = [index[key] for key in zip(*(items[name] for name in keys))]
                    np.testing.assert_array_equal(items['E'],reference['E'][order])
                    np.testing.assert_array_equal(items['u_M'],reference['u'][order])
                    np.testing.assert_array_equal(items['r_M'],reference['r_M'][order])

    def test_gate_selection_dump_mass_columns_and_top10_records(self):
        out = self.outputs['expanded']; gates = json.loads((out/'r20_synthetic_gate.json').read_text())
        selections = json.loads((out/'r12_synthetic_selection.json').read_text())
        mapped = {(r['split'], r['fold'], r['method']): r for r in selections if 'r20_lambda' in r}
        self.assertEqual(len(gates), 4)
        for gate in gates:
            self.assertEqual(gate['dq_status'], 'fit'); self.assertLess(gate['selfcheck_max_abs'], 1e-6)
            for signal in ('M', 'DQ'):
                for rule in ('R1', 'R2'):
                    point = gate['r20_selection'][signal][rule]
                    row = mapped[(gate['split'], gate['fold'], f'QE+{signal}~{rule}')]
                    self.assertEqual((point['lambda'], point['eta'], point['feasible']),
                                     (row['r20_lambda'], row['r20_eta'], row['r20_feasible']))
                    for selected in (point, row):
                        self.assertIsInstance(selected['tie_triggered'], bool)
                        self.assertIsInstance(selected['tie_candidates'], list)
                        self.assertIn(selected['tie_objective'], ('mean_dmAP', 'worst_dR10'))
                        if selected['tie_triggered']:
                            self.assertGreaterEqual(len(selected['tie_candidates']), 2)
                        else:
                            self.assertEqual(selected['tie_candidates'], [])
                    self.assertEqual(point['tie_triggered'], row['tie_triggered'])
                    self.assertEqual(point['tie_objective'], row['tie_objective'])
                    self.assertEqual(point['tie_candidates'], row['tie_candidates'])
            self.assertEqual(set(gate['timings']), {'u_seconds', 'dq_fit_seconds', 'src2N_fit_seconds'})
            self.assertTrue(all(v >= 0 for v in gate['timings'].values()))
        for row in csv_rows(out/'r12_synthetic_diag_cells.csv'):
            self.assertIn('mass_correct', row); self.assertIn('mass_wrong', row)
            self.assertGreaterEqual(float(row['mass_correct']), -1e-12); self.assertGreaterEqual(float(row['mass_wrong']), -1e-12)
        with np.load(out/'r20_synthetic_items.npz', allow_pickle=False) as items:
            self.assertTrue(np.all(items['u'] <= items['E']+1e-12))
            np.testing.assert_array_equal(items['raw_pid'], self.archive['clean/query_raw_pids'][::2][self.archive['clean/img_pids']][items['gidx']])
        with (out/'r20_synthetic_perq_dev.pkl').open('rb') as stream:
            records = pickle.load(stream)['records']
        for key, row in records.items():
            if '|top10' not in key[-1]: continue
            base = records[(*key[:-1], 'QE-DBA')]
            for metric in ('R1', 'R5', 'R10'): np.testing.assert_array_equal(row[metric], base[metric])
        wrapper = json.loads((self.outputs['camera']/'wrapper.json').read_text())
        self.assertTrue(all(event['head'] in ('anyh', 'srci', 'gateC') for event in wrapper['events']))

    def test_unfit_archive_has_no_dq_cells_and_retains_legacy_values(self):
        folder = self.root/'opposed_inputs'; folder.mkdir()
        rng = np.random.default_rng(901); n, dim = 100, 8
        pid = np.repeat(np.arange(n), 2)
        vectors = rng.normal(size=(n, dim)); vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        ir = np.stack([vectors, -vectors], axis=1).reshape(-1, dim).astype(np.float32)
        rgb = rng.normal(size=ir.shape).astype(np.float32)
        text = rgb+ir; text /= np.linalg.norm(text, axis=1, keepdims=True)
        arrays = {'clean/text_features': text, 'clean/txt_pids': pid, 'clean/img_pids': pid,
                  'clean/query_raw_pids': 100000+pid, 'clean/f_rgb': rgb, 'clean/f_ir': ir,
                  'rgb_missing/f_rgb': np.zeros_like(rgb), 'ir_missing/f_ir': np.zeros_like(ir),
                  'rgb_noise_010/f_rgb': rgb, 'ir_noise_010/f_ir': ir,
                  'rgb_blur_k7/f_rgb': rgb, 'ir_blur_k7/f_ir': ir}
        dev, train = folder/'opposed.npz', folder/'training.npz'
        np.savez_compressed(dev, **arrays)
        vectors = rng.normal(size=(40, dim)); vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        training = np.stack([vectors, -vectors], axis=1).reshape(-1, dim).astype(np.float32)
        np.savez_compressed(train, f_ir=training, raw_pids=900000+np.repeat(np.arange(40), 2))
        methods = ['B*', 'QE-DBA', 'QE+M']
        common = ['--kappa_a_fixed', '1000000']
        original = self.run_script('unfit_old', OLD, methods, extra=common, mixes=['M4'], dev=dev, train=train)
        current = self.run_script('unfit_current', SOURCE, methods+['QE+DQ'],
                                  extra=common+['--dq_gate', '--dump_gate'], mixes=['M4'], dev=dev, train=train)
        self.assertEqual((original/'r12_synthetic_cells.csv').read_bytes(), (current/'r12_synthetic_cells.csv').read_bytes())
        cells = csv_rows(current/'r12_synthetic_cells.csv')
        self.assertEqual({row['method'] for row in cells}, set(methods))
        self.assertEqual(len(cells), 6)
        gates = json.loads((current/'r20_synthetic_gate.json').read_text())
        self.assertEqual(len(gates), 2)
        for row in gates:
            self.assertEqual(row['dq_status'], 'unfit'); self.assertEqual(row['mean_u'], 0)
            self.assertIsNone(row['dq'])
            self.assertLess(row['selfcheck_max_abs'], 1e-6)
        old_diag = csv_rows(original/'r12_synthetic_diag_cells.csv')
        new_diag = csv_rows(current/'r12_synthetic_diag_cells.csv')
        for old, new in zip(old_diag, new_diag): self.assertEqual(old, {key: new[key] for key in old})
        self.assertIn('unfit', (current/'subprocess.log').read_text(encoding='utf-8'))
        extended = self.run_script('unfit_x', SOURCE, methods+['QE+MX', 'QE+DQX'],
            extra=common+['--dq_gate', '--gate_x', '--curves2d', 'DQX', '--dump_gate'],
            mixes=['M4'], dev=dev, train=train)
        x_cells = csv_rows(extended/'r12_synthetic_cells.csv')
        self.assertEqual({row['method'] for row in x_cells}, set(methods+['QE+MX']))
        for gate in json.loads((extended/'r20_synthetic_gate.json').read_text()):
            self.assertEqual(gate['dqX_status'], 'unfit')
            self.assertIsNone(gate['dqX'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
