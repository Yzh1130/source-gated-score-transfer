"""Synthetic operating-point and envelope checks."""
from pathlib import Path
import copy
import sys
import unittest
import numpy as np

CODE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE))
from tools.p4.r19.core import select_lambda
from tools.p4.r20.calib import (map_signal, select_2d, frontier, envelope,
                               envelope_s2, s2_statistic)


def row(lam, eta=1, gain=1, r1=0, r10=0):
    return dict(lambda_=lam, eta=eta, dmAP=[gain]*5, dR1=[r1]*5, dR10=[r10]*5) | {'lambda':lam}


class SelectionTests(unittest.TestCase):
    def test_map_is_exact_and_inputs_untouched(self):
        signal = np.array([0., .01, .25, .5, 1.]); before = signal.copy()
        for lam in (.1, .5, 1):
            for eta in (.5, .75, 1, 1.5, 2):
                np.testing.assert_array_equal(map_signal(signal, lam, eta), lam*signal**eta)
        np.testing.assert_array_equal(signal,before)
        for args in ((-1,1),(1,0),(np.nan,1),(1,np.inf)):
            with self.assertRaises(ValueError):map_signal(signal,*args)
        with self.assertRaises(ValueError):map_signal([-0.1],1,1)

    def test_eta_one_matches_existing_selector_feasible_and_fallback(self):
        rng = np.random.default_rng(112)
        for limit in (-1., -2.):
            for _ in range(50):
                table = [dict(row(lam),dmAP=rng.normal(size=5).tolist(),
                              dR1=rng.normal(-.2,.8,size=5).tolist(),
                              dR10=rng.normal(-.5,1,size=5).tolist()) for lam in (.1,.3,.5,1)]
                expected, feasible = select_lambda(table,limit)
                for key in ('dmAP','dR10'):
                    objective=[float(np.mean(r[key])) if key=='dmAP' else float(np.min(r[key])) for r in table]
                    self.assertTrue(all(abs(x-y)>=1e-12 for i,x in enumerate(objective) for y in objective[i+1:]))
                actual = select_2d(table,r10_limit=limit)
                self.assertEqual((actual['lambda'],actual['feasible']),(expected,feasible))
        table = [row(.1,gain=100,r10=-5),row(.3,gain=-100,r10=-3.1),row(.5,gain=0,r10=-3)]
        expected, feasible = select_lambda(table,-1)
        actual = select_2d(table,'R1')
        self.assertEqual((actual['lambda'],actual['feasible']),(expected,feasible))
        self.assertFalse(actual['feasible'])

    def test_feasibility_is_per_type_and_rules_keep_exact_boundaries(self):
        feasible = row(.2,gain=1,r1=-.5,r10=-1)
        bad = row(.1,gain=100);bad['dR1'][-1] = -.50000000001
        chosen = select_2d([bad,feasible])
        self.assertEqual(chosen['lambda'],.2)
        self.assertEqual(len(chosen['table']),2)
        self.assertFalse(chosen['table'][0]['feasible'])
        self.assertEqual(select_2d([row(.1,r10=-2),row(.2,r10=-1.5)],'R2')['lambda'],.1)
        self.assertFalse(select_2d([row(.1,r10=-2)],'R1')['feasible'])

    def test_ties_use_lambda_log_eta_then_eta_with_global_maximum(self):
        table = [row(.4,.5),row(.3,2),row(.3,.5),row(.3,1.5),row(.3,1)]
        self.assertEqual((select_2d(table)['lambda'],select_2d(table)['eta']),(.3,1))
        self.assertEqual(select_2d([row(.2,2),row(.2,.5)])['eta'],.5)
        table = [row(.1,gain=0),row(.2,gain=.9e-12),row(.3,gain=1.8e-12)]
        self.assertEqual(select_2d(table)['lambda'],.2)
        self.assertEqual(select_2d([row(.1,gain=0),row(.2,gain=1e-12)])['lambda'],.2)

    def test_input_not_changed_and_invalid_grid_is_rejected(self):
        table = [row(.1,.5),row(.2,2,gain=2)];before = copy.deepcopy(table)
        result = select_2d(table)
        self.assertEqual(table,before)
        result['table'][0]['dmAP'][0] = 99
        self.assertEqual(table,before)
        for bad in ([],[row(0)],[row(.1,0)],[row(.1),row(.1)]):
            with self.assertRaises(ValueError):select_2d(bad)
        with self.assertRaises(ValueError):select_2d([row(.1)],'other')
        with self.assertRaises(ValueError):select_2d([dict(row(.1),dmAP=[np.nan]*5)])

    def test_near_tie_metadata_and_eta_one_boundary_differs_from_frozen_selector(self):
        for fallback in (False,True):
            table=[row(.1,gain=0,r10=-3 if fallback else 0),
                   row(.2,gain=1e-13,r10=-3+1e-13 if fallback else 0)]
            chosen=select_2d(table)
            self.assertEqual(chosen['lambda'],.1)
            self.assertTrue(chosen['tie_triggered'])
            self.assertEqual([p['lambda'] for p in chosen['tie_candidates']],[.1,.2])
            self.assertEqual(chosen['tie_objective'],'worst_dR10' if fallback else 'mean_dmAP')
            self.assertEqual(select_lambda(table,-1)[0],.2)
        chosen=select_2d([row(.1,gain=0),row(.2,gain=1e-12)])
        self.assertFalse(chosen['tie_triggered'])
        self.assertEqual(chosen['tie_candidates'],[])


class EnvelopeTests(unittest.TestCase):
    def test_frontier_duplicate_dominance_and_origin(self):
        points = [(2,1),(1,2),(1,1),(3,3),(4,2),(.5,-1)]
        np.testing.assert_array_equal(frontier(points),[[0,0],[1,2],[3,3]])
        # A positive zero-cost point dominates the inserted baseline.
        np.testing.assert_array_equal(frontier([(0,1),(1,.5)]),[[0,1]])

    def test_piecewise_linear_and_constant_endpoint_values(self):
        result = envelope([(1,2),(3,4),(5,3)],[-1,0,.5,1,2,3,4,10])
        np.testing.assert_allclose(result['values'],[0,0,1,2,3,4,4,4],rtol=0,atol=0)
        self.assertEqual(result['Lmax'],5)
        self.assertEqual(result['frontier_Lmax'],3)
        result = envelope([(1,2),(3,4)],[-1,0,1,2,4],include_origin=False)
        np.testing.assert_array_equal(result['values'],[2,2,2,3,4])

    def test_s2_matches_hand_computation_21_points(self):
        result = s2_statistic([(0,0),(1,1)],[(0,0),(1,2)])
        self.assertFalse(result['small_cost'])
        self.assertEqual(len(result['grid']),21)
        self.assertEqual(result['S2'],.5)
        np.testing.assert_allclose(result['difference'],np.linspace(0,1,21))
        self.assertEqual(envelope_s2([(0,0),(1,1)],[(0,0),(1,2)]),.5)

    def test_small_cost_uses_limited_point_maximum_and_strict_threshold(self):
        result = s2_statistic([(.01,1),(.2,5)],[ (.03,2),(.04,1)])
        self.assertTrue(result['small_cost'])
        self.assertEqual(result['S2'],1)
        self.assertFalse(s2_statistic([(.05,1)],[ (.05,2)])['small_cost'])
        self.assertEqual(envelope_s2([],[]),0)

    def test_raw_and_frontier_domains_are_explicit(self):
        raw = s2_statistic([(1,1),(5,.5)],[(1,2),(5,.5)],lmax_source='raw')
        edge = s2_statistic([(1,1),(5,.5)],[(1,2),(5,.5)],lmax_source='frontier')
        self.assertEqual(raw['grid'][-1],5)
        self.assertEqual(edge['grid'][-1],1)
        self.assertNotEqual(raw['S2'],edge['S2'])
        with self.assertRaises(ValueError):s2_statistic([],[],lmax_source='other')


if __name__ == '__main__':
    unittest.main()
