"""Synthetic transactions and paired availability invariants."""
from pathlib import Path
import random
import sys
import unittest
import numpy as np

CODE = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(CODE))
from tools.p4.r20.interventions import apply_episode


def labels_for(ids,C,temperature=1):
    ids=np.asarray(ids);C=np.asarray(C)
    def label(av):
        full=np.flatnonzero(av==0);result={}
        for j in np.flatnonzero(av==1):
            same=ids[full]==ids[j]
            if len(full):
                z=temperature*C[j,full];p=np.exp(z-z.max());p/=p.sum()
                result[int(j)]=(int(same.any()),float(p[same].sum()))
            else:result[int(j)]=(0,0.)
        return result
    return label


def run(av,ids,C,kind,cams=None,seed=19,prob=1,label_fn=None):
    av=np.asarray(av);ids=np.asarray(ids);C=np.asarray(C)
    return apply_episode(av,ids,C,cams,kind,np.random.default_rng(seed),prob,
                         label_fn or labels_for(ids,C))


class InterventionTests(unittest.TestCase):
    def assert_invariants(self,before,after,pairs,cams=None):
        np.testing.assert_array_equal(np.bincount(before,minlength=3),np.bincount(after,minlength=3))
        np.testing.assert_array_equal(np.flatnonzero(before==2),np.flatnonzero(after==2))
        self.assertEqual(len({i for a,b,_ in pairs for i in (a,b)}),2*len(pairs))
        for a,b,cam in pairs:
            self.assertEqual((int(before[a]),int(after[a]),int(before[b]),int(after[b])),(0,1,1,0))
            if cams is not None:
                self.assertEqual(cams[a],cams[b]);self.assertEqual(cam,cams[a])
        if cams is not None:
            cams=np.asarray(cams)
            for cam in np.unique(cams):
                np.testing.assert_array_equal(np.bincount(before[cams==cam],minlength=3),
                                              np.bincount(after[cams==cam],minlength=3))

    def test_del_converts_all_own_full_and_pairs_same_camera(self):
        av=np.array([1,0,0,1,1,2]);ids=np.array([1,1,1,2,3,4]);C=np.zeros((6,6))
        cams=np.array(['cam1','cam1','cam2','cam1','cam2','cam1'])
        snapshots=(av.copy(),ids.copy(),C.copy(),cams.copy())
        result,pairs,logs,final=run(av,ids,C,'I-del',cams)
        np.testing.assert_array_equal(result,[1,1,1,0,0,2])
        self.assertEqual(pairs,[(1,3,'cam1'),(2,4,'cam2')])
        self.assertEqual(logs[0]['status'],'applied');self.assertEqual(logs[0]['R_X'],[0])
        self.assertEqual(logs[0]['E_before'],[1]);self.assertEqual(logs[0]['E_after'],[0])
        self.assertEqual(logs[0]['E_final'],[0]);self.assertTrue(final[0]['condition_met'])
        self.assert_invariants(av,result,pairs,cams)
        for original,snapshot in zip((av,ids,C,cams),snapshots):np.testing.assert_array_equal(original,snapshot)

    @staticmethod
    def wrong_fixture():
        av=np.array([1,0,0,1,0]);ids=np.array([1,1,1,2,3]);C=np.zeros((5,5))
        C[0,[1,2,3,4]]=[0,1,5,-3]
        return av,ids,C

    def test_wrong_keeps_weakest_donor_and_mutually_pairs_strong_wrong(self):
        av,ids,C=self.wrong_fixture()
        result,pairs,logs,final=run(av,ids,C,'I-wrong',np.array([1]*5))
        np.testing.assert_array_equal(result,[1,0,1,0,0])
        log=logs[0];self.assertEqual(log['status'],'applied')
        self.assertEqual((log['k_keep'],log['distractor']),(1,3))
        self.assertEqual(pairs,[(2,3,1)])
        self.assertEqual(log['E_after'],[1]);self.assertGreaterEqual(log['u_before'][0]-log['u_after'][0],.1)
        self.assertTrue(final[0]['condition_met']);self.assert_invariants(av,result,pairs,np.array([1]*5))

    def test_wrong_chooses_strongest_candidate_ties_by_item_index(self):
        av=np.array([1,0,0,1,1,0]);ids=np.array([1,1,1,2,3,4]);C=np.zeros((6,6))
        C[0,[1,2,3,4,5]]=[0,1,6,7,-3]
        _,_,logs,_=run(av,ids,C,'I-wrong')
        self.assertEqual(logs[0]['distractor'],4)
        C[0,3]=7
        _,_,logs,_=run(av,ids,C,'I-wrong')
        self.assertEqual(logs[0]['distractor'],3)

    def test_wrong_without_stronger_distractor_rolls_back(self):
        av,ids,C=self.wrong_fixture();C[0,3]=-1
        result,pairs,logs,_=run(av,ids,C,'I-wrong')
        np.testing.assert_array_equal(result,av);self.assertEqual(pairs,[])
        self.assertEqual(logs[0]['status'],'no_stronger_distractor')
        self.assertEqual(logs[0]['counts_before'],logs[0]['counts_after'])
        self.assertEqual(logs[0]['u_before'],logs[0]['u_after'])

    def test_wrong_effect_requires_unrounded_drop_at_least_point_ten(self):
        av=np.array([1,0,0,1]);ids=np.array([1,1,1,2]);C=np.zeros((4,4))
        C[0,[1,2,3]]=[.1,.2,.9]
        for before_u,after_u,status in ((.5,.4000000000005,'ineffective'),
                                         (.25,.15,'applied'),
                                         (.5,.3999999999995,'applied')):
            with self.subTest(before=before_u,after=after_u):
                def label(states):
                    result={}
                    for j in np.flatnonzero(states==1):
                        e=int(np.any((ids==ids[j])&(states==0)))
                        u=(before_u if states[3]==1 else after_u) if j==0 else .25*e
                        result[int(j)]=(e,u)
                    return result
                result,pairs,logs,final=run(av,ids,C,'I-wrong',label_fn=label)
                self.assertEqual(logs[0]['status'],status)
                if status=='ineffective':
                    np.testing.assert_array_equal(result,av);self.assertEqual(pairs,[])
                    self.assertFalse(final[0]['condition_met'])
                else:
                    self.assertTrue(final[0]['condition_met'])
                    self.assertGreaterEqual(before_u-after_u,.10)

    def test_rel_effect_rejects_any_unrounded_quality_decrease(self):
        av=np.array([1,1,0,0]);ids=np.array([1,1,1,2]);C=np.zeros((4,4))
        C[0,1]=C[1,0]=1.
        for after_u,status in ((.5-5e-13,'ineffective'),(.5,'applied'),(.5+5e-13,'applied')):
            with self.subTest(after=after_u):
                def label(states):
                    result={}
                    for j in np.flatnonzero(states==1):
                        e=int(np.any((ids==ids[j])&(states==0)))
                        result[int(j)]=(e,((after_u if np.any(states[:2]==0) else .5) if ids[j]==1 else 0.))
                    return result
                result,pairs,logs,final=run(av,ids,C,'I-rel',label_fn=label)
                self.assertEqual(logs[0]['status'],status)
                if status=='ineffective':
                    np.testing.assert_array_equal(result,av);self.assertEqual(pairs,[])
                    self.assertTrue(final[0]['condition_met'])
                else:
                    self.assertTrue(final[0]['condition_met'])
                    self.assertGreaterEqual(logs[0]['u_after'][0],logs[0]['u_before'][0])

    def test_missing_partner_and_camera_mismatch_are_atomic(self):
        av=np.array([1,1,0]);ids=np.array([1,1,2]);C=np.ones((3,3))
        result,pairs,logs,_=run(av,ids,C,'I-rel',np.array([1,1,2]))
        np.testing.assert_array_equal(result,av);self.assertEqual(pairs,[])
        self.assertEqual(logs[0]['status'],'no_partner')
        self.assertEqual(logs[0]['camera_counts_before'],logs[0]['camera_counts_after'])
        # A donor addition cannot be balanced without a non-target full item.
        av=np.array([1,0,1]);ids=np.array([1,1,2]);C=np.zeros((3,3));C[0,2]=5
        result,pairs,logs,_=run(av,ids,C,'I-wrong')
        np.testing.assert_array_equal(result,av);self.assertEqual(logs[0]['status'],'no_partner')

    def test_distractor_identity_cannot_supply_its_own_complement(self):
        av=np.array([1,0,1,0]);ids=np.array([1,1,2,2]);C=np.zeros((4,4));C[0,2]=5
        # seed 8 picks identity 1 and not identity 2 at p=.5.
        result,pairs,logs,_=run(av,ids,C,'I-wrong',seed=8,prob=.5)
        self.assertEqual([x['target_id'] for x in logs],[1])
        self.assertEqual(logs[0]['status'],'no_partner')
        np.testing.assert_array_equal(result,av);self.assertEqual(pairs,[])

    def test_rel_adds_best_same_id_item_preserving_other_receivers(self):
        av=np.array([1,1,0,2]);ids=np.array([1,1,2,3]);C=np.full((4,4),-5.)
        C[0,1]=C[1,0]=5
        result,pairs,logs,final=run(av,ids,C,'I-rel',np.array([1,1,1,2]))
        log=logs[0];self.assertEqual(log['status'],'applied')
        self.assertNotEqual(log['j0'],log['k_best'])
        self.assertEqual(log['R_X'],[log['j0']])
        self.assertEqual(result[log['j0']],1);self.assertEqual(result[log['k_best']],0)
        self.assertEqual(log['E_before'],[0]);self.assertEqual(log['E_after'],[1])
        self.assertGreaterEqual(log['u_after'][0],log['u_before'][0])
        self.assertTrue(final[0]['condition_met']);self.assert_invariants(av,result,pairs,np.array([1,1,1,2]))

    def test_already_reliable_and_rgb_only_best_have_named_rollbacks(self):
        for states,reason in (([1,0,0],'already_reliable'),([1,2,0],'constraint_violation')):
            av=np.array(states);ids=np.array([1,1,2]);C=np.ones((3,3))
            result,pairs,logs,_=run(av,ids,C,'I-rel')
            self.assertEqual(logs[0]['status'],reason)
            np.testing.assert_array_equal(result,av);self.assertEqual(pairs,[])

    def test_ineffective_and_invalid_trial_labels_revert_every_change(self):
        av,ids,C=self.wrong_fixture()
        def unchanged_quality(states):
            return {int(j):(int(np.any((ids==ids[j])&(states==0))),float(np.any((ids==ids[j])&(states==0))))
                    for j in np.flatnonzero(states==1)}
        result,pairs,logs,_=run(av,ids,C,'I-wrong',label_fn=unchanged_quality)
        self.assertEqual(logs[0]['status'],'ineffective');np.testing.assert_array_equal(result,av)
        self.assertEqual(pairs,[])
        av=np.array([1,1,0]);ids=np.array([1,1,2]);C=np.ones((3,3))
        def invalid_trial(states):
            return {int(j):(0,1. if np.any(states[:2]==0) and j<2 else 0.) for j in np.flatnonzero(states==1)}
        result,pairs,logs,_=run(av,ids,C,'I-rel',label_fn=invalid_trial)
        self.assertEqual(logs[0]['status'],'constraint_violation')
        np.testing.assert_array_equal(result,av);self.assertEqual(pairs,[])

    def test_targets_sorted_and_preselected_targets_and_changed_items_excluded_from_pool(self):
        av=np.array([1,0,1,0,1,0,1,1,2]);ids=np.array([30,30,10,10,20,20,40,50,60]);C=np.zeros((9,9))
        result,pairs,logs,_=run(av,ids,C,'I-del')
        self.assertEqual([x['target_id'] for x in logs],[10,20,30])
        self.assertEqual([x['status'] for x in logs],['applied','applied','no_partner'])
        self.assertEqual({b for _,b,_ in pairs},{6,7})
        self.assertEqual([result[i] for i in (0,2,4)],[1,1,1])
        self.assert_invariants(av,result,pairs)

    def test_final_verification_reports_later_interference_without_undo(self):
        av=np.array([1,0,0,1,0,0,1,1]);ids=np.array([1,1,1,2,2,2,3,4]);C=np.zeros((8,8))
        C[0,[1,2,6,7]]=[0,1,8,-1];C[3,[4,5,6,7]]=[0,1,-1,8]
        def changing_quality(states):
            result={}
            for j in np.flatnonzero(states==1):
                e=int(np.any((ids==ids[j])&(states==0)))
                if j==0:u=.8 if states[6]==1 else (.5 if states[7]==1 else .75)
                elif j==3:u=.9 if states[7]==1 else .4
                else:u=.2 if e else 0.
                result[int(j)]=(e,u)
            return result
        result,pairs,logs,final=run(av,ids,C,'I-wrong',label_fn=changing_quality)
        self.assertEqual([x['status'] for x in logs],['applied','applied'])
        self.assertEqual(logs[0]['u_after'],[.5]);self.assertEqual(logs[0]['u_final'],[.75])
        self.assertFalse(final[0]['condition_met']);self.assertTrue(final[1]['condition_met'])
        self.assertEqual(result[6],0);self.assertEqual(result[7],0)
        self.assert_invariants(av,result,pairs)

    def test_seed_reproducibility_probability_zero_and_global_random_state(self):
        av=np.array([1,1,0]);ids=np.array([1,1,2]);C=np.ones((3,3))
        before_np=np.random.get_state();before_py=random.getstate()
        a=run(av,ids,C,'I-rel',seed=77);b=run(av,ids,C,'I-rel',seed=77)
        np.testing.assert_array_equal(a[0],b[0]);self.assertEqual(a[1:],b[1:])
        after_np=np.random.get_state()
        self.assertEqual(before_np[0],after_np[0]);np.testing.assert_array_equal(before_np[1],after_np[1])
        self.assertEqual(before_np[2:],after_np[2:]);self.assertEqual(before_py,random.getstate())
        result,pairs,logs,final=run(av,ids,C,'I-rel',prob=0)
        np.testing.assert_array_equal(result,av);self.assertEqual((pairs,logs,final),([],[],[]))

    def test_randomized_count_camera_receiver_and_pair_invariants(self):
        population=np.random.default_rng(171)
        for kind in ('I-del','I-wrong','I-rel'):
            for with_cameras in (False,True):
                for episode in range(50):
                    ids=np.repeat(np.arange(6),3)
                    states=population.choice([0,1,2],size=len(ids),p=[.45,.45,.1])
                    C=population.normal(size=(len(ids),len(ids)))
                    cams=population.integers(1,3,len(ids)) if with_cameras else None
                    result,pairs,logs,final=run(states,ids,C,kind,cams,seed=episode,prob=.6)
                    self.assert_invariants(states,result,pairs,cams)
                    self.assertEqual(len(logs),len(final))
                    self.assertEqual([log['target_id'] for log in logs],sorted(log['target_id'] for log in logs))
                    for log in logs:
                        self.assertTrue(np.all(result[log['R_X']]==1))
                        self.assertEqual(log['counts_before'],log['counts_after'])
                        self.assertEqual(log['camera_counts_before'],log['camera_counts_after'])

    def test_callback_array_and_indexed_forms_and_input_validation(self):
        av=np.array([1,1,0]);ids=np.array([1,1,2]);C=np.ones((3,3));base=labels_for(ids,C)
        def full_arrays(states):
            labels=base(states);e=np.zeros(len(states));u=np.zeros(len(states))
            for j,(a,b) in labels.items():e[j]=a;u[j]=b
            return e,u
        def indexed(states):
            labels=base(states);indices=np.array(list(labels));return {'indices':indices,'E':np.array([x[0] for x in labels.values()]),'u':np.array([x[1] for x in labels.values()])}
        a=run(av,ids,C,'I-rel',label_fn=base)
        for callback in (full_arrays,indexed):
            b=run(av,ids,C,'I-rel',label_fn=callback)
            np.testing.assert_array_equal(a[0],b[0]);self.assertEqual(a[1:],b[1:])
        with self.assertRaises(ValueError):run(av,ids,C,'unknown')
        with self.assertRaises(ValueError):run(av,ids,C,'I-rel',prob=2)
        with self.assertRaises(ValueError):run([1,3,0],ids,C,'I-rel')
        with self.assertRaises(ValueError):run(av,ids,C,'I-rel',cams=[1])
        with self.assertRaises(ValueError):run(av,ids,C,'I-rel',label_fn=lambda _: {})


if __name__ == '__main__':
    unittest.main()
