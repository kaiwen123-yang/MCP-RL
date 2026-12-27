from . import k8 as m
from .test_k5 import packets
import numpy as np,unittest


class Switch(unittest.TestCase):
    def test_registry(self):
        r,_=m.load();m.await_inputs(m.binding())
        self.assertEqual(len(r),5)
        self.assertEqual(sum(v['positions']for v in r.values()),0)

    def test_no_event(self):
        x=packets(500);base=m.k.estimate(x,4)
        for k in m.CFG['modes'].values():
            a,q=m.switch(x,k,0,base)
            self.assertEqual(q['activation'],-1)
            np.testing.assert_array_equal(a,base)

    def test_drifted_state(self):
        x=packets(3200);x[100:155,45]+=20.
        baseline=m.k.estimate(x,4)
        self.assertGreater(baseline[-1,2],1.)
        for wait in [0,1000]:
            signatures=set()
            for k in (3,1,7,8):
                a,q=m.switch(x,k,wait,baseline)
                b=q['activation'];self.assertEqual(b,q['first']+wait+1)
                self.assertGreater(b,110)
                signatures.add(q['prefix_sha'])
                y=x.copy();y[b+100:,45]+=3.
                z,r=m.switch(y,k,wait)
                self.assertEqual(r['first'],q['first'])
                np.testing.assert_array_equal(a[:b+100],z[:b+100])
                if k in [1,3]:
                    self.assertEqual(q['reset_mps'],0.)
                    self.assertLess(abs(a[-1,2]),.01)
                else:self.assertGreater(q['reset_mps'],.95)
            self.assertEqual(len(signatures),1)

    def test_gap(self):
        t=np.arange(0,1300,100);e=np.zeros(len(t))
        s=m.score(t,e,90,.05)
        self.assertEqual(s['valid_windows'],12)
        self.assertEqual(s['first_confirm_s'],1.02)
        s=m.score(np.delete(t,4),np.delete(e,4),0,.05)
        self.assertEqual(s['first_confirm_s'],2.)
        e[::3]=.06
        self.assertIsNone(m.score(t,e,0,.05)['first_confirm_s'])
        self.assertEqual(m.score(t,e,2000,.05)['valid_windows'],0)
        self.assertEqual(m.score(t,e,0,.10)['first_confirm_s'],1.)
        with self.assertRaises(ValueError):m.score(np.array([2,8]),np.zeros(2),2,.05)
