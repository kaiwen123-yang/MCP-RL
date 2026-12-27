from . import k6 as m
import unittest,numpy as np
from unittest.mock import patch


def session(n=2001):
    clock=np.arange(n,dtype=np.int64)*2_000_000
    x=np.zeros((n,46));x[:,36]=1.
    t=clock.copy()
    v=np.zeros((n,7));v[:,-1]=1.
    vel={'right':np.zeros((n,3))}
    return clock,x,vel,(t,v)


class Secondary(unittest.TestCase):
    def test_identity(self):
        m.await_inputs(m.binding())
        self.assertEqual(len(m.load()[0]),2)
        self.assertEqual(sum(t['positions']for t in m.load()[0].values()),0)
        self.assertEqual(m.accepted(7)['id'],m.old.job(7))

    def test_empty(self):
        w,x,vel,(t,v)=session()
        v[600,0]=90.
        r,q=m.outcomes(w,x,vel,(t,v),1000,'as_recorded',0)
        self.assertEqual([r[0]['valid'],r[0]['invalid'],r[0]['rmse']],[0,1,None])
        self.assertEqual(q['observed'].shape,(0,5))
        self.assertEqual(q['right'].shape,(0,4))
        self.assertEqual(m.coverage(t,v,w,1000)['jump'],1)
        v[:,3:7]=0
        with self.assertRaises(ValueError):m.outcomes(w,x,vel,(t,v),100,'as_recorded',0)

    def test_nonempty(self):
        w,x,vel,(t,v)=session()
        v[500,0]=80.
        for horizon in [100,1000]:
            a=m.outcomes(w,x,vel,(t,v),horizon,'as_recorded',0)
            b=m.k.outcomes(w,x,vel,(t,v),horizon,'as_recorded',0)
            self.assertEqual(a[0],b[0])
            for k in a[1]:np.testing.assert_array_equal(a[1][k],b[1][k])
        v[500,4]=np.nan
        result=m.coverage(t,v,w,100)
        self.assertEqual(result['nonfinite'],1)
        self.assertEqual(result['any_invalid'],1)
        with patch.object(m.k,'outcomes',side_effect=ValueError('other failure')):
            with self.assertRaisesRegex(ValueError,'other failure'):m.outcomes(w,x,vel,(t,v),1000,'as_recorded',0)

    def test_aggregate(self):
        complete=m.prior(1)
        trials=[dict(complete,trial=i)for i in m.old.IDS]
        trials[6]['metrics']=[dict(a,valid=0,rmse=None,mae=None)if a['ticks']==1000 else a
                               for a in complete['metrics']]
        with patch.object(m,'accepted',return_value={}):
            result=m.combine(trials)
            for q in result['methods']:
                self.assertEqual(q['trials'],8 if q['ticks']==100 else 7)
            self.assertTrue(all(q['parents']==(8 if q['block']=='100'else 7)for q in result['contrasts']))
            with self.assertRaises(ValueError):m.combine(trials[:-1])
