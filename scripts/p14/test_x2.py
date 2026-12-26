import unittest
from . import x,x2,y,z,o_sim as sim
from .common import *
import numpy as np
from pathlib import Path
class Conditional(unittest.TestCase):
    def test_plan(self):
        x2.await_inputs(x2.binding())
        rows,_=x2.load()
        self.assertEqual(len(rows),74)
        self.assertEqual(sum(r['positions']for r in rows.values()),2768)
        self.assertFalse(set(x2.TEST)&set(x.ROOTS))
        self.assertFalse(set(x2.TEST)&set(z.PARENTS))
        self.assertTrue(all(x2.settings(k)['sense']==3 for k in x2.CFG['levels']))
        self.assertLess(max(x2.TEST),16500)
    def test_real_counterparts(self):
        i=16448;old=x2.original(i);env=sim.environment(x2.LIB)
        with np.load(x2.ORIGINAL/x.entry(i)/'integration.npz')as f:start=f['q0'],f['state']
        check(all(t['matched']for t in x2.develop(old,env,start,i)),'historical mismatch')
    def test_trigger_next_only(self):
        i=16448;env=sim.environment(x2.LIB)
        with np.load(x2.ORIGINAL/x.entry(i)/'integration.npz')as f:start=f['q0'],f['state']
        a,z,e,r,L=x2.scene(env,start,i,'ice','mid','dev')
        self.assertEqual(e.shape[1],256)
        self.assertTrue(a['first_enabled']>0)
        k=a['first_enabled'];self.assertGreaterEqual(max(e[k-1,240:244]),.0025)
        self.assertTrue(np.all(e[:k,244]==0))
        with np.load(x2.ORIGINAL/x.job('transfer',i)/'ice_M_S2.npz')as f:
            np.testing.assert_array_equal(z[:k,37:49],f['command'][:k])
        json.dumps(a,allow_nan=False)
    def test_gate(self):
        demo=[dict(identity=[dict(matched=True),dict(matched=True)],
                arms=[dict(variant=k,scene=f,success=True,qualified=True,utility=1. if k=='mid'else .55)for k in x2.CFG['levels']for f in y.SPEC['worlds']])]*16
        v=x2.choose(demo)
        self.assertEqual(v['active'],'mid')
        self.assertTrue(v['qualified'])
        self.assertFalse(x2.choose(demo[:15])['matched'])
