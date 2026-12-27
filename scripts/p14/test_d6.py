from . import d6 as m
from .common import *
import unittest,numpy as np,json


class Diagnostic(unittest.TestCase):
    def test_roles(self):
        m.await_inputs(m.binding())
        r,_=m.load()
        self.assertEqual(len(r),129)
        self.assertEqual(sum(v['positions']for v in r.values()),4352)
        self.assertFalse(set(m.core.TEST)&set(m.j4.IDS))
        self.assertEqual(m.ALIASES,{'t5w':'t5d','sham':'plain'})

    def test_sensor_before_fourth(self):
        a=dict(event=0,watch=1,decision=4,consumed=4,prior_impulse_Ns=.4)
        z=np.zeros((6,128))
        e=np.zeros((6,256));e[:,115]=1.
        v=np.zeros((6,4,22));v[:4,1,1]=.1
        v[:4,1,9]=[1.,2.,3.,12.]
        t=m.event(a,z,e,v)
        self.assertAlmostEqual(t['forward_6ms_N'],1000.)
        self.assertAlmostEqual(t['forward_8ms_N'],2250.)
        self.assertAlmostEqual(t['prior_interval_forward_N'],1500.)
        self.assertEqual(t['normal_8ms_N'],50.)
        zero=np.zeros((6,4,22));bad=zero.copy();bad[3,0,7]=1.
        with self.assertRaises(ValueError):m.totals(bad,z,e)
        with self.assertRaises(ValueError):m.totals(v,z,e)

    def test_reproduction(self):
        i=16320
        start=m.w2.sim.inputs(i)
        d,materials,r=m.core.scene(i)
        env=m.w2.sim.environment(m.PROBE)
        for pre,h in [(7,1),(0,2)]:
            params=m.core.config(pre,0)
            (a,z,e,*_),arr=m.record(m.PROBE,len(r),m.simulator,env,start,d,materials[h],r,params)
            result=m.totals(arr,z,e)
            orig,base,*_=m.core.rollout(m.w2.sim.environment(m.core.LIB),start,d,materials[h],r,params)
            self.assertEqual(orig['ctrl_hash'],a['ctrl_hash'])
            np.testing.assert_array_equal(z[:,:49],base[:,:49])
            self.assertAlmostEqual(result['pole_m'],a['slip_m'])
            event=m.event(a,z,e,arr)
            self.assertIn('forward_6ms_N',event)
            self.assertGreater(result['normal_Ns'],0.)
            json.dumps([result,event],allow_nan=False)
        walk=m.w2.sim.environment(m.WALK)
        for group in ['plain','t1w','mixed_old']:
            args=m.w2.params('period',d['speed'],walk,1200)
            (a,z,e,*_),arr=m.record(m.WALK,1200,m.w2.invoke,args,d,start,m.w2.MATERIAL[group],r[:1200])
            ref=m.w2.params('period',d['speed'],m.w2.sim.environment(m.w2.LIB),1200)
            prior,q,*_=m.w2.invoke(ref,d,start,m.w2.MATERIAL[group],r[:1200])
            self.assertEqual(a['ctrl_hash'],prior['ctrl_hash'])
            t=m.totals(arr,z,e)
            self.assertAlmostEqual(t['pole_m'],a['slip_m'])
            self.assertLessEqual(t['over30_m'],t['point_m'])
