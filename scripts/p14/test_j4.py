import json, tempfile, unittest
from pathlib import Path
from . import j4 as j, j4_core as c
import numpy as np


class Event(unittest.TestCase):
    def test_design(self):
        rows,r=j.load()
        self.assertEqual(len(rows),641)
        self.assertEqual(sum(r['positions'] for r in rows.values()),9344)
        j.await_inputs(j.binding())
        for block in (c.TRAIN,c.VAL,c.TEST):
            h=j.Counter()
            for i in block:
                d,v,r=c.scene(i)
                h[d['speed'],d['route']]+=1
                self.assertTrue(.1<d['frac']<.92)
                self.assertEqual([m['name'] for m in v],c.CFG['profiles'])
            self.assertEqual(len(h),8)
            self.assertEqual(max(h.values()),len(block)//8)

    def test_model(self):
        m,_=j.w4.m_speed.plant()
        for f,k in enumerate(['FL','FR','RL','RR']):
            self.assertTrue(np.allclose(m.body(k+'_thigh').pos,[0,.0955*(-1)**f,0]))
            self.assertTrue(np.allclose(m.body(k+'_foot').pos,[-.002,0,-.213]))
            self.assertTrue(np.allclose(m.body(k+'_calf').pos,[0,0,-.213]))
            self.assertEqual(m.body(k+'_hip').jntadr[0],1+3*f)
        with self.assertRaises(ValueError):c.config(7,1,True,1)
        with self.assertRaises(ValueError):c.config(7,2,False,1,[np.zeros(24)])

    def test_mask_bounds(self):
        a=np.ones((16,4,3,6))
        self.assertEqual(max(j.bounds(a)['conditional_gap']),0)
        a[:,:2,:,:3]=0;a[:,2:,:,3:]=0
        self.assertEqual(j.bounds(a)['conditional_gap'],[.5]*3)
        z=np.zeros((30,128));v=z.copy();v[4,37]=.2
        with self.assertRaises(ValueError):c.compare({},v,5,z)
        with self.assertRaises(ValueError):c.compare({},v,-1,z)
        self.assertEqual(c.compare({},v,4,z),4)

    def test_counterfactual_prefix(self):
        start=c.w2.sim.inputs(16320)
        with tempfile.TemporaryDirectory(dir=j.ROOT/'work') as td:
            v=j.tree(Path(td),start,16320,1,mini=True)
            self.assertEqual(v['physical'],6)
            self.assertEqual(len(v['rows']),6)
            self.assertTrue(all(q['consumed']>=0 for q in v['rows']))
            self.assertEqual(len({r['before_packet']for r in v['rows']}),1)
            self.assertEqual(len({r['actor_hash']for r in v['rows']}),2)
            self.assertTrue(all(r['stimulated_ticks']>0 for r in v['rows'][3:]))
            json.dumps(v,allow_nan=False)

    def test_equivalence(self):
        start=c.w2.sim.inputs(16320)
        d,m,r=c.scene(16320)
        env=c.w2.sim.environment(c.LIB)
        for h in [0,3]:
            a,z,*_=c.rollout(env,start,d,m[h],r,c.config(0,0))
            old=c.w2.params('period',d['speed'],c.w2.sim.environment(c.w2.LIB),len(r))
            b,v,*_=c.w2.invoke(old,d,start,m[h],r)
            self.assertEqual(a['ctrl_hash'],b['ctrl_hash'])
            self.assertTrue(np.array_equal(z[:,:49],v[:,:49]))
            self.assertEqual(a['steps'],b['steps'])
            self.assertEqual(a['slip_m'],b['slip_m'])
