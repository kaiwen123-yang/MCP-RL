import unittest
import numpy as np
from . import n,n_sense

class TestInputs(unittest.TestCase):
    def test_causal(self):
        x=np.zeros((32,37));x[:,3]=1
        q=np.ones((32,12));f=np.arange(128).reshape(32,4)
        def run():return n_sense.sample(x,q,f,n.PROTO["lags_ticks"])
        X,y=run()
        self.assertEqual(X.shape,(32,168))
        self.assertEqual(y.shape,(32,8))
        q[12:]=88;x[13:]=17;f[:]=123
        X1,y1=run()
        np.testing.assert_array_equal(X[:13],X1[:13])
        self.assertGreater(np.linalg.norm(y-y1),0)
        x[:,0:3]+=33;x[:,19:22]+=55
        Y,_=run()
        np.testing.assert_array_equal(Y,X1)
        self.assertTrue(np.all(X[0,30:42]==0))
    def test_graph(self):
        rows,_=n.load()
        seen=set()
        for k,v in rows.items():
            self.assertTrue(set(v['needs'])<=seen)
            seen.add(k)
        self.assertEqual(len(rows),91)
        self.assertEqual(sum(t['positions']for t in rows.values()),720)
        self.assertEqual(len(n.trials("long",None)),2)
        self.assertEqual(len(n.trials("long","lower")),4)
        self.assertEqual(len(n.trials("short",None)),39)
        self.assertFalse(n.gate([])["selected"])
        self.assertEqual(n.binding()['binary'],n.read(n.OLD)['binary'])
    def test_gate_changes(self):
        z=[]
        for i in range(16):
            for arm,b,t,_ in n.trials('short',None):
                r=dict(arm=arm,speed=[.2,.5,.9,1.2][b],parent=i,stop=None,success=True,
                    projection_Nms=1. if arm=="M" else .8 if arm=="both"else .95,
                    projection_fraction=.03,slip_m=.1,work_J=120.,rmse=.024,
                    attainment=1.,peak_clearance_m=.02,min_height=.28,yaw_rmse=.01)
                z.append(r)
        self.assertEqual(n.gate(z)['selected'],'both')
        for r in z:
            if r['arm']=='both':r['work_J']=144.
        self.assertIsNone(n.gate(z)['selected'])
    def test_zero_difference(self):
        from . import m_speed as s
        path=n.FRESH/'P04-dev-PX14M-control-fresh-16320'
        with np.load(path/'integration.npz')as z:q0,state=z['q0'],z['state']
        with np.load(path/'run-v2t0/rollout.npz')as z:u=z['command'][:120]
        a,L,_=s.episode(s.plant(),q0,n.config('M'),.9,0,-1,120,state)
        np.testing.assert_array_equal(L[:,37:49],u)
        self.assertEqual(a['steps'],1200)
    def test_recovery(self):
        from . import n2
        original,_=n.load();repair,_=n2.load()
        self.assertEqual(len(repair),2)
        self.assertFalse(set(repair)&set(original))
        self.assertEqual(sum(x['positions']for x in repair.values()),0)
        self.assertEqual(repair[n2.END]['needs'],[n2.FIT])
        n2.await_inputs(n2.binding())
