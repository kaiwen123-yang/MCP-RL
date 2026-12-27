from . import e4 as m,e4_data as d
import numpy as np,unittest,json,tempfile
from pathlib import Path


class Observer(unittest.TestCase):
    def test_budget(self):
        rows,h=m.load()
        self.assertEqual(len(rows),118)
        self.assertEqual(len(m.CASES),21)
        self.assertEqual(sum(t['positions']for t in rows.values()),0)
        m.await_inputs(m.binding())
        self.assertEqual(d.WIDTH,168)

    def test_causality(self):
        rng=np.random.default_rng(11)
        a=rng.normal(size=(60,12));b=rng.normal(size=(60,16))
        t=np.array([0,10,19,35,45])
        v=d.feature(a,b,np.ones(5),t)
        a[36:]+=51;b[36:]-=62
        y=d.feature(a,b,np.ones(5),t)
        self.assertTrue(np.array_equal(v[:4],y[:4]))
        self.assertFalse(np.array_equal(v[4],y[4]))
        self.assertTrue(np.array_equal(v[0,:24],v[0,-24:]))
        self.assertEqual(v.shape,(5,d.WIDTH))

    def test_censored(self):
        a=np.zeros((50,12));state=np.zeros((10,37));load=np.ones((50,4))*58
        checks=np.zeros((50,16));checks[:,5]=.001
        y,b=d.labels(a,state,load,checks,np.arange(0,50,5))
        self.assertEqual(b[:,11].sum(),3)
        self.assertAlmostEqual(y[0,11],np.log(9),5)
        self.assertTrue((y[1:,12:]==1).all())
        self.assertEqual(b[:,7].sum(),9)

    def test_path(self):
        with tempfile.TemporaryDirectory(dir=m.ROOT/'work') as td:
            p=Path(td)
            def source(i):
                t=p/str(i);t.mkdir()
                return [(t/'samples.npz',d.extract(i,t))]
            tr=source(15812)
            test=source(15872)
            a=d.tensors(tr,'history')
            self.assertEqual(len(d.tensors(tr,'rigid')[-1]),8)
            self.assertEqual(len(d.tensors(tr,'shuffle')[-1]),8)
            self.assertEqual(len(d.tensors(tr,'grouped')[-1]),8)
            self.assertEqual(len(a[-1]),24)
            val=d.tensors(test,'history')
            for mode in ('instant','forecast'):
                r=m.fit.learn(p,mode,11,a,[('transfer',val)],device='cpu',steps=4,batch=128)
                self.assertEqual(len(r['reports']),24)
                self.assertLess(r['export_error'],1e-4)
                json.dumps(r,allow_nan=False)
