"""Technical checks with synthetic returns; no P3 outcome is used for model selection."""
import unittest,numpy as np
from . import q,q_models as m
from pathlib import Path
from tempfile import TemporaryDirectory
class Causal(unittest.TestCase):
    def artificial(self,n=15):
        rng=np.random.default_rng(3601)
        x=rng.normal(size=(n,4,3,8,52)).astype('f4')
        x[:,:,:,:4]=x[:,:1,:1,:4]
        y=rng.normal(size=(n,4,3,6,3,8)).astype('f4')
        u=rng.uniform(size=(n,4,3,6))
        u[u<.4]=0
        return x,y,u,np.arange(n)%5
    def test_conditional(self):
        rows,_=q.load()
        self.assertEqual(sum(r['positions']for r in rows.values()),0)
        self.assertEqual(len(rows),7)
        q.await_inputs(q.binding())
        a={k:{'stage':'new'}for k in rows}
        a[q.GATE].update(stage='done',assets=[1])
        from unittest.mock import patch
        with patch.object(q,'local',return_value={'train':False}):
            q.before_admission(rows,a)
            self.assertEqual(sum(s['stage']=='not_selected'for s in a.values()),5)
            self.assertTrue(q.admit(rows[q.END],[],a,rows))
    def test_uniform_inclusion(self):
        from itertools import combinations
        x,y,u,f=self.artificial()
        g=np.ones_like(u)*.37
        z=0
        for it in combinations(range(6),2):
            v=np.zeros(6);v[list(it)]=1
            z+=m.adjusted(g,u,v)
        np.testing.assert_allclose(z/15,u,atol=1e-12)
        self.assertTrue((m.sampled(15,111).sum(-1)==2).all())
    def test_leakage(self):
        x,y,u,f=self.artificial()
        mask=m.sampled(len(f),314)
        out=m.train(x,y,u,f,314,'cpu',3,4)
        kept=f==0
        u2=u.copy();y2=y.copy()
        u2[kept]=1.-u2[kept];y2[kept]+=3.
        u2[~mask]=.77;y2[~mask]=.42
        h=m.train(x,y2,u2,f,314,'cpu',3,4)
        for key,v in out['methods'].items():
            for label in ('pre','post','forced_post'):
                np.testing.assert_array_equal(np.array(v[label])[kept],np.array(h['methods'][key][label])[kept])
        x[0,0,0,0,0]+=2
        with self.assertRaises(ValueError):m.inputs(x)
    def test_pipeline(self):
        x,y,u,f=self.artificial(40)
        with TemporaryDirectory(dir=q.W)as tmp:
            out=m.train(x,y,u,f,2601,'cpu',4,4,Path(tmp))
            self.assertEqual(out['observed'],960)
            self.assertEqual(out['total'],2880)
            quality=np.zeros(u.shape+(7,));quality[...,1]=u>0
            z=q.summarize([out],{'parents':list(range(len(f)))},{'quality':quality,'U':u})
            import json
            json.dumps(z,allow_nan=False)
            json.dumps(out,allow_nan=False)
            self.assertEqual(len(z['interaction']),2)
            self.assertLessEqual(z['models']['multi_dr']['success'],1.)
            for path in Path(tmp).glob("*.npz"):
                with np.load(path)as doc:self.assertGreater(len(doc.files),1)
