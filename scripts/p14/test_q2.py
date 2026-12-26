from . import q2,q_models as m
from .common import *
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest import TestCase
from itertools import combinations
import numpy as np
class Budget(TestCase):
    def test_identity(self):
        q2.await_inputs(q2.binding())
        rows,_=q2.load()
        self.assertEqual(len(rows),16)
        info,d=q2.matrix()
        self.assertEqual(d['X'].shape,(40,4,3,8,52))
        for seed in q2.CFG['seeds']:
            prev=np.zeros_like(d['U'],dtype=bool)
            for k in q2.CFG['budgets']:
                z=m.sampled(40,seed,k)
                self.assertTrue(np.all(z.sum(3)==k)and np.all(z[prev]))
                prev=z
                if k==2:
                    with np.load(q2.QW/q2.q.job(seed)/'predictions.npz')as f:
                        np.testing.assert_array_equal(z,f['sampled'])
    def test_exact(self):
        for k in (1,2,3,6):
            y=np.arange(6)/5;v=np.ones(6)*.2
            z=[]
            for i in combinations(range(6),k):
                b=np.zeros(6);b[list(i)]=1;z.append(m.adjusted(v,y,b))
            np.testing.assert_allclose(np.mean(z,axis=0),y,atol=1.e-8)
    def test_actors(self):
        n=15;rng=np.random.default_rng(6271)
        x=rng.normal(size=(n,4,3,8,52)).astype('f4');x[:,:,:,:4]=x[:,:1,:1,:4]
        y=rng.normal(size=(n,4,3,6,3,8)).astype('f4');u=rng.random((n,4,3,6))
        r=m.train(x,y,u,np.arange(n)%5,611,'cpu',4,4,budget=6)
        for k in ['constant_dr','direct_dr','first_dr','multi_dr']:
            self.assertEqual(r['methods'][k]['pre'],r['methods']['ips']['pre'])
            self.assertEqual(r['methods'][k]['forced_post'],r['methods']['ips']['forced_post'])
