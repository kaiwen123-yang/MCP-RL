from . import b2,b2_models as m
from .common import *
from pathlib import Path
import unittest,numpy as np
from tempfile import TemporaryDirectory
from unittest.mock import patch
class EventUpdates(unittest.TestCase):
    def test_permission(self):
        b2.await_inputs(b2.binding())
        rows,_=b2.load()
        self.assertEqual(len(rows),7)
        tasks={k:dict(stage='new')for k in rows};tasks[b2.GATE]['stage']='done'
        with patch.object(b2.s,'get',return_value={'train':False}):
            b2.before_admission(rows,tasks)
            self.assertTrue(b2.admit(rows[b2.END],[],tasks,rows))
        self.assertEqual(sum(d['stage']=='not_selected' for d in tasks.values()),5)
        self.assertFalse(b2.summarize(dict(train=False,reason='declined'),[])['eligible'])
    def test_expectation(self):
        mask=np.array([[True,False]])
        U=np.array([[.32,.97]]);y=np.array([[.13,.88]])
        a=m.corrections(mask,U,y,np.array([True]))
        b=m.corrections(~mask,U,y,np.array([True]))
        np.testing.assert_allclose((a+b)/2,U)
        np.testing.assert_allclose(m.corrections(mask,U,y,np.array([False])),[[.32,.32]])
    def test_shapes_and_future(self):
        rng=np.random.default_rng(26)
        dims=(6,4,3,3,2)
        X=np.empty((*dims,3,198),'f4')
        X[...,0,:]=rng.standard_normal((6,1,1,1,1,198))
        X[...,1,:]=rng.standard_normal((6,4,3,1,1,198))
        X[...,2,:]=rng.standard_normal((6,4,3,3,1,198))
        X[...,197]=1.
        U=rng.uniform(size=dims)
        Y=rng.standard_normal((*dims,3,8)).astype('f4')
        with TemporaryDirectory(dir=b2.W)as work:
            r=m.train(Path(work),X,Y,U,np.arange(6),262651,2,3,device='cpu')
            self.assertEqual(r['observed']*2,U.size);self.assertEqual(r['possible'],U.size)
            self.assertEqual(len(r['policy']),3)
            self.assertEqual(len(r['crossfit']['multi']['normalized_transition_mse']),3)
            json.dumps(r,allow_nan=False)
        X[0,0,0,1,0,1,2]+=1.
        with self.assertRaises(ValueError):m.states(X)
