"""R9 contracts, no motion launch or holdout access."""
import unittest, tempfile, json
from pathlib import Path
from unittest.mock import patch
from collections import Counter
import numpy as np
from . import r9 as p, r9_motion as m, r9_learn as a
from .common import read,sha,ROOT
from .q8_learn import bt

class Contracts(unittest.TestCase):
    def test_dag(self):
        p.await_inputs({})
        rows,stamp=p.load();past=set()
        self.assertEqual((len(rows),sum(r['positions'] for r in rows.values())),(890,43600))
        for k,r in rows.items():
            self.assertTrue(k.startswith(p.PREFIX))
            self.assertTrue(set(r['needs'])<=past)
            past.add(k)
        cfg=read(p.REG);self.assertIsNone(cfg['deadline'])
        self.assertFalse(cfg['wall_deadline_enabled'] or cfg['kill_on_conversation_end'])
        self.assertEqual(len(p.fits()),30)
        self.assertEqual(len(p.TRIAL),24)
        self.assertEqual(len({i for g in m.BLOCKS.values() for i in g}),560)
        for i in m.BLOCKS['joint']:
            for c in m.cells('joint'):
                self.assertIn(p.CHECK,rows[p.key(i,c)]['needs'])
    def test_conditional(self):
        rows,_=p.load()
        tasks={k:dict(stage='new') for k in rows}
        tasks[p.PILOT]['stage']='done'
        with patch.object(p,'get',return_value={'enabled':False}):
            p.before_admission(rows,tasks)
            self.assertEqual(sum(t['stage']=='not_selected'for t in tasks.values()),104)
            self.assertTrue(p.admit(rows[p.GATE],[],tasks,rows))
            self.assertFalse(p.admit(rows[p.FREEZE],[],tasks,rows))
            tasks[p.GATE]['stage']='done'
            p.before_admission(rows,tasks)
            self.assertTrue(p.admit(rows[p.FREEZE],[],tasks,rows))
            self.assertEqual(sum(t['stage']=='not_selected'for t in tasks.values()),134)
    def test_failed_prerequisite(self):
        rows,_=p.load()
        tasks={k:dict(stage='new') for k in rows}
        tasks[p.PILOT]['stage']='done'
        tasks[p.key(p.EXPAND[0])]['stage']='error'
        with patch.object(p,'get',return_value={'enabled':True}):p.before_admission(rows,tasks)
        self.assertEqual(tasks[p.GATE]['stage'],'blocked')
    def test_support_clock(self):
        for tag in ['mirror','clock','joint','rescue']:
            for i in m.BLOCKS[tag]:
                z=[m.mission(i,True,c)for c in (range(2) if tag=="joint"else m.cells(tag))]
                self.assertEqual({r[0]['bend']for r in z},{-1,1})
                self.assertEqual(len({str((d['frac'],d['layout'],w))for d,w,r in z}),1)
                for _,_,r in z:np.testing.assert_array_equal(r[:,0],z[0][2][:,0])
                np.testing.assert_array_equal(z[0][2][:,1:],-z[-1][2][:,1:])
        self.assertEqual(Counter(m.mission(i)[0]['route']for i in m.TRAIN)[1],80)
        self.assertEqual(len(m.design('joint')),17)
        self.assertEqual(len(m.design('joint',False)),10)
        self.assertEqual(len(m.design('rescue')),11)
    def test_legacy(self):
        old=m.q.design('long',True)
        for name in ('P8_later','rule','Q8','no_handover','DN_base'):
            rule,s=m.design('joint')[name]
            self.assertEqual((rule,s[:-2]),old[name])
            self.assertEqual(s[-2:],(0,0))
        for j in [0,1,2]:
            x=m.design('probe')
            self.assertEqual(x[f'packet_{j}_1'][0][3:],(1,0))
            self.assertEqual(x[f'fixed_{j}'][0][2],0)
    def test_symmetry(self):
        env=m.w2.sim.environment(m.LIB)
        original=env[0].dof_frictionloss.copy()
        for k in ['friction','mirrored','symmetric']:
            t=m.dynamics(m.w2.sim.environment(m.LIB),k)[0]
            f=t.dof_frictionloss[6:].reshape(4,3)
            if k=='symmetric':np.testing.assert_array_equal(f,f[[1,0,3,2]])
            else:np.testing.assert_array_equal(f,original[6:].reshape(4,3)[[1,0,3,2]])
        np.testing.assert_array_equal(original,env[0].dof_frictionloss)
    def test_controls(self):
        for i in m.BLOCKS['probe']:
            d,w,r=m.mission(i,False)
            self.assertEqual(w[0]['name'],'nominal')
            self.assertEqual(d['delay']>4,d['family']==3)
            self.assertEqual(len(w),2)
        self.assertEqual(Counter(m.mission(i)[0]['speed']for i in m.BLOCKS['retain']),{.5:16,.9:128,1.2:16})
    def test_masked(self):
        rng=np.random.default_rng(71)
        t=dict(X=rng.normal(size=(8,4,3,199)),U=rng.random((8,4,3,6)),
            keep=np.ones((8,4,3,6),bool),L=np.ones((8,4,3),bool),q_valid=np.ones((8,4),bool))
        t['X'][:,:,1:,:100]=t['X'][:,:,:1,:100];t['X'][...,99]=1
        pick=bt.inclusion(t['U'],75,2)
        forecasts=[dict(selection=pick,prediction=rng.random(t['U'].shape),folds=np.arange(8)%4) for _ in range(2)]
        t['q_valid'][1,3]=False
        first=a.permissions(t,[forecasts])[0]
        t['X'][...,100:]+=100;t['U'][~pick]+=10;t['U'][1,3]+=500
        other=a.permissions(t,[forecasts])[0]
        for k in first:np.testing.assert_array_equal(first[k],other[k])
        self.assertEqual(first['value_rnet'].shape,(503,))
    def test_inputs(self):
        p.verify(p.binding())
        self.assertEqual(p.bootstrap()['policy'],p.CFG['policy'])
        self.assertTrue(all(len(v)==2 for v in p.CFG['blocks'].values()))
if __name__=='__main__':unittest.main()
