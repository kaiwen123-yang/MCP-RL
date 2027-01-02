"""Executable T9 protocol checks. No job issuance, simulator stepping or holdout reads."""
import unittest
from unittest.mock import patch
import numpy as np
from collections import Counter
from . import t9 as p,t9_motion as m,t9_learn as a,t9_events as flow
from .common import read

class Contracts(unittest.TestCase):
    def test_graph(self):
        r,_=p.load();self.assertEqual((len(r),sum(v['positions']for v in r.values())),(946,64528))
        prev=set()
        for k,v in r.items():
            self.assertTrue(k.startswith(p.PREFIX))
            self.assertTrue(set(v['needs'])<=prev);prev.add(k)
            self.assertIsInstance(p.priority(v),tuple)
        cfg=read(p.REG)
        self.assertIsNone(cfg['deadline'])
        self.assertFalse(cfg['wall_deadline_enabled']or cfg['kill_on_conversation_end'])
        self.assertEqual(set(i for b in m.BLOCKS.values()for i in b),set(range(19120,19904)))
        self.assertEqual(len(r[p.PREDICTIONS]['needs']),12)
        self.assertEqual(len(p.fits()),30);self.assertEqual(len(p.updates()),6)
        for i in m.members('info'):
            self.assertEqual(r[p.key(i,'info')]['needs'],[p.CHECK,p.key(i)])
        for t in m.MAIN:
            for i in m.members(t):self.assertEqual(r[p.key(i)]['needs'],[p.EVENT])
        self.assertEqual(len([k for k in r if k.startswith(p.PREFIX+'control-')]),880)

    def test_dependent_launch(self):
        r,_=p.load();jobs={k:dict(stage='new')for k in r}
        with patch.object(p,'get',return_value={'enabled':False}):
            for src,dst,count in [(p.PILOT,p.GATE,104),(p.GATE,p.FREEZE,134),(p.TRANS,p.EVENT,140)]:
                self.assertFalse(p.admit(r[dst],[],jobs,r))
                jobs[src]['stage']='done';p.before_admission(r,jobs)
                self.assertEqual(sum(v['stage']=='not_selected'for v in jobs.values()),count)
                self.assertTrue(p.admit(r[dst],[],jobs,r))
        self.assertNotIn('T9_event',m.design('joint',True,False))
        self.assertNotIn('T9_BA_guard',m.design('joint',False,False))
        self.assertEqual(len(m.design('joint',True,True)),18)

    def test_block(self):
        r,_=p.load();tasks={k:dict(stage='new')for k in r};tasks[p.TRANS]['stage']='done'
        tasks[p.updates()[2]]['stage']='error'
        with patch.object(p,'get',return_value={'enabled':True}):p.before_admission(r,tasks)
        self.assertEqual(tasks[p.EVENT]['stage'],'blocked')

    def test_timing_and_balance(self):
        for role in ('mirror','clock','traction','joint'):
            for i in m.members(role)[::7]:
                cells=range(2 if role=='joint' else 4)
                xs=[m.mission(i,True,c)for c in cells]
                self.assertEqual({d['bend']for d,b,r in xs},{-1,1})
                self.assertEqual(len({str((b,d['frac'],d['layout'])) for d,b,r in xs}),1)
                np.testing.assert_array_equal(xs[0][2][:,1:],-xs[-1][2][:,1:])
                if role=='traction':self.assertEqual([d['strip_mu']for d,b,r in xs],[.5,.15,.5,.15])
        self.assertEqual(Counter(m.mission(i)[0]['speed'] for i in m.members('retain')),{.5:16,.9:128,1.2:16})
        self.assertEqual(Counter(m.mission(i,False)[0]['family'] for i in m.members('probe')),{i:24 for i in range(4)})
        self.assertEqual({(d,h)for d,c,h in m.worlds('mirror')},{(d,h)for d in m.DYN for h in (0,3)})

    def test_shared_policy(self):
        a=m.design('info',True)
        for j in range(3):
            v=a[f'packet_{j}_0'];b=a[f'packet_{j}_1']
            self.assertEqual(v[0][:3],b[0][:3])
            self.assertEqual((v[0][3:],b[0][3:]),((0,0),(1,0)))
            self.assertEqual(v[1],b[1])
        for mode in ('guard','open'):
            s=m.design('joint')['T9_BA_'+mode]
            self.assertEqual(s[0][-1],2 if mode=='guard'else 1)
        self.assertEqual(m.design('joint')['T9_BA_guard'][1],m.design('joint')['T9_BA_open'][1])

    def test_inclusion(self):
        u=np.arange(6.)[None,:];pred=np.arange(6.)[None,:]/2
        draws=[]
        for i in range(1,6):
            for j in range(i+1,6):
                selected=np.zeros_like(u,dtype=bool);selected[0,[0,i,j]]=True
                draws.append(a.adjusted(pred,u,selected))
                np.testing.assert_array_equal(draws[-1],a.adjusted(pred,np.where(selected,u,99),selected))
        np.testing.assert_allclose(np.mean(draws,axis=0),u)
        self.assertTrue(a.inclusion(np.ones((3,4,3,6)),42,2)[...,0].all())

    def test_event_returns(self):
        d=dict(reward=np.array([1.,3.,-1.]),terminal=[False,True,True],dt=[2.,1.,1.],
               t=[0,1000,0],u=[1000,1500,500],parent=[1,1,2],field=[0,0,0])
        np.testing.assert_allclose(flow.returns(d),[1.+np.exp(-.7)*3.,3.,-1.])
        d['terminal'][1]=False
        with self.assertRaises(ValueError):flow.returns(d)

    def test_forecast_causal_prefix(self):
        import tempfile
        from pathlib import Path
        from .t9_predict import sample
        rng=np.random.default_rng(19201)
        z=dict(stride=5,estimate=rng.normal(size=(120,12)),command=rng.normal(size=(120,12)),
               state=rng.normal(size=(24,37)),loads=rng.normal(size=(120,4)),checks=rng.normal(size=(120,16)))
        with tempfile.TemporaryDirectory(dir=p.ROOT/'work')as dst:
            file=Path(dst)/'x.npz'
            np.savez(file,**z);a=sample(file,18704,0)
            for key in ('estimate','command'):z[key][19:]+=10
            z['loads']+=200;z['state']+=100;z['checks']+=100
            np.savez(file,**z);b=sample(file,18704,0)
            self.assertTrue(np.array_equal(a['x'][0],b['x'][0]))
            self.assertFalse(np.array_equal(a['y'][0],b['y'][0]))
    def test_dispatch(self):
        script=(p.ROOT/'scripts/p14/launch.sh').read_text()
        self.assertIn('r9|t9)',script);self.assertIn('"$1" == t9 ]]',script)
        self.assertEqual((p.ROOT/'scripts/p14/queue.py').read_text().count("'t9'"),2)
        self.assertTrue('t9' in (p.ROOT/'scripts/p14/s6_publication.py').read_text())
    def test_resources(self):
        rows,_=p.load()
        active=[rows[k]for k in p.fits()[:3]]
        self.assertFalse(p.admit(active[0],active,{},rows))
        self.assertTrue(p.admit(rows[p.SOURCE],active,{},rows))
        self.assertFalse(p.admit(rows[p.SOURCE],[rows[p.SOURCE]]*15,{},rows))
    def test_source(self):
        p.verify(p.binding())
        self.assertGreaterEqual(len(p.bootstrap()['states']),2192)

if __name__=='__main__':unittest.main()
