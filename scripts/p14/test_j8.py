"""J8 numerical, isolation and native engineering checks. Parent 16320 is never scored."""
from . import j8 as g,j8_learn as learner,j8_plant as p
from .common import ROOT
from unittest import TestCase,mock
import numpy as np,tempfile
from pathlib import Path

class Contracts(TestCase):
    def test_registry(self):
        rows,_=g.load()
        self.assertEqual((len(rows),sum(t['positions'] for t in rows.values())),(488,29728))
        self.assertEqual(sum(bool(t['cost'][2])for t in rows.values()),60)
        prior=set()
        for k,t in rows.items():
            self.assertTrue(set(t['needs'])<=prior);prior.add(k)
        self.assertFalse(set(p.TRAIN)&set(p.VALID))
        for tag in g.PLANSETS:
            for flag in (True,False):
                cfg=p.configs(tag,flag)
                for a,b,why in p.pairs(tag,flag):
                    self.assertTrue(a in cfg and b in cfg)
                    if why=='return':
                        self.assertEqual(cfg[a][0][:-1],cfg[b][0][:-1])
                        self.assertEqual(cfg[a][1],cfg[b][1])
                    if why=='visible':
                        self.assertTrue(cfg[b][0][3] and not cfg[b][0][-1])
    def test_all_missions(self):
        for group in [p.TRAIN,p.VALID,p.BASELINE,p.TEST,p.LONG]:
            cells={}
            for i in group:
                d,w,r=p.mission(i,group==p.LONG)
                self.assertEqual(len(w),4)
                self.assertTrue(np.isfinite(r).all())
                cells.setdefault((d['route'],d['speed']),[]).append(i)
            self.assertEqual(len(cells),8)
            self.assertEqual(len(set(map(len,cells.values()))),1)
    def test_skip(self):
        rows,_=g.load();tasks={k:dict(stage='new') for k in rows}
        tasks[g.GATE]['stage']='done'
        with mock.patch.object(g.s,'get',return_value=dict(enabled=False)):g.before_admission(rows,tasks)
        self.assertEqual(sum(t['stage']=='not_selected' for t in tasks.values()),30)
        self.assertTrue(g.admit(rows[g.PACK],[],tasks,rows))
        tasks={k:dict(stage='new') for k in rows}
        tasks[g.GATE]['stage']='done'
        tasks[g.fits('fit')[0]]['stage']='error'
        with mock.patch.object(g.s,'get',return_value=dict(enabled=True)):
            g.before_admission(rows,tasks)
        self.assertEqual(tasks[g.PACK]['stage'],'blocked')
    def test_no_label_leakage(self):
        rng=np.random.default_rng(3);shape=(8,4,3,6);x=rng.normal(size=shape[:-1]+(199,))
        x[:,:,:,:100]=x[:,:,:1,:100]
        t=dict(X=x,U=rng.random(shape),Y=rng.random(shape+(6,10)),L=np.ones(shape[:-1],bool),
               keep=np.ones(shape,bool),risk=rng.random(shape),parents=np.arange(8))
        seed=learner.SEEDS[0];visible=learner.bt.inclusion(t['U'],seed,2)
        with tempfile.TemporaryDirectory(dir=ROOT/'work')as d:
            path=Path(d)
            def fit():
                learner.fit(path,t,'late',seed,device='cpu',steps=1,updates=2)
                with np.load(path/'actor.npz')as data:return dict(data)
            orig=fit()
            t['U'][~visible]=.88;t['Y'][~visible]=-3.
            for k,v in fit().items():np.testing.assert_array_equal(v,orig[k])
            t['U'][visible]=.28
            out=fit()
            self.assertFalse(np.array_equal(out['prediction'],orig['prediction']))
    def test_late_event(self):
        lifts=np.zeros((13,9));lifts[:,0]=np.arange(3,42,3);lifts[:,7:]=1;lifts[-1,7]=0
        y=learner.target_tail(lifts,1,np.zeros((45,16)),np.zeros((9,2)),np.zeros((9,3)),False,np.zeros(45))
        self.assertEqual(list(y[:,8]),[0,1,1])
        self.assertEqual(list(y[:,7]),[0,0,0])
    def test_pair_estimator_and_repeat(self):
        start=p.w2.sim.inputs(16320);d,w,r=p.mission(16320,True)
        a,arr,x,c,y=p.run(p.w2.sim.environment(p.LIB),start,d,w[2],r,{},('rule',2,-1,0,2),('blend','pair',13),True)
        self.assertGreater(a['n_decisions'],1)
        self.assertTrue(np.all(x[:,251]-x[:,248]==4))
        self.assertTrue(np.all(np.diff(x[:,248])>0))
        self.assertEqual(y.shape,(6,10))
        self.assertTrue(np.all(np.isfinite(c)))
        self.assertTrue(a['second_exposed'])
    def test_original_clock_equivalence(self):
        start=p.w2.sim.inputs(16320);d,w,r=p.mission(16320)
        a,arr,x,c,y=p.run(p.w2.sim.environment(p.LIB),start,d,w[1],r,{},p.NOMINAL,('blend','force',0))
        b,z,*_=p.q.run(p.w2.sim.environment(p.q.LIB),start,d,w[1],r,{},('blend','force_only',p.NOMINAL))
        self.assertEqual(a['ctrl_hash'],b['ctrl_hash'])
        np.testing.assert_array_equal(arr[0][:,:49],z[:,:49])
        self.assertEqual(a['qualified'],b['qualified'])
        self.assertEqual(a['utility'],b['utility'])
    def test_legal_new_packet(self):
        start=p.w2.sim.inputs(16320);d,w,r=p.mission(16320)
        env=p.w2.sim.environment(p.LIB)
        runs=[p.run(env,start,d,w[0],r,{},('fixed',j,0,0,0))for j in (0,2)]
        a,b=[v[0]for v in runs];t=a['event']
        self.assertEqual(a['before_probe'],b['before_probe'])
        self.assertEqual(b['consumed'],t+5)
        self.assertEqual(a['first_action'],0)
        self.assertTrue(np.array_equal(*[v[1][0][:t+1,:49] for v in runs]))
        self.assertTrue(np.array_equal(*[p.packet(v[1][1][t+1])for v in runs]))
        self.assertFalse(np.array_equal(*[v[2][0,100:196]for v in runs]))
