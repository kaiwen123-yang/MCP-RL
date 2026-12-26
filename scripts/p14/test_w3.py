from . import w3,w3_data as d,w2,s3_fit as fit
import numpy as np,itertools,unittest,tempfile,json
from pathlib import Path
class Training(unittest.TestCase):
    def test_protocol(self):
        r=w3.load()[0];w3.await_inputs(w3.binding())
        self.assertEqual(len(r),203)
        self.assertEqual(sum(z['positions'] for z in r.values()),3296)
        self.assertEqual(sum(bool(z['cost'][2])for z in r.values()),9)
        for i in w3.TEST:
            self.assertEqual(set(d.clock(i,j)for j in range(12)),{'clean','fifo','bias','decimate'})
    def test_distributions(self):
        grids={q:[] for q in ('grouped','shuffle')}
        for i,j in itertools.product(w3.TRAIN,range(8)):
            case=d.task(i,j)
            for k in grids:
                a=case[k];mu=a['cond'][0];profile=a['profile'].copy()
                self.assertTrue(0<mu+profile[1]<=1.2);profile[1]=round(profile[1]/mu,12)
                grids[k].append(a['cond']+profile)
        A,B=map(np.array,grids.values())
        self.assertTrue(np.array_equal(np.sort(A,axis=0),np.sort(B,axis=0)))
        self.assertGreater(np.max(np.abs(A-B)),1.)
        idx=A[:,2]>0
        self.assertEqual(idx.sum(),192)
        self.assertTrue(np.array_equal(idx,B[:,2]>0))
    def test_measure(self):
        # Engineering episode 16320 only, never one of the new train/diagnostic/delivery states.
        initial=w2.sim.inputs(16320);env=w2.sim.environment(w2.LIB)
        heads={'replica':list(w2.j2.params()['obs'][20:].reshape(3,-1))}
        with tempfile.TemporaryDirectory(dir=w2.W)as t:
            out=Path(t)
            for j in (0,1,2,3,11):
                m=d.task(w3.TEST.start,j)['delivery']
                a,_=d.trial(env,16320,j,initial,'engineering',m,'replica',heads,out)
                json.dumps(a,allow_nan=False)
                self.assertLess(a['online_error'],1.e-3)
                self.assertEqual(a['unverified_lifts'],a['released_unloaded'])
            X=np.zeros((801,48));Y=np.zeros((801,2))
            x,y,u=d.compress(X,Y)
            self.assertEqual((x.shape,y.shape,u),((1024,48),(1024,2),801))
    def test_fit(self):
        rng=np.random.default_rng(241)
        def pair(p):
            x=rng.normal(0,12,size=(3000,48)).astype('f4');x[:,:4]+=36
            y=(x[:,:2]>30).astype('f4')
            return x,y,dict(parents=[p],ticks=len(x))
        with tempfile.TemporaryDirectory(dir=w2.W)as t:
            v=fit.fit(Path(t),70,device='cpu',train=pair(11),valid=pair(12),updates=2)
            self.assertEqual(v['updates'],2)
            self.assertTrue(np.isfinite(fit.parameters(Path(t)/'model.npz',3)).all())
