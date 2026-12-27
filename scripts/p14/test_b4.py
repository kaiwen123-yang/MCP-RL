from . import b4 as m, b4_table as data, b4_eval as ev
from pathlib import Path
import numpy as np,unittest,tempfile,json,itertools


def fixture(n,offset):
    rng=np.random.default_rng(88+offset)
    x=rng.normal(size=(n,4,3,199))
    x[...,:100]=x[:,:,0:1,:100].copy()
    return dict(X=x,U=rng.random((n,4,3,6)),Y=rng.normal(size=(n,4,3,6,3,10)),parents=np.arange(offset,n+offset),
                V=rng.random((n,4,3,6,8)),R=rng.random((n,4,3,6,10)),L=np.ones((n,4,3),bool))


class EventPolicy(unittest.TestCase):
    def test_registration(self):
        self.assertEqual(len(m.load()[0]),23)
        m.await_inputs(m.binding())
        self.assertEqual(len(m.prior(m.j4.TRAIN)),480)
        self.assertEqual(len(m.prior(m.j4.VAL)),160)

    def test_design_identity(self):
        u=np.array([0.,.8,0.,.3,.7,1.]);q=np.linspace(.2,.8,6)
        for k in [1,2,4,6]:
            vals=[]
            for indices in itertools.combinations(range(6),k):
                a=np.zeros(6,bool);a[list(indices)]=True
                vals.append(data.adjusted(q,u,a))
            self.assertTrue(np.allclose(np.mean(vals,axis=0),u))

    def test_no_credit_from_void(self):
        t=fixture(8,0)
        t['L'][:]=False
        p=np.ones((8,4,3));v=np.ones((8,4,3,6));v[...,3]=4
        for mode in (0,1,2):
            _,b,_=ev.decisions(t,p,v,mode)
            self.assertTrue(np.all(b==0))
        t['L'][:]=True;t['V'][...,6]=0.
        self.assertTrue(np.all(data.recover(v,t['V'],1)==0))

    def test_train_eval_and_mask(self):
        from . import b4_learn as learn
        a=fixture(12,0);b=fixture(4,22)
        with tempfile.TemporaryDirectory(dir=m.ROOT/'work')as td:
            p=Path(td)
            def run():
                result=learn.train(p,a,2,51,device='cpu',steps=2,updates=4)
                info=ev.assess(a,b,p,p,result)
                ref=ev.paired([info,info])
                json.dumps([result,info,ref],allow_nan=False)
                self.assertEqual(info['rows']['multi']['n'],16)
                with np.load(p/'actor.npz')as z:return {k:z[k] for k in z.files}
            one=run()
            self.assertEqual(one['post_multi'].shape,(m.j4.sim.STRIDE,))
            a['U'][~one['selection']]=12.
            a['Y'][~one['selection']]=6.
            b['U'][:]=.2;b['Y'][:]=0.
            two=run()
            self.assertTrue(all(np.array_equal(one[k],two[k])for k in one))
