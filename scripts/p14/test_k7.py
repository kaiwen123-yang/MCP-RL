from . import k7 as m,k7_replay as r
from .test_k5 import packets
import ctypes as ct, numpy as np, unittest


class Agreement(unittest.TestCase):
    def test_registry(self):
        m.await_inputs(m.binding())
        a,_=m.load()
        self.assertEqual((len(a),sum(r['positions']for r in a.values())),(10,0))
        self.assertEqual(len(list(r.variants(True))),17)
        self.assertEqual(len(list(r.variants(False))),4)

    def test_exact_agreement(self):
        select=ct.CDLL(str(r.LIB)).k7_select
        select.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_void_p]
        select.restype=None
        rng=np.random.default_rng(1452)
        x=rng.normal(size=(300,4,3))*.1;w=rng.random((300,4))
        w[:15]=0.;w[:7,1]=1.
        x[15:18]=0.;w[15:18]=1.
        for kind in range(7):
            got=np.empty((300,6))
            for a,b,c in zip(x,w,got):
                select(b.ctypes.data,a.ctypes.data,kind,c.ctypes.data)
            np.testing.assert_allclose(got,r.solve(x,w,kind),rtol=1.e-9,atol=1.e-12)
            if kind in [3,4,6]:
                self.assertFalse(np.any(got[:15,3]))
                self.assertTrue(np.all(got[15:18,3]==1.))
                self.assertTrue(np.all(got[15:18,4:]==[0.,1.]))

    def test_common_slide_is_unobservable(self):
        x=np.array([[[.7,0.,0.]]*4]);w=np.array([[1.,1.,0.,0.]])
        free=r.solve(x,w,3)[0]
        stuck=r.solve(x*0.,w,3)[0]
        self.assertEqual(free[3],stuck[3])
        self.assertAlmostEqual(free[0]-stuck[0],.7)
        x[0,0,0]=0.
        self.assertLess(r.solve(x,w,3)[0,3],.001)

    def test_prefix_and_old_readout(self):
        x=packets(1600);x[300:380,45]+=8.
        y=x.copy();y[900:,25:36]-=1.
        for _,base,rule in r.variants(True):
            a,z=r.apply(x,base,rule);b,_=r.apply(y,base,rule)
            np.testing.assert_array_equal(a[:900],b[:900])
            self.assertLessEqual(abs(z[:,9:12]).max(),.045*.14+1.e-10)
            if rule==0:np.testing.assert_array_equal(a,r.k.estimate(x,base))

    def test_recovery(self):
        # Stationary target, an injected IMU transient only. No motion is simulated.
        x=packets(1600);x[200:240,45]+=14.
        a,z=r.apply(x,1,0);b,q=r.apply(x,1,3)
        self.assertGreater(abs(a[-1,2]),.5)
        self.assertLess(abs(b[-1,2]),.01)
        self.assertGreater(float(q[:,14].max()),.9)
        np.testing.assert_array_equal(a[:,3:7],b[:,3:7])
        np.testing.assert_array_equal(a[:,8:11],b[:,8:11])

    def test_bound(self):
        gen=np.random.default_rng(567)
        for _ in range(300):
            old,new=gen.uniform(0.,1.,2);prior=gen.uniform(-5.,5.)
            gain=.045;limit=.14;band=.023
            z,k=gen.uniform(-band,band,2)
            after=prior+gain*(old*np.clip(z-prior,-limit,limit)+max(0.,new-old)*np.clip(k-prior,-limit,limit))
            self.assertLessEqual(abs(after),max(band+limit,abs(prior)-gain*limit*new)+1.e-12)

    def test_pairing(self):
        bag=[]
        for i in m.IDS:
            point=m.prior.external(i)
            metrics=[]
            for row in point['metrics']:
                if row['method']!='right':continue
                names=r.variants(row['phase_ns']==0 and row['case']=='as_recorded')
                metrics.extend(dict(row,method=name)for name,_,_ in names)
            bag.append(dict(trial=i,metrics=metrics,crc32=point['crc32'],added='synthetic',base_sha=point['windows']))
        combos=m.combine(bag)
        self.assertTrue(all(row['records']==(8 if row['ticks']==100 else 7) for row in combos['groups']))
        self.assertTrue(all(row['mean']==0. for row in combos['contrasts'] if row['reference']=='right'))
        bag[-1]['metrics'][0]['valid']+=1
        with self.assertRaises(ValueError):m.combine(bag)
