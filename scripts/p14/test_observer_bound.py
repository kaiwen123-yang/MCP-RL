from . import observer_bound as m
import unittest,numpy as np


class Certificate(unittest.TestCase):
    def test_whole_family(self):
        rng=np.random.default_rng(12)
        for _ in range(200):
            predicted=m0=rng.normal()
            n=64;delta=rng.normal(size=n)*.005
            z=rng.normal(size=(n,4));cap=rng.random((n,4))
            path=[]
            for j,inc in enumerate(delta):
                predicted+=inc
                u=cap[j]*rng.random(4)/(1.+((predicted-z[j])/m.SCALE)**4+rng.exponential(size=4))
                x=np.average(z[j],weights=u)
                a=min(1.,u.sum()/m.KNEE)
                predicted+=a*m.G*np.clip(x-predicted,-m.CAP,m.CAP)
                path.append(predicted)
            lo=m.lower(m0,delta,z,cap)
            loose=m.lower(m0,delta,z)
            self.assertTrue((np.array(path)>=lo[1:]-1.e-10).all()and (lo>=loose-1.e-10).all())

    def test_constant(self):
        d=m.H*.10
        crit=4*m.G*m.CAP/(m.KNEE*(1.+(.5/m.SCALE)**4))
        self.assertGreater(d,crit)
        b=m.lower(.5,np.full(800,d),np.zeros((800,4)))
        self.assertGreaterEqual(float(np.diff(b).min()),d-crit-1.e-13)
        local=(1.-m.G)*d/m.G
        self.assertAlmostEqual((local+d)*(1-m.G),local)
        self.assertLess(local+d,m.CAP)
        self.assertGreater(2./(1.+((local+d)/m.SCALE)**4),.9)

    def test_no_loading(self):
        d=np.array([1.,-.25,-.75])
        result=m.lower(.2,d,np.zeros((3,4)),np.zeros((3,4)))
        np.testing.assert_allclose(result,[.2,1.2,.95,.2])
        with self.assertRaises(ValueError):m.lower(.2,d,np.zeros((3,3)))

    def test_recurrence(self):
        y=np.zeros((80,48))
        y[0,7]=1.
        y[:,35:47:3]=-.10
        y[:,37:47:3]=70.
        y[1:,10]=.1
        p=np.zeros(3)
        for t in range(1,len(y)):
            p[2]+=.0002
            rate=0. if t==1 else 1.
            p[2]*=1.-rate*m.G
            y[t,7]=rate;y[t,:3]=p
        z,w,e,f=m.update(y)
        self.assertLess(e+f,1.e-10)
        self.assertTrue(np.all(w[2,[0,3]]==1.))
        self.assertFalse(np.any(w[2,[1,2]]))
        y[7,7]=0.
        with self.assertRaises(ValueError):m.update(y)
