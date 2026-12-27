import unittest,itertools
import numpy as np
from . import information_bounds as b


class Value(unittest.TestCase):
    def test_tie(self):
        menus=((0,1),(0,1))
        zero=((0,0),(0,0))
        self.assertEqual(b.possible(menus,zero),((0,0),(1,1)))
        self.assertFalse(b.feasible((0,1),menus,zero))
        self.assertEqual(b.allowed([False,False]),(0,))
        # Separate two worlds having the same packet, using strictly different risks.
        tiny=np.nextafter(0.,1.)
        risk=b.integer_costs(np.asarray([[tiny,0.],[0.,tiny]]))
        self.assertIn((1,0),b.possible(menus,risk))
        self.assertNotIn((0,1),b.possible(menus,risk))
        self.assertFalse(b.feasible((1,2,0),((0,1),(1,2),(0,2)),((0,0,0),)*3))

    def test_screen_exhaustive(self):
        r=np.random.default_rng(314)
        for count in (2,3,4):
            for k in (2,3,4):
                masks=r.uniform(size=(count,k))>.4
                menus=tuple(b.allowed(m)for m in masks)
                targets=b.possible(menus,((0,)*k,)*count)
                achieved=set()
                for order in itertools.permutations(range(k)):
                    achieved.add(tuple(max(m,key=lambda i:order[i])for m in menus))
                self.assertEqual(achieved,set(targets))

    def test_integer_lattice(self):
        # A separate brute-force score search on three actions with bounded integer costs.
        rng=np.random.default_rng(2412)
        grid=np.array(list(itertools.product(range(-24,25),repeat=2)))
        scores=np.c_[np.zeros(len(grid)),grid]
        for t in range(18):
            mask=rng.uniform(size=(3,3))>.35
            mask[~mask.any(1),0]=True
            cost=rng.integers(0,3,size=(3,3))
            got=set(b.possible(tuple(b.allowed(m)for m in mask),b.integer_costs(cost)))
            selection=np.where(mask,scores[:,None,:]-3*cost,-10000).argmax(-1)
            brute=set(map(tuple,selection))
            self.assertEqual(got,brute)

    def test_blind_fresh_and_feedback(self):
        x=np.zeros((4,2,101))
        u=np.zeros((4,2,2,1))
        v=np.zeros((4,2,2,8));v[...,6]=1
        u[:2,:,0]=1;u[2:,:,1]=1
        v[...,7]=1-u[...,0]
        # Probe has lower motion return but creates informative packets.
        x[2:,1,100]=1
        u[:,1]*=.8
        passive,active,mixed=b.parent_values(x,u,v)
        self.assertEqual(passive['fresh_value'],0.)
        self.assertEqual(passive['risk_value'],.5)
        self.assertEqual(active['fresh_value'],.4)
        self.assertEqual(active['risk_value'],0.)
        self.assertEqual(mixed['packet'],.8)
        self.assertEqual(mixed['feedback'],1.)
        self.assertEqual(mixed['constant'],.5)
        x[2:,:,0]=1
        self.assertEqual(b.parent_values(x,u,v)[2]['prior_value'],.5)
        x[0,1,0]=7.
        with self.assertRaises(ValueError):b.parent_values(x,u,v)

    def test_old_observation_unusable_action(self):
        x=np.zeros((2,1,104));u=np.zeros((2,1,2,1))
        u[:,0,1,0]=1.
        v=np.zeros((2,1,2,8))
        out=b.parent_values(x,u,v)[0]
        self.assertEqual(out['screen_exclusion'],1.)
        self.assertEqual(out['risk_value'],0.)
        self.assertEqual(out['fresh_value'],0.)
        self.assertEqual(len(b.partition(np.array([[0.,0.],[-0.,0.]]))),1)

    def test_reduced_data(self):
        rng=np.random.default_rng(450)
        for t in range(12):
            x=np.zeros((4,3,199))
            x[:,0,:100]=rng.integers(0,2,size=(4,1))
            x[:,:,:100]=x[:,0:1,:100]
            x[:,:,100:]=rng.integers(0,2,size=(4,3,1))
            v=rng.uniform(size=(4,3,6,8))
            u=rng.uniform(size=(4,3,6));u[u<.45]=0.
            original=b.parent_values(x,np.stack(((u>0).astype(float),u),axis=-1),v)
            for a,c in zip(original,b.replay(b.reduced(x,v,u))):
                for k in a:np.testing.assert_allclose(a[k],c[k],rtol=0.,atol=1.e-14)
