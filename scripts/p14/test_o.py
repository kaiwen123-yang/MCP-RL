import unittest
from . import o
from . import o_sim as sim
import numpy as np

class TestMotion(unittest.TestCase):
    def test_graph(self):
        rows,_=o.load()
        self.assertEqual(len(rows),58)
        self.assertEqual(sum(v['positions']for v in rows.values()),1440)
        self.assertEqual(len(rows[o.GATE]['needs']),8)
        seen=set()
        for k,v in rows.items():
            self.assertTrue(set(v["needs"])<=seen)
            if v["kind"]=="control":
                grid=list(o.grid(*v["args"]))
                self.assertEqual(len(grid),v["positions"])
                self.assertEqual(len({(a,b,c)for a,b,c,d in grid}),len(grid))
            seen.add(k)
        o.await_inputs(o.binding())
    def test_no_change_and_reset(self):
        env=sim.environment();start=sim.inputs(16320)
        old=sim.FRESH/'P04-dev-PX14M-control-fresh-16320/run-v2t0/rollout.npz'
        with np.load(old) as z:
            u=z['command'][:1910];x=z['state'][:1910]
        for medium in ['sham','both','hard']:
            a,L,e,_=sim.run(env,start,16320,.9,terrain=medium,n=1910)
            self.assertEqual(a['mu_error'],0.)
            self.assertLess(a['friction_excess_N'],1.e-6)
            if medium=='both':
                self.assertGreater(a['max_yield_m'],.0001)
                self.assertTrue(a['dissipated_J']>0)
                self.assertGreater(a['patch_tick'],1700)
                self.assertTrue(np.all(np.diff(e[:,57])>=0))
                self.assertTrue(np.all(np.diff(e[:,58])>=0))
                np.testing.assert_array_equal(u[:a['patch_tick']],L[:a['patch_tick'],37:49])
                self.assertFalse(np.array_equal(u,L[:,37:49]))
            else:
                np.testing.assert_array_equal(x,L[:,:37])
                np.testing.assert_array_equal(u,L[:,37:49])
    def test_latency(self):
        env=sim.environment();start=sim.inputs(16320)
        a,z,e,r=sim.run(env,start,16320,.9,hold=1,n=100)
        self.assertEqual(z[0,37:49].shape,(12,))
        np.testing.assert_array_equal(e[:,34],np.arange(len(z))-1)
        self.assertGreater(e[:,60].max(),0)
        self.assertTrue(np.all(z[0,37:49]!=z[1,37:49]))
    def test_proposal(self):
        env=sim.environment();start=sim.inputs(16320)
        a,z,e,_=sim.run(env,start,16320,.9,n=1900,wait=4,cut=3,post=1)
        self.assertGreaterEqual(a['decision'],0)
        self.assertEqual(a['consumed'],-1)
        self.assertFalse(e[:,30].any())
        r,z1,c,_=sim.run(env,start,16320,.9,n=1900,wait=4,cut=6,post=1)
        self.assertEqual(r['decision'],r['event']+4)
        self.assertEqual(r['consumed'],r['decision'])
        np.testing.assert_array_equal(z[:r['consumed'],37:49],z1[:r['consumed'],37:49])
        self.assertGreater(abs(z[r['consumed']:,37:49]-z1[r['consumed']:,37:49]).max(),1e-5)
    def test_export(self):
        env=sim.environment();start=sim.inputs(16320)
        rng=np.random.default_rng(220)
        for n in (42,120,168):
            cols=np.arange(n)
            y=np.r_[n,cols,np.zeros(n),np.ones(n),[.20,0,0,.293,.45,.05,.05,.45],np.ones(8),
                    rng.standard_normal(96*(n+1)+64*97+8*65)*.03]
            a,z,e,_=sim.run(env,start,16320,.9,obs=y,sense=1,n=100,lag=2)
            sim.verify_observer(a,z,e,y)
            self.assertLess(a['observer_parity_max'],.002)
