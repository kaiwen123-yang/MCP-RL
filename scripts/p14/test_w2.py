from . import w2 as m
import numpy as np,unittest,json,collections
class Walkway(unittest.TestCase):
    def test_count(self):
        rows=m.load()[0];self.assertEqual(len(rows),193)
        self.assertEqual(sum(a['positions']for a in rows.values()),4672)
        self.assertEqual(len(m.MATERIAL),24)
        m.await_inputs(m.binding())
        d=[m.spec(i)for i in m.IDS]
        self.assertEqual(set(collections.Counter((a['route'],a['speed'],a['layout'])for a in d).values()),{1})
        for a in d:
            q=m.commands(a)
            self.assertLess(np.max(abs(np.gradient(q[:,1],.002)[1:-1]-q[1:-1,2])),.001)
    def test_unseen_prior(self):
        from . import v5
        start=m.sim.inputs(16320)
        d=dict(parent=16320,speed=.5,route=0,layout='tile_0.36',frac=.24,bend=1)
        n=2100;ref=m.commands(d,n)
        env=m.sim.environment(m.LIB);args=m.params('both',.5,env,n)
        a,z,e,r,wet=m.invoke(args,d,start,m.MATERIAL['plain'],ref)
        self.assertFalse(wet.any())
        P=m.j3.configure('both',.5,'normal',m.sim.environment(v5.LIB));P['n']=n
        b,T,E,R=m.j2.control(P|dict(start=start,parent=16320,route=0))
        self.assertTrue(np.array_equal(ref,R))
        self.assertTrue(np.array_equal(T[:,:49],z[:,:49]))
        self.assertEqual(a['ctrl_hash'],b['ctrl_hash'])
        for terrain in ('sham','t1w','t1carry','t1down','t1d','thin_coupled','slow_mw'):
            c,Z,H,Q,U=m.invoke(args,d,start,m.MATERIAL[terrain],ref)
            m.measure(c,Z,H,Q,U)
            self.assertTrue(c['covered'])
            self.assertTrue(c['numerical_ok'])
            self.assertLess(c['mu_error'],1.e-10)
            self.assertTrue(np.array_equal(Z[:150,:49],z[:150,:49]))
            if terrain=='sham':self.assertEqual(c['ctrl_hash'],a['ctrl_hash'])
            if terrain=='t1carry':self.assertGreater(c['carry_duration'],0)
            if terrain=='t1down':self.assertLess(c['mean_mu'],.5)
            if terrain=='t1d':self.assertGreater(c['mean_mu'],.5)
            json.dumps(c,allow_nan=False)
        with self.assertRaises(Exception):
            m.invoke(args,d,start,dict(m.MATERIAL['t1w'],profile=[1.,-.3,.1,.35,0.]),ref)
    def test_reject_buffer(self):
        env=m.sim.environment(m.LIB)
        a=m.params('base',.5,env,600)
        with self.assertRaises(Exception):
            m.sim.run(**a,start=m.sim.inputs(16320),parent=16320,policy=[0,2,0],
                      walkway=[0,0,.1,0,0],material_log=np.zeros((1,32)))
