import unittest,json,numpy as np
from . import g4 as g


class Wrench(unittest.TestCase):
    def test_grid(self):
        rows,_=g.load()
        g.await_inputs(g.binding())
        self.assertEqual(len(rows),289)
        self.assertEqual(sum(r['positions']for r in rows.values()),6112)
        for i in g.IDS:
            for k in g.parts(i):
                a=list(g.conditions(i,k))
                self.assertEqual(len(a),rows[g.job(i,k)]['positions'])
                self.assertEqual(len(a),len(set(a)))

    def test_proof(self):
        rng=np.random.default_rng(11)
        for _ in range(100):
            a,b,c=rng.normal(size=(3,3))
            w=(b-a)/np.linalg.norm(b-a)
            v=np.cross(w,c-a)
            omega=np.r_[v,w]
            u=rng.normal(size=(2,3))
            residual=np.r_[u.sum(0),np.cross(a-c,u[0])+np.cross(b-c,u[1])]
            self.assertLess(abs(residual@omega),1.e-12)
        wrong=np.zeros((2,32));wrong[0,1]=1;wrong[0,9]=.05
        with self.assertRaises(ValueError):g.indicators(wrong)

    def test_actual(self):
        d=dict(parent=16320,cohort='fixture',speed=.9,route=0,layout='corridor_to_end',mission='steady',bend=1,frac=.5)
        start=g.w2.sim.inputs(16320)
        env=g.w2.sim.environment(g.LIB)
        ref=g.w2.commands(d,2200)
        for field,clock in [('hard','clean'),('smooth','planned'),('hard','fifo')]:
            prev=g.w2.sim.environment(g.l4.LIB)
            a,b,*_=g.l4.trial(prev,16320,d,start,ref,field,'clean' if clock=='clean' else 'fifo','planned' if clock=='planned' else 'raw')
            for ratio in [0,.5,1.]:
                r,z,e,x,w,h,v=g.trial(env,d,start,ref,field,'period',clock,ratio)
                self.assertGreater(r['eligible_ticks'],0)
                self.assertLess(r['max_identity'],1.e-8)
                self.assertLess(r['max_null'],1.e-8)
                json.dumps(r,allow_nan=False)
                if ratio==0.:
                    self.assertTrue(np.array_equal(z[:,:49],b[:,:49]))
                    self.assertEqual(r['ctrl_hash'],a['ctrl_hash'])
                else:
                    self.assertGreater(r['active'],0)
                    self.assertLess(r['rms_revised_Nm'],r['rms_requested_Nm'])
            g.trial(env,d,start,ref,field,'compact',clock,1.)
