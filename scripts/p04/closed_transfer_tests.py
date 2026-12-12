"""Local numerical checks. No W61 lease, world, controller deployment or inference started."""
from types import SimpleNamespace
import unittest
import numpy as np

from p04 import closed_transfer as transfer
from p04 import closed_mpc as mpc


class Original:
    def _redistribute(self,forces,mq,active,required=None):
        return forces,np.ones(6)

    def _solve(self,P,q,A,lo,hi,kind,t,warm=None):
        return q,None

    def record_macro_force(self,row,grf):
        pass


class Live(transfer.Transfer,Original):
    pass


class TestTransfer(unittest.TestCase):
    def setUp(self):
        c = self.live = Live()
        c.cfg = dict(wbc=dict(force_weight=.01),force_pyramid_slope=.35,
                     contact_events=dict(load_on_bodyweight_fraction=.1))
        c.mode = 'learned_transfer'
        c.feedback_active = c.r2_blocked = True
        c.w62_mode = None
        c.preference_pair = np.array([0,3])
        c.next_pair = np.array([1,2])
        c.w59_pair_applicable = True
        c.measured = c.confirmed = c.load_bearing = np.ones(4,bool)
        c.mass = 15.
        c.model = SimpleNamespace(nv=18)
        c.w62_upper = np.array([70.,60.,70.,60.])
        c.start_tick = c.origin = 500
        c.ready = True
        c.ready_mask = np.ones(1,bool)
        med = np.array([43.,25.,25.,27.])
        c.engine = SimpleNamespace(last=dict(fresh=True,forecast_tick=500,obs_tick=499,
                                             command_tick=498,median=med))
        c.outputs = dict(median=med[None])
        transfer.setup(SimpleNamespace(ctl=c))
        self.f = np.tile([0.,0.,35.],(4,1))

    def step(self):
        return self.live._redistribute(self.f,{},np.ones(4,bool))[0]

    def test_boundaries(self):
        rng = np.random.default_rng(5759)
        for _ in range(1500):
            f = rng.uniform(-4,4,(4,3))
            f[:,2] = rng.uniform(16.,63.,4)
            cap = f[:,2]+rng.uniform(0,7,4)
            out,_ = transfer.targets(f,np.array([1,2]),rng.uniform(0,110,4),cap,.35,149.,14.9)
            self.assertTrue(np.all(out[:,2]>=14.9) and np.all(out[:,2]<=cap))
            self.assertLessEqual(np.max(abs(f[:,2]-out[:,2])),4.47+1.e-10)
            self.assertTrue(np.array_equal(f[:,:2],out[:,:2]))
            self.assertAlmostEqual(f[:,2].sum(),out[:,2].sum(),places=10)

    def test_no_authority(self):
        c = self.live
        for k,v in (('w62_mode',0),('w62_mode',2),('r2_blocked',False),('mode','native'),
                    ('mode','shadow'),('feedback_active',False),('w59_pair_applicable',False),
                    ('ready',False),('load_bearing',np.array([False,True,True,True]))):
            before = getattr(c,k)
            setattr(c,k,v)
            self.assertIs(self.step(),self.f)
            setattr(c,k,before)
        c.engine.last['fresh'] = False
        self.assertIs(self.step(),self.f)

    def test_consumer(self):
        c = self.live
        out = self.step()
        np.testing.assert_array_equal(out[:,2],[31.,35.,35.,39.])
        self.assertTrue(np.all(self.f[:,2]==35.))
        q = np.r_[np.zeros(18),-.02*out.ravel()]
        with self.assertRaises(ValueError):
            c._solve(None,np.zeros(30),None,None,None,'wbc',1.)
        c._solve(None,q,None,None,None,'wbc',1.)
        c.record_macro_force(dict(transfer_support_pair=c.preference_pair,redistributed_force_target=out,
                                  measured_grf=self.f,force=self.f,mapped_u=np.zeros(12)),self.f)
        self.assertEqual(len(c.transfer_checked[0]),len(transfer.FIELDS))
        self.assertEqual(c.transfer_counts['gradient_verified'],1)
        self.assertEqual(c.transfer_counts['target_verified'],1)

    def test_mpc_direct(self):
        n = 14
        cfg = dict(q=np.zeros(12*(2*n+1)),lo=np.full(12+40*n,-np.inf),hi=np.full(12+40*n,np.inf),
                   contact=np.ones((n,4),bool),pair=np.array([0,3]),prior=np.tile([0.,0.,38.],(4,1)),
                   estimate=np.array([50.,40.,40.,20.]),current_cap=np.full(4,np.inf),mu=.35,
                   weight=150.,floor=15.,R=1.e-5)
        for k in range(n):
            cfg['lo'][40+40*k:52+40*k] = 0.
        for j in range(3):
            cfg['contact'][:,0] = np.arange(n)<j
            reference = {k:v.copy() for k,v in cfg.items() if isinstance(v,np.ndarray)}
            q,delta,cols = mpc.shift(**cfg)
            np.testing.assert_array_equal(delta[:j],np.full(j,-4.5))
            np.testing.assert_array_equal(np.flatnonzero(q!=0.),np.sort(cols[:j].ravel()))
            self.assertTrue(np.all(q[cols[:j]].sum(axis=1)==0.))
            for key,original in reference.items():
                np.testing.assert_array_equal(cfg[key],original)
        cfg['hi'][42] = 10.
        self.assertFalse(mpc.shift(**cfg)[1].any())


if __name__=='__main__':
    unittest.main()
