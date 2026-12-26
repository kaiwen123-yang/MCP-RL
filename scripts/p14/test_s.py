from . import s,o_sim,n
from .common import *
import numpy as np
import unittest
class Inertial(unittest.TestCase):
    def test_inputs(self):
        rows,_=s.load()
        self.assertEqual(len(rows),34)
        self.assertEqual(sum(r['positions']for r in rows.values()),1008)
        self.assertEqual(len(s.ARMS),12)
        s.await_inputs(s.binding())
        for name,arm in s.ARMS.items():
            cfg=s.parameters(name)
            if name in s.SPEC['pick']:self.assertEqual(cfg['sense'],3)
            self.assertEqual(cfg['obs'].shape,(9,))
    def test_impulse(self):
        env=o_sim.environment(s.SLIB)
        states=o_sim.inputs(16320)
        a,z,e,r=o_sim.run(env,states,16320,n=400,**s.parameters("reference"))
        self.assertEqual(e.shape,(400,192))
        source=n.FRESH/'P04-dev-PX14M-control-fresh-16320/run-v2t0/rollout.npz'
        with np.load(source)as f:
            np.testing.assert_array_equal(z[:,37:49],f['command'][:400])
        frames=s.audit(a,z,e)
        self.assertLess(a['vxy_rmse'],.02)
        self.assertEqual(len(frames),a['lift_requests'])
        self.assertLess(a['interval_force_rmse'],8.)
        self.assertGreater(e[:,128:168].sum(),0.)
    def test_restricted(self):
        env=o_sim.environment(s.SLIB)
        a,z,e,r=o_sim.run(env,o_sim.inputs(16320),16320,n=360,**s.parameters('mean'))
        s.audit(a,z,e)
        self.assertEqual(a['sense'],3)
        self.assertTrue(np.array_equal(z[:,122:126],e[:,4:8]))
        self.assertFalse(np.array_equal(z[:,122:126],e[:,12:16]))
        self.assertEqual(a['actual_load_count'],a['both_pass']+a['current_only'])
    def test_gate(self):
        # Run the actual outer list and scoring machinery on a short reusable input.
        from unittest.mock import patch
        from tempfile import TemporaryDirectory
        from pathlib import Path
        def short(*args):yield 'reference',False,.9,0,'hard',200
        with TemporaryDirectory(dir=s.W)as d,patch.object(s,'tests',short):
            row=dict(args=['sensor',16320,2],positions=1,kind='control')
            r=s.run(Path(d),row,'dry')
            self.assertEqual(r['physical'],1)
            self.assertTrue(read(Path(d)/'data.json')['arms'][0]['reference_identity'])
