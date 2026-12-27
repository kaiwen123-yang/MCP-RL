import unittest,numpy as np,json
from . import e6 as d


class Correction(unittest.TestCase):
    def test_design(self):
        d.await_inputs(d.binding())
        rows,_=d.load()
        self.assertEqual(len(rows),49)
        self.assertEqual(sum(r['positions']for r in rows.values()),1152)

    def test_real_ensemble(self):
        pack=d.e5.prior()
        start=d.w2.sim.inputs(16320)
        scene=dict(parent=16320,route=0,speed=.9,bend=1,frac=.5,layout='lane_1.1',mission='steady')
        ref=d.w2.commands(scene,1500)
        for clock in ('clean','band_fifo'):
            for variant in ('shadow','force','joint'):
                base=d.e5.test_one(d.w2.sim.environment(d.e5.LIB),scene,start,d.e5.w4.SURFACES['smooth'],ref,clock,variant,pack)
                new=d.e5.test_one(d.w2.sim.environment(d.LIB),scene,start,d.e5.w4.SURFACES['smooth'],ref,clock,variant,pack,d.LIB)
                a,z,e,_,_,_,t=new
                self.assertTrue(np.array_equal(t[:,14:18],np.maximum(0.,e[:,4:8]+20.*t[:,:4])))
                self.assertLess(a['readout_error'],2e-5)
                self.assertGreater(a['force_clip'],0)
                if variant=='shadow':
                    self.assertEqual(a['ctrl_hash'],base[0]['ctrl_hash'])
                    self.assertTrue(np.array_equal(z[:,:49],base[1][:,:49]))
                else:
                    first=int(np.flatnonzero((abs(t[:,:4])*20.>30.).any(1))[0])+a['hold']
                    self.assertTrue(np.array_equal(z[:first,37:49],base[1][:first,37:49]))
                print(clock,variant,a['ticks'],a['stop'],a['qualified'],a['readout_error'],flush=True)
                json.dumps(a,allow_nan=False)
