import json,unittest,numpy as np
from . import e5 as m


def weights():
    rng=np.random.default_rng(901)
    def gen():
        layer=lambda *shape:rng.normal(0,.03,shape).astype('f4')
        return dict(center=layer(168),scale=np.full(168,.8,dtype='f4'),use=np.ones(168),
             w0=layer(96,168),b0=layer(96),w1=layer(96,96),b1=layer(96),w2=layer(14,96),b2=layer(14))
    nets=[gen()for _ in range(3)]
    return m.flatten(nets),nets,{}


class State(unittest.TestCase):
    def test_factorial(self):
        m.await_inputs(m.binding())
        rows,h=m.load()
        self.assertEqual(len(rows),98)
        self.assertEqual(sum(r['positions']for r in rows.values()),2352)
        self.assertEqual(len({tuple(m.design(i)[k]for k in ('layout','speed','route'))for i in m.IDS}),48)

    def test_compiled(self):
        pack=weights();start=m.w2.sim.inputs(16320)
        env=m.w2.sim.environment(m.LIB)
        d=dict(parent=16320,route=0,mission='steady',layout='lane_1.1',speed=.5,bend=1,frac=.3)
        ref=m.w2.commands(d,900);surface=m.w4.SURFACES['smooth']
        for clock in ['clean','band_fifo']:
            args=m.w4.options(d,m.w2.sim.environment(m.w2.LIB),'period',clock,len(ref))
            old,baseline,*_=m.w2.invoke(args,d,start,surface,ref)
            for arm in m.CFG['variants']:
                a,z,*_=m.test_one(env,d,start,surface,ref,clock,arm,pack)
                json.dumps(a,allow_nan=False)
                self.assertLess(a['readout_error'],2e-5)
                if arm=='shadow':
                    self.assertTrue(np.array_equal(z[:,:49],baseline[:,:49]))
                    self.assertEqual(a['ctrl_hash'],old['ctrl_hash'])
                self.assertEqual(a['applied_force'],a['new_force'] if arm in ('force','joint') else a['raw_force'])
                self.assertEqual(a['applied_velocity'],a['new_velocity'] if arm in ('velocity','joint') else a['raw_velocity'])
