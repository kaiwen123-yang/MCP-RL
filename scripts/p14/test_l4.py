from . import l4 as m
import unittest,json,numpy as np


class Servo(unittest.TestCase):
    def test_coverage(self):
        rows,h=m.load()
        self.assertEqual(len(rows),177)
        self.assertEqual(sum(r['positions']for r in rows.values()),3904)
        self.assertEqual(len({tuple(m.design(i)[k]for k in ('layout','speed','route')) for i in m.SHORT}),48)
        m.await_inputs(m.binding())

    def test_fifo(self):
        env=m.w2.sim.environment(m.LIB)
        start=m.w2.sim.inputs(16320)
        d=dict(parent=16320,speed=.9,route=0,bend=1,layout='corridor_to_end',frac=.52,mission='steady')
        r=m.w2.commands(d,600)
        for t in ('clean','fifo','band_fifo'):
            params=m.w4.options(d,m.w2.sim.environment(m.w2.LIB),'period',t,len(r))
            _,old,*_=m.w2.invoke(params,d,start,m.w4.SURFACES['smooth'],r)
            for arm in m.CFG['arms']:
                a,z,e,ref,wet,lift,q=m.trial(env,16320,d,start,r,'smooth',t,arm)
                json.dumps(a,allow_nan=False)
                if arm=='raw' or t=='clean':
                    self.assertTrue(np.array_equal(z[:,:49],old[:,:49]))
                    self.assertEqual(a['lead_mean'],0.)
                else:
                    self.assertTrue(np.array_equal(z[:2,:49],old[:2,:49]))
                    self.assertGreater(a['lead_mean'],0.)
                self.assertLessEqual(abs(q[:,12:24]).max(),4.)
                before=z.copy();before[70,37]+=.005
                with self.assertRaises(ValueError):m.assess(a,before,q,env[0])

    def test_pd_prediction(self):
        env=m.w2.sim.environment(m.LIB)
        start=m.w2.sim.inputs(16320)
        d=dict(parent=16320,speed=.9,route=0,bend=1,layout='corridor_to_end',frac=.5,mission='steady')
        r=m.w2.commands(d,3000)
        for tag in ('raw','planned','blend'):
            a,z,e,ref,wet,lift,q=m.trial(env,16320,d,start,r,'hard','fifo',tag)
            h=0.002
            if tag=='planned':
                shift=np.clip(q[1:len(z),48:60],-.8,.8)
                correction=np.clip(60*h*(z[1:,25:37]+.5*shift)+5*shift,-4.,4.)
                self.assertTrue(np.allclose(correction,q[1:len(z),12:24],rtol=0,atol=1.e-13))
            if tag=='raw':self.assertEqual(a['torque_start_rmse'],a['counterfactual_start_rmse'])
            print(tag,a['stop'],a['qualified'],a['torque_start_rmse'],a['counterfactual_start_rmse'],flush=True)
