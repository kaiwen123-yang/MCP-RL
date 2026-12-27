from . import h5 as m
import unittest,numpy as np,json


class Scale(unittest.TestCase):
    def test_count(self):
        rows,_=m.load()
        self.assertEqual((len(rows),sum(t['positions']for t in rows.values())),(129,3488))
        self.assertEqual(len({(m.design(i)['route'],m.design(i)['layout'],m.design(i)['speed'])for i in m.IDS}),32)
        m.await_inputs(m.binding())
        self.assertEqual(len(set(m.CFG['modes'])),6)
        self.assertLess(m.k5_replay.HIGH,.048)

    def test_matched(self):
        d=dict(parent=16320,speed=.9,route=1,bend=-1,layout='from_entry',frac=.5,mission='turn')
        start=m.w2.sim.inputs(16320);env=m.w2.sim.environment(m.LIB)
        ref=m.w2.commands(d,1350)
        previous=None
        for scale in m.CFG['scale']:
            for method in m.CFG['modes']:
                q,z,e,*_=m.trial(env,d,start,ref,'hard',scale,method)
                json.dumps(q,allow_nan=False)
                if previous is None:previous=z[0,:49].copy()
                np.testing.assert_array_equal(previous,z[0,:49])
                if scale==1 and method in ('right','balance','robust'):
                    old,log,r,*_=m.h4.trial(m.w2.sim.environment(m.h4.LIB),d,start,ref,'hard','clean',method)
                    np.testing.assert_array_equal(z[:,:49],log[:,:49])
                    self.assertEqual(q['ctrl_hash'],old['ctrl_hash'])
                if method=='highpass':
                    self.assertLess(q['peak_dv_direct'],.048)
                if method=='force_only':
                    self.assertEqual(q['peak_dv_direct'],0.)
                print(method,scale,q['ticks'],q['stop'],round(q['vxy_rmse'],5),round(q['vz_error_rms'],5),round(q['peak_dv_direct'],6))

    def test_bad_receipt(self):
        zero=np.zeros((100,32));z=np.zeros((100,128));e=np.zeros((100,256));effort=np.zeros((100,24))
        with self.assertRaises(ValueError):m.summarize({},z,e,zero,effort,1,1.)
        zero[:,28]=1.;effort[8,2]=1.
        with self.assertRaises(ValueError):m.summarize({},z,e,zero,effort,4,.85)
