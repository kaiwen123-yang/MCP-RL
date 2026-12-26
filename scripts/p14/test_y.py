import unittest
import numpy as np,json
from . import y,o_sim
class Orthogonal(unittest.TestCase):
    def test_sources(self):
        rows,stamp=y.load()
        self.assertEqual(len(rows),26)
        self.assertEqual(sum(r['positions']for r in rows.values()),1552)
        y.await_inputs(y.binding())
        self.assertEqual(len(y.old(16320,0)),12)
        self.assertEqual(len(y.old(16327,1)),12)
    def test_zero_and_skip(self):
        env=o_sim.environment(y.LIB);start=o_sim.inputs(16320)
        ref=next(v for v in y.old(16320,0) if v['scene']=='mild')
        a,z,e,_=y.run_one(env,start,16320,0,'mild',0)
        self.assertEqual(a['ctrl_hash'],ref['ctrl_hash'])
        self.assertEqual(a['slip_m'],ref['slip_m'])
        self.assertEqual(a['stop'],ref['stop'])
        self.assertTrue(a['legacy_upward']>0)
        json.dumps(a,allow_nan=False)
    def test_search_only(self):
        env=o_sim.environment(y.LIB);start=o_sim.inputs(16320)
        a,z,e,_=y.run_one(env,start,16320,0,'yield',1)
        self.assertGreater(a['search_changes'],0)
        self.assertEqual(a['ramp_changes'],0)
        self.assertEqual(a['traction_changes'],0)
        pos=np.flatnonzero((e[:,192:196]!=0).any(1))
        self.assertGreaterEqual(int(pos[0]),a['patch_tick'])
        print("engineering activation",a['ticks'],a['stop'],a['search_changes'])
    def test_gate_selection(self):
        rows=[dict(bits=i,scene=m,stop=None,stop_reached=False,success=True,qualified=True,utility=.8+.001*i,rmse=.02,
             slip_m=.1,work_J=10,projection_Nms=2)for m in y.SPEC['worlds']for i in range(8)]
        v=[dict(identity=True,arms=rows)]*16
        self.assertEqual(y.choose(v)['selected'],7)
        rows[-1]['stop']='joint_range'
        self.assertEqual(y.choose(v)['selected'],6)
        self.assertIsNone(y.choose(v[:15])['selected'])
