from . import g3
import unittest,json,numpy as np
class Phase(unittest.TestCase):
    def test_merge(self):
        sm=g3.sim(16248)
        self.assertEqual(len(sm['rows']),80)
        json.dumps(sm,allow_nan=False)
    def test_switch(self):
        events=np.zeros((7,15));loads=np.zeros((7,4));hist=np.ones((7,16))
        hist[:,2]=[0,0,1,1,1,1,1];hist[2:,6]=0
        loads[:2,[0,3]]=60;loads[2:,[1,2]]=60
        r=g3.timing(events,loads,hist)
        self.assertEqual(r['actual_possible'],3)
        self.assertEqual(r['only_veto_loaded'],3)
        self.assertEqual(r['max_wait_ms'],14)
    def test_register(self):
        self.assertEqual(len(g3.load()[0]),34)
        g3.await_inputs(g3.binding())
