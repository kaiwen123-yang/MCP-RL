from . import g2,gait_metrics as m
import unittest,numpy as np,json
class Gait(unittest.TestCase):
    def test_entries(self):
        self.assertEqual(len(g2.load()[0]),34)
        g2.await_inputs(g2.binding())
    def test_pace(self):
        t=np.arange(200)*.01+.0037
        wave=np.sin(t*2*np.pi*2)
        x=np.c_[wave,-wave,-wave,wave]
        a=m.cyclic(x)
        self.assertAlmostEqual(a['knee_hz'],2.,places=2)
        self.assertLess(a['diagonal_error_cycles'],1.e-6)
        self.assertLess(a['lateral_error_cycles'],1.e-6)
        b=m.support(20.+x,20.,x>0.)
        self.assertLess(abs(b['duty']-.5),.01)
        self.assertAlmostEqual(b['load_hz'],2.,places=1)
    def test_registry_trace(self):
        r=g2.matched(16248)
        self.assertEqual(len(r),40)
        self.assertGreater(sum(a['window']for a in r),5)
        json.dumps(r,allow_nan=False)
    def test_grid(self):
        idx,gap=g2.go2_cdr.nearest(np.arange(5)*20,np.array([0,9,11,83,89]))
        self.assertEqual(list(idx),[0,0,1,4,4])
        self.assertTrue(np.allclose(gap,np.array([0,9,9,3,9])*1e-6))
