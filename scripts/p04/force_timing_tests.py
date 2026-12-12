"""Synthetic stream and batch parity checks, without data files or training."""
import unittest
from p04.force_timing import COUNT, Stream, benchmark, deterministic, g, stats
import torch
import numpy as np
from force_data import sensor_history
from force_model import ForceNet


class TestForceTiming(unittest.TestCase):
    def setUp(self):
        deterministic(123,'cpu')
        rng = np.random.default_rng(873291)
        self.raw = rng.normal(size=(800,111)).astype('f')
        a = self.raw
        x,pd,avg = sensor_history(a[:,8:20],a[:,26:38],a[:,38:50],a[:,23:26])
        self.z = dict(x=x,pd=pd,avg=avg,y=(20+rng.normal(size=(len(a),4))).astype('f'))

    @torch.inference_mode()
    def test_parity(self):
        for method in g.LEARNED+g.BASES:
            net = ForceNet(method).eval() if method in g.LEARNED else None
            elapsed,agreement = benchmark(method,net,self.raw,self.z,210,14.)
            self.assertEqual(elapsed.shape,(COUNT,5))
            self.assertEqual(agreement['different_support_flags'],0)
            self.assertEqual(agreement['different_load_labels'],0)
            if method in g.BASES:
                self.assertEqual(agreement['max_abs_N'],0.)

    def test_no_unissued_or_current_command(self):
        k = 230
        future = self.raw.copy()
        future[k:,:] = np.nan
        future[k-1,38:] = np.nan
        stream = Stream('residual',14.)
        stream.initialize(future,k)
        stream.features(future,k)
        np.testing.assert_array_equal(stream.window,self.z['x'][k-9:k])
        np.testing.assert_array_equal(stream.prior,self.z['pd'][k])

    def test_strict_deadline(self):
        s = stats([1999999,2000000,2000001])
        self.assertEqual(s['over_2ms'],1)
        self.assertEqual(s['median_us'],2000.)


if __name__=='__main__':
    unittest.main()
