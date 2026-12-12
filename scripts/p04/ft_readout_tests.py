"""Synthetic CPU fixtures for the two FT readouts, without loading any trial or training a model."""
import unittest
from p04 import ft_timing as timing, ft_p1 as panel
from force_data import sensor_history
from p04.ft_frozen import HISTORY,np,torch


class ClockFixture(torch.nn.Module):
    """Depend on the oldest and newest samples so either history shift changes the output."""
    def __init__(self,method):
        super().__init__()
        self.method=method
        self.history=HISTORY[method]

    def forward(self,x,pd):
        if x.shape[1:]!=(self.history,39):
            raise ValueError('history')
        center=x[:,0,:4]+x[:,-1,4:8]+x[:,-1,24:28]+10
        if self.method=='leg33res':
            center=center+pd
        return torch.stack([center-1,center,center+1],axis=-1),torch.zeros(len(x),4,2)


class ReadoutTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        a=self.raw=np.random.default_rng(6845).normal(size=(915,111)).astype('f')
        x,pd,_=sensor_history(a[:,8:20],a[:,26:38],a[:,38:50],a[:,23:26])
        self.z=dict(x=x,pd=pd)

    @torch.inference_mode()
    def test_chronological_stream_and_sparse_windows(self):
        for method in HISTORY:
            net=ClockFixture(method).eval()
            time,delta=timing.benchmark(method,net,self.raw,self.z,205,15.)
            self.assertEqual(time.shape,(512,5))
            self.assertEqual(delta['max_abs_N'],0.)
            self.assertEqual(delta['different_support_flags'],0)
            ticks=np.array([33,34,211,257,500,891])
            q=panel.infer(net,self.z,ticks)
            ref=timing.predict(net,self.z['x'],self.z['pd'],net.history,'cpu')
            np.testing.assert_array_equal(q[ticks],ref[ticks,:,:3])
            self.assertTrue(np.isnan(q[:33]).all())

    def test_first_eligible_confirmation(self):
        candidates=np.zeros(80,dtype=bool)
        candidates[[23,33,75]]=True
        keep,ticks=panel.query_ticks([{'k':52},{'k':53}],candidates)
        self.assertEqual(keep,[{'k':53}])
        np.testing.assert_array_equal(ticks,np.r_[33:54,75])

    def test_no_current_target_or_state(self):
        k=177
        raw=self.raw.copy()
        raw[k:]=np.nan
        raw[k-1,38:]=np.nan
        for method in HISTORY:
            stream=timing.TransformerStream(method,15.)
            stream.initialize(raw,k)
            stream.features(raw,k)
            np.testing.assert_array_equal(stream.window,self.z['x'][k-HISTORY[method]:k])
            if method=='leg33res':
                np.testing.assert_array_equal(stream.prior,self.z['pd'][k])


if __name__=='__main__':
    unittest.main()
