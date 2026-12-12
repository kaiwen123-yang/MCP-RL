"""Offline tests for the streaming adapter. No trained weights or simulator needed."""
import unittest
from types import SimpleNamespace
from p04.closed_force import ClosedForce,load,np,torch
from force_data import sensor_history


class Probe(torch.nn.Module):
    def forward(self,x,pd):
        q=x[:,0,:4]+x[:,-1,24:28]+pd+15.
        return torch.stack((q-1,q,q+1),dim=-1),torch.zeros(len(x),4,2)


class LiveInputs(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.w=SimpleNamespace(data=SimpleNamespace())
        a=self.a=np.random.default_rng(213).normal(size=(170,111)).astype('f')
        a[:,0]=np.arange(len(a))*.002
        self.x,self.pd,self.avg=sensor_history(a[:,8:20],a[:,26:38],a[:,38:50],a[:,23:26])
        a[:,50:]=np.nan

    def tick(self,k):
        w=self.w
        w.ticks=k
        w.data.time=k*.002
        w.data.qpos=self.a[k,1:20]
        w.data.qvel=self.a[k,20:38]
        w.data.ctrl=self.a[k-1,38:50] if k else np.zeros(12)
        return w

    def test_cold_and_primed_feedback(self):
        for m in ('temporal9','student','pd1','pd9'):
            net,binding=load(m,7651) if m[:2]=='pd' else (Probe().eval(),dict(history=9 if m=='temporal9' else 65))
            for start in (0,80):
                stream=ClosedForce(net,binding,start,self.a[:start])
                for k in range(start,len(self.a)):
                    row=stream.step(self.tick(k))
                    self.assertEqual(row['ready'],k>=stream.first)
                    self.assertFalse(stream.gate([0,3],False,1.,mode='sync'))
                    self.assertTrue(stream.gate([0,3],True,1000.,mode='shadow'))
                    if not row['ready']:
                        self.assertTrue(stream.gate([0,3],True,1000.,mode='sync'))
                        continue
                    self.assertEqual((row['obs_tick'],row['command_tick']),(k-1,k-2))
                    ref=self.x[k-stream.length:k]
                    if m in ('pd1','pd9'):
                        self.assertIsNone(row['lo'])
                        expected=self.pd[k] if m=='pd1' else self.avg[k]
                    else:
                        expected=ref[0,:4]+ref[-1,24:28]+(0 if m=='temporal9' else self.pd[k])+15.
                    np.testing.assert_allclose(row['median'],expected,atol=1.e-6)

    def test_command_clock_and_denied_repeated_tick(self):
        def sample(offset):
            engine=ClosedForce(Probe(),dict(history=9),80,self.a[:80])
            w=self.tick(80)
            w.data.ctrl=w.data.ctrl.copy()+offset
            first=engine.step(w)
            with self.assertRaises(ValueError):
                engine.step(w)
            second=engine.step(self.tick(81))
            return first['median'],second['median']
        a,b=sample(0)
        c,d=sample(1)
        np.testing.assert_array_equal(a,c)
        np.testing.assert_allclose(d-b,1.,atol=2.e-6)

    def test_delayed_delivery_does_not_invent_support(self):
        stream=ClosedForce(Probe(),dict(history=9),80,self.a[:80],period=2,delay_ticks=1)
        for k in range(80,158):
            row=stream.step(self.tick(k))
            self.assertEqual(row['fresh'],k%2==1)
            if row['fresh']:
                self.assertEqual(row['obs_tick'],k-2)
            self.assertTrue(stream.gate([0,3],True,1000.,mode='sync',sustain=True))

    def test_only_complete_consecutive_window_can_veto(self):
        stream=ClosedForce(Probe(),dict(history=9),80,self.a[:80])
        for k in range(80,103):
            stream.step(self.tick(k))
            self.assertEqual(stream.gate([0,3],True,1000.,mode='sync',sustain=True),k<100)


if __name__=='__main__':
    unittest.main()
