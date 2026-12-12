"""Offline unit checks. No policy loading, GPU step, or data access."""
import unittest
import numpy as np
from p04.e11_dose import ORDER, failures, halves
from p04.e11_compare import component, first_ms, gait


class TestDose(unittest.TestCase):
    def test_causal_fir_with_neutral_prehistory(self):
        raw = np.random.default_rng(7321).uniform(-1,1,(50,12))
        held = np.repeat(raw,2,axis=0)
        prev = np.vstack((np.zeros((1,12)),raw[:-1]))
        for code in ORDER:
            alpha = int(code)/100
            first,second = halves(prev,raw,alpha)
            result = np.stack((first,second),axis=1).reshape(100,12)
            taps = [alpha/2,1-alpha,alpha/2]
            expected = np.column_stack([np.convolve(held[:,i],taps)[:100] for i in range(12)])
            np.testing.assert_allclose(result,expected,rtol=0,atol=1.e-15)
            # Constant bias is added after mixing and before either half's hard clamp.
            target = np.clip(.1+.4*result,-.2,.2)
            np.testing.assert_allclose(target,np.clip(.1+.4*expected,-.2,.2),rtol=0,atol=1.e-15)

    def test_spectral_scaling(self):
        raw = (-1.)**np.arange(50)
        early = np.roll(raw,1)
        amplitude = component(raw[None,:,None])[0]
        np.testing.assert_allclose(amplitude,1.)
        for code in ORDER:
            alpha = int(code)/100
            a,b = halves(early,raw,alpha)
            u = np.repeat(np.stack((a,b),axis=1).ravel(),5)
            rms,_ = component(u[None,:,None])
            ref,_ = component(np.repeat(early,10)[None,:,None])
            np.testing.assert_allclose(rms,ref*(1-alpha),rtol=1.e-12,atol=1.e-12)

    def test_40ms_requires_21_samples_then_reloading(self):
        fz = np.zeros((3,500,4))
        fz[:,21:] = 30
        height = np.full_like(fz,.003)
        height[0,20] = 0
        fz[2,41:] = 0
        observed = gait(fz,height)
        np.testing.assert_array_equal(observed['transfer_feet'],[0,4,0])
        np.testing.assert_array_equal(observed['fresh_diagonals'],[False,True,False])

    def test_first_failure_endpoints(self):
        mask = np.array([[0,0,1],[0,1,1]],dtype=bool)
        np.testing.assert_array_equal(first_ms(mask),[-1,4,2])
        x = dict(first=np.full(384,600),stop=np.r_[np.full(64,-1),np.full(320,20)],
                 restart=np.r_[np.full(64,-1),np.full(320,40)],reason=np.zeros(384,dtype=int))
        x['reason'][0]=1
        x['first'][0]=10
        x['first'][64:68]=[19,20,40,18]
        x['reason'][64:68]=[1,1,1,2]
        row = failures(x)
        self.assertEqual(row['first_fall'],4)
        for field in ('falls_before_stop','falls_during_stop','falls_after_release','falls_without_stop'):
            self.assertEqual(row[field],1)


if __name__=='__main__':
    unittest.main()
