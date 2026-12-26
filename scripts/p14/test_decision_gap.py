from . import decision_gap as dg
import numpy as np,unittest
class Attribution(unittest.TestCase):
    def test_opportunity(self):
        rng=np.random.default_rng(26)
        for p,w,m,k in [(8,4,3,6),(1,2,2,2),(8,1,1,4)]:
            u=rng.uniform(size=(p,w,m,k))
            a=np.repeat(rng.integers(m,size=(p,1)),w,axis=1);b=rng.integers(k,size=(p,w))
            ans=dg.split(u,a,b)
            self.assertTrue(np.all(ans['value_of_packet']>=-1.e-10))
    def test_no_information(self):
        u=np.zeros((1,2,2,3));u[:,:,1,2]=.75
        t=np.zeros((1,2),int)
        d=dg.split(u,t,t)
        self.assertEqual(d['pre_optimization'][0],.75)
        self.assertEqual(d['all_candidates'][0],.25)
        self.assertEqual(d['value_of_packet'][0],0.)
        with self.assertRaises(ValueError):dg.split(u,np.array([[0,1]]),t)
