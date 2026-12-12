"""Small regression tests for the independent frozen P1 reader."""
from pathlib import Path
import sys,unittest,hashlib
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parent/'force'),str(HERE.parent/'transformers')]
import numpy as np
import torch
import medium_p1 as p

class Echo(torch.nn.Module):
    def forward(self,x,pd):
        assert len(x)<=512 and not torch.is_grad_enabled()
        assert torch.equal(x[:,0,0],pd[:,0]-x.shape[1])
        assert torch.equal(x[:,-1,0],pd[:,0]-1)
        return pd.unsqueeze(-1).expand(-1,4,3),None

class TestP1(unittest.TestCase):
    def test_sparse_window(self):
        n=1200;c=np.arange(n,dtype='f');x=np.repeat(c[:,None],39,axis=1)
        if len(x)<65:raise AssertionError
        z=dict(x=x,pd=x[:,:4].copy())
        use=np.r_[np.arange(65,327),np.arange(470,1100),1199]
        for h in (9,33,65):
            pred=p.infer(Echo().eval(),'sample',z,use,h,'cpu')
            self.assertTrue(np.array_equal(pred[use,:,1],z['pd'][use]))
            self.assertTrue(np.isnan(pred[:65]).all() and np.isnan(pred[327:470]).all())
            with self.assertRaises(ValueError):p.infer(Echo().eval(),'sample',z,np.array([64]),h,'cpu')
    def test_force_endpoints(self):
        k=85;lo=k*10-201;hi=k*10;pair=[0,3]
        m={'n':120,'threshold':12.};raw=np.full((1200,4),12.)
        z=dict(sustained=np.ones((120,4),'f'),y=np.full((120,4),12.))
        row=dict(k=k,pair='0+3',threshold_N=12.,probe='hard_positive',label=True)
        row['window_sha']=hashlib.sha256(raw[lo:hi,pair].tobytes()).hexdigest()
        raw[lo-1,0]=0;raw[hi,3]=0
        got=p.validate_labels([row],m,z,raw)[0]
        self.assertEqual((got['first_raw'],got['stop_exclusive'],got['first_prediction_tick']),(649,850,65))
        raw[lo,3]=0
        with self.assertRaises(ValueError):p.validate_labels([row],m,z,raw)
        row.update(probe='hard_negative',label=False,window_sha=hashlib.sha256(raw[lo:hi,pair].tobytes()).hexdigest())
        z['sustained'][k,3]=0
        self.assertEqual(p.validate_labels([row],m,z,raw)[0]['observed_low_samples'],1)
    def test_rare_classes(self):
        u=p.confusion([dict(outcome='tn',parent='a',window_sha='x'),dict(outcome='fp',parent='b',window_sha='y')])
        self.assertEqual(u['fpr']['mean'],.5);self.assertIsNone(u['fnr']['mean'])
if __name__=='__main__':
    torch.set_num_threads(1);unittest.main()
