"""Readout regressions. No training or controller dispatch."""
import json
from pathlib import Path
import sys
import unittest
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parent/'transformers'),str(HERE.parent/'force')]
import medium_eval as ev
from medium_model import MediumForce
import transformer_eval as old

class Echo(torch.nn.Module):
    def __init__(self,h):
        super().__init__();self.h=h;self.batch=[]
    def forward(self,x,pd):
        assert not self.training and not torch.is_grad_enabled()
        assert x.shape==(len(pd),self.h,39) and len(x)<=512
        assert x.dtype==pd.dtype==torch.float32
        self.batch.append(len(x))
        assert torch.equal(x[:,:,0],pd[:,0,None]+torch.arange(-self.h,0)[None,:])
        return pd[:,:,None].expand(-1,4,3),torch.zeros(len(x),4,2)

def fixture():
    pair=[0,3];n=145
    event=dict(pair=pair,ordinal=1,lift=85,lift_ms=0,end=145,last_touch_ms=6.,truth_ms=46.,censored=False)
    meta=dict(n=n,release=85,events=[event],threshold=15.,raw_n=10*n)
    held=np.zeros((n,4),'f');held[108:,pair]=1
    return meta,held

class TestEval(unittest.TestCase):
    def test_private_protocol(self):
        self.assertEqual((old.FIRST,old.BATCH,ev.common.FIRST,ev.common.BATCH),(33,1024,65,512))
    def test_branch_boundaries(self):
        for h in (9,33,65):
            for origin in (0,10000):
                f=np.arange(origin,origin+1100,dtype='f')
                x=np.repeat(f[:,None],39,1);pd=x[:,:4].copy()
                net=Echo(h).eval()
                pred=ev.predict(net,x,pd,h,'cpu')
                self.assertEqual(net.batch,[512,512,11])
                self.assertTrue(np.isnan(pred[:65]).all())
                self.assertTrue(np.array_equal(pred[65:,:,1],pd[65:]))
    def test_no_future(self):
        x=np.ones((80,39),'f');pd=np.ones((80,4),'f')
        for method in ('teacher','student'):
            net=MediumForce(method).eval()
            a=ev.predict(net,x,pd,65,'cpu')
            y=x.copy();y[72:]=-100
            b=ev.predict(net,y,pd,65,'cpu')
            self.assertTrue(np.array_equal(a[65:73],b[65:73]))
            self.assertEqual(a.dtype,np.float32)
    def test_short_followup(self):
        meta,held=fixture()
        meta['events'][0].update(truth_ms=None,end=100,last_touch_ms=None)
        row=ev.common.timing(meta,held,held,{},'median')[0]
        self.assertEqual((row['physical_budget_ms'],row['state']),(30,'censored'))
    def test_two_clocks(self):
        m,z=fixture();force=np.zeros_like(z);force[85:]=17
        a=ev.common.timing(m,z,force,{},'median')[0]
        self.assertEqual((a['state'],a['error_ms'],a['within10_without_sustained']),('within10',-6.,True))
        z[105]=1.
        b=ev.common.timing(m,z,force,{},'median')[0]
        self.assertTrue(b['within10_before_truth'] and not b['within10_without_sustained'])
        force[85:88]=0
        c=ev.common.timing(m,z,force,{},'median')[0]
        self.assertTrue(c['within10_confirmed_and_sustained'])
        self.assertEqual((c['raw_start'],c['raw_stop_exclusive']),(879,1080))
    def test_no_lift(self):
        m,z=fixture();m['events']=[]
        self.assertEqual(ev.common.timing(m,z,z,{},'median'),[])

def cache_check(cache):
    s,t=ev.score(cache,None,'pd1',None,'cpu',1)
    assert s['roster_sha256']==ev.ROSTER
    assert s['stress']['events']['median']['within10_without_sustained']==41
    assert len(t['branches'])==198 and len(t['events'])==329
    print('verified common 65',s['roster_sha256'])

if __name__=='__main__':
    torch.set_num_threads(1)
    if len(sys.argv)==3 and sys.argv[1]=='--cache':
        cache_check(Path(sys.argv[2]));del sys.argv[1:]
    unittest.main()
