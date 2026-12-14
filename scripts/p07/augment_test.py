"""CPU-only in-memory checks on recorded query windows. No file writes."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import numpy as np
import torch
from p07 import augment as aug


def test():
    torch.set_num_threads(1)
    a,m,_=aug.corpus()
    # Check the original and pre-impaired source paths across all three splits.
    chosen=[]
    for i in range(3):
        group=np.flatnonzero(a['split']==i)
        chosen.extend(group[:4])
        chosen.append(group[a['age'][group].max(1).argmax()])
        chosen.append(group[-1])
    ids=np.unique(chosen)
    arr=aug.reconstruct(a,m,ids)
    b=aug.to_device(arr,'cpu')
    rng=np.random.default_rng(20261214)
    r=torch.from_numpy(rng.random((4096,8),dtype=np.float32))
    r[:50,1]=torch.arange(50).remainder(5).float()/5+.01
    r[:5,[0,2,3,4,5,6,7]]=1.
    r[5:10,[0,2,3,4,5,6,7]]=0.
    idx=torch.arange(len(r))%len(ids)
    for kind in aug.KINDS:
        src=aug.schedule(b['arrival'],r,kind).numpy()
        assert src.shape==(len(r),65)
        lag=np.arange(16,81)-src
        assert lag.min()>=0 and lag.max()<=16 and np.min(np.diff(src,axis=1))>=0
        if kind=='fixed':
            assert np.all(lag==np.minimum(12,(r[:,:1].numpy()*13).astype(int)))
        if kind=='clean':
            assert lag.max()==0
        ix=idx[:60]
        x,p=aug.batch(b,ix,r[:60],kind)
        assert x.shape==(len(ix),65,41) and p.shape==(len(ix),4)
        for n,k in enumerate(ix.numpy()):
            j=src[n]
            assert np.array_equal(x[n,:,:39].numpy(),arr['x'][k,j])
            assert np.array_equal(p[n].numpy(),arr['pd'][k,j[-1]])
            if kind!='hidden':
                stamp=2*j-arr['age'][k,j]
                ages=(2*np.arange(16,81)-stamp).astype(np.float32)/20.
                assert np.array_equal(x[n,:,39].numpy(),ages)
                assert np.array_equal(x[n,1:,40].numpy(),stamp[1:]==stamp[:-1])
            if kind=='clean':
                assert np.array_equal(x[n,:,40].numpy(),a['repeat'][ids[k]])
                assert np.array_equal(p[n].numpy(),a['pd'][ids[k],-1])
        if kind=='mixed':
            observed=x,p
            assert lag.max()==16
        if kind=='hidden':
            assert torch.equal(observed[0][:,:,:39],x[:,:,:39]) and torch.equal(observed[1],p)
            assert torch.count_nonzero(x[:,:,39:])==0
    print('real windows',len(ids),'original max age',float(arr['age'].max()),
          'ms, tested schedules per profile',len(r))


if __name__=='__main__':
    test()
