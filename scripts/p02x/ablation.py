"""Decision-time RR information controls on P01/rv3. All channels are simulator proxies."""
import json, math
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from .resident import DATA,read
from .storage import check
from .ladder import sha

def histories(t):
    # Four independent writes per completed 2 ms tick. Query before write.
    p=t[:,1:13].reshape(-1,4,3);f=t[:,15:25:3];v=t[:,25:37].reshape(-1,4,3)
    bank={};private={};rows=[]
    for j,x in enumerate(p):
        key=tuple(np.floor(x[3,:2]/.02).astype(int))
        def lookup(d,k):
            u,a,age,h=d.get(k,(0.,0.,-2000.,0.))
            return [u,a,min(4.,(j-age)*.002),h]
        full=lookup(bank,key);own=lookup(private,key);neighbor=lookup(bank,(key[0]+1,key[1]))
        wrong=lookup(bank,(key[0]+3,-key[1]-1))
        rows.append([*f[j],*v[j,3],*x[3],*full,*own,*neighbor,*wrong])
        for leg in range(4):
            if f[j,leg]<1:continue
            k=tuple(np.floor(x[leg,:2]/.02).astype(int))
            for d in ([bank,private] if leg==3 else [bank]):
                u,a,_,_=lookup(d,k)
                d[k]=(u+.002*f[j,leg],a+.002*v[j,leg,0]*f[j,leg],j,x[leg,2])
    return np.asarray(rows,np.float32)

def fold(mat):
    import torch
    torch.set_num_threads(1)
    fol=DATA/'artifacts/L3_paths'
    summary=read(DATA/'L3_paths.json')
    arrays=[];labels=[]
    for r in summary['rows']:
        if r.get('samples')!=10000:continue
        f=fol/(r['name']+'.npz')
        check(sha(f)==r['sha256'],'trace changed')
        with np.load(f) as data:x=histories(data['trace'][9::10])
        labels.append(r['name'].split('_')[1].split('-')[0])
        arrays.append(x)
    x=np.stack(arrays)
    train=np.array(labels)!=mat
    # Identical counts, architecture and seed for every arm. Padding keeps capacity fixed.
    base=x[:,:,:7]
    groups={'private':[14,15],'shared':[10,11],'neighbor':[18,19],'permuted':[22,23],'no_load':[],
            'reverse':[10,11]}
    out={}
    for depth in (False,True):
        for name,cols in groups.items():
            z=np.zeros((*base.shape[:2],12),np.float32);z[:,:,:7]=base
            if depth:z[:,:,7:10]=x[:,:,[9,12,13]]
            if cols:z[:,:,10:]=x[:,:,cols]
            if name=='reverse':z[:,:,11]*=-1
            mu=z[train].mean((0,1));sd=np.maximum(z[train].std((0,1)),1.e-5)
            xx=torch.from_numpy((z-mu)/sd)
            target=torch.from_numpy(x[:,4:,3]-x[:,:-4,3])/50.
            torch.manual_seed(63091)
            gru=torch.nn.GRU(12,12,batch_first=True)
            head=torch.nn.Linear(12,1)
            opt=torch.optim.Adam([*gru.parameters(),*head.parameters()],lr=.008)
            # Independent non-overlapping chunks, no look-ahead during normalization.
            def forward(i):
                a=xx[i,:980].reshape(-1,35,12)
                return head(gru(a)[0]).reshape(-1,980)
            for _ in range(12):
                err=forward(train)-target[train,:980]
                loss=err.square().mean();opt.zero_grad();loss.backward();opt.step()
            with torch.no_grad():
                pred=torch.clamp(torch.from_numpy(x[~train,:980,3])+50*forward(~train),min=0)
                error=(pred-torch.from_numpy(x[~train,4:984,3])).abs().numpy()
                out[('depth_' if depth else 'blind_')+name]=dict(mae_N=float(error.mean()),
                      by_world_mae_N=error.mean(1).tolist(),worlds=int((~train).sum()))
    return mat,out
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:result=dict(pool.map(fold,['630801','630802','630803']))
    print(json.dumps(dict(ok=True,horizon_ms=8,rows=result,science_gate=False,
        scope='simulator proxy, equal GRU capacity, held material, 7 to 9 s only, no pre-7 s write access'),allow_nan=False))
