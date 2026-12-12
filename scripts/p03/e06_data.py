"""P03-dev E06: freeze sensor-only maps first, then evaluate their addresses."""
from pathlib import Path
import json,time,os,hashlib
import numpy as np
from scipy.spatial import cKDTree
from p02x.resident import head,put,read,FLAGS
from p03.encoder import sha,LAGS
from p03.odom import estimate,geometry
from p03.map_readout import sensed
OUT=Path('work/p03/P03-dev-E06-data')
B=Path('/root/autodl-tmp')
E03=B/'MCP-RL-p03-f61fd474c3d0/work/p03/P03-dev-E03'
E04=B/'MCP-RL-p03-edcf2e5c85fb/work/p03/P03-dev-E04'
KEYS=('old','rolling','support','near','private','shift','old_xy_support','old_gate_near','temporal')
def public(q,v,cmd,gyro,k):
    fk,_=geometry(q)
    z=fk[:,:,2]
    yaw=.002*np.cumsum(gyro[:,2].astype('d'))[:,None]
    x,y=fk[:,:,0],fk[:,:,1]
    foot=np.stack([x*np.cos(yaw)-y*np.sin(yaw),x*np.sin(yaw)+y*np.cos(yaw)],2)
    pd=(60*(cmd-q)-5*v).reshape(-1,4,3)
    eff=np.abs(pd[:,:,2])
    likely=np.exp(np.maximum(-12.,-(z-z.min(1,keepdims=True))/.008))*(.2+np.minimum(10.,eff))
    du=(np.diff(foot,axis=0,prepend=foot[:1])*likely[:,:,None]).sum(1)/likely.sum(1,keepdims=True)
    old=foot-np.cumsum(du,0)[:,None,:]
    od,_,rel,gate=estimate(q,v,cmd,gyro)
    roll=rel[:,:,:2]+od[:,None,:]
    cells=[np.floor(a/.02).astype(int) for a in (old,roll)]
    low=(z<=z.min(1,keepdims=True)+.012)&(eff>=1.)
    # Flattening source into 4*t+leg keeps exact time, leg and miss separate.
    ptr=np.full((len(k),len(KEYS),4),-1,dtype=np.int32)
    hist=np.c_[np.concatenate([q,v],1)[k[:,None]-LAGS[:9]].reshape(len(k),-1),cmd[k-1],gyro[k-1]]
    grids=[{} for _ in range(4)]; per=[{} for _ in range(4)]; recent=[-1]*4
    writes=np.zeros((4,3),dtype=int)
    t=0
    def find(grid,cell,offset=0,near=False):
        u,w=cell
        pool=[grid.get((u+offset+i,w+j)) for i in (-1,0,1) for j in (-1,0,1)]
        if near:
            return min((h for h in pool if h is not None),
                key=lambda h:np.linalg.norm(roll[h//4,h%4]-roll[query,l]),default=-1)
        return max((h for h in pool if h is not None),key=lambda h:h//4,default=-1)
    for j,query in enumerate(k-1):
        while t<=query-325:
            for leg in range(4):
                key=4*t+leg
                for r,g in enumerate(grids):
                    if not (low if r<2 else gate)[t,leg]:continue
                    address=tuple(cells[r%2][t,leg])
                    writes[r,0]+=1;writes[r,1]+=int(address in g)
                    g[address]=key
                    if r==3:per[leg][address]=key
                    if r==1:recent[leg]=key
            t+=5
        for l in range(4):
            c,d=cells[0][query,l],cells[1][query,l]
            ptr[j,:,l]=(find(grids[0],c),find(grids[1],d),find(grids[3],d),find(grids[3],d,near=True),
                find(per[l],d),find(grids[3],d,6),find(grids[2],c),find(grids[1],d,near=True),recent[l])
    writes[:,2]=list(map(len,grids))
    stamp,leg=np.divmod(ptr,4)
    valid=ptr>=0
    age=k[:,None,None]-1-stamp
    assert np.all(age[valid]>=325) and np.all(stamp[valid]%5==0)
    maps=np.stack([valid,age*.002,leg==np.arange(4),z[stamp,leg],z[k-1,None,:]-z[stamp,leg],
                   eff[stamp,leg],pd[stamp,leg,1],v[stamp,leg*3+2]],axis=-1).astype('f')
    maps[~valid]=0
    # Public approximate swing/stance strata for training-fold donor matching.
    phase=(gate[k-1].astype('i')*2+(v[k-1,2::3]>0)).astype('i')
    return dict(history=hist,ptr=ptr,maps=maps,phase=phase,k=k),writes

def revisit(xy,force,soft,k,h):
    # Offline only. Eligible source is ANY prior foreign foot, independent of
    # the estimated support gate or learned retrieval. No target force cutoff.
    t,l=np.where(soft & (force>=1))
    result=np.zeros((len(k),4),bool)
    for j in range(4):
        use=l!=j
        ts=t[use];src=xy[ts,l[use]]
        if not len(ts):continue
        dest=xy[k+h,j]
        # Bin by geometric location to avoid repeated searches in stance.
        tree=cKDTree(src)
        for i in np.flatnonzero(soft[k+h,j]):
            ix=tree.query_ball_point(dest[i],np.sqrt(.001),p=np.inf,return_sorted=False)
            if not ix:continue
            ix=np.asarray(ix);ix=ix[ts[ix]<=k[i]-1-325]
            area=np.maximum(0,np.sqrt(.001)-abs(src[ix]-dest[i])).prod(1)/.001
            result[i,j]=bool((area>=.20).any())
    return result

def labels(a,obs):
    k=obs['k'];ptr=obs['ptr']
    f=a[:,76:86:3];mask=a[:,106:110]>0
    xy=a[:,62:74].reshape(-1,4,3)[:,:,:2]
    assert np.isfinite(f).all()
    y=[];rev=[];target_soft=[]
    for h in (20,80):
        y.extend([f[k+h]>1,np.stack([f[k+h+j]>10 for j in range(5)]).all(0)])
        rev.append(revisit(xy,f,mask,k,h))
        target_soft.append(mask[k+h])
    y=np.stack(y,1);rev=np.stack(rev,1)
    calls=y[:,3]&mask[k+80]
    d={}
    for j,key in enumerate(KEYS):
        p=ptr[:,j];t,l=np.divmod(p,4)
        known=p>=0;foreign=known&(l!=np.arange(4))
        loaded=(f[t,l]>=1)&mask[t,l]
        overlap=np.maximum(0,np.sqrt(.001)-abs(xy[t,l]-xy[k+80])).prod(-1)/.001
        u=np.unique(p[foreign]);st,sl=np.divmod(u,4)
        d[key]=dict(hit=int(known.sum()),foreign_all=int(foreign.sum()),unique=len(u),
            positive_unique=int((f[st,sl]>=1).sum()),positive_all=int((foreign&(f[t,l]>=1)).sum()),
            any=int((known&calls).sum()),foreign=int((foreign&calls).sum()),
            source=int((foreign&calls&loaded).sum()),geo20=int((foreign&calls&(overlap>=.20)).sum()),
            effective=int((foreign&calls&loaded&(overlap>=.20)).sum()))
    base=np.stack([f[k-1]>1,f[k-1]>10]*2,1)
    return dict(y=y.astype('f'),transition=y!=base,revisit=rev,soft=np.stack(target_soft,1)),d,int(calls.sum())

def main():
    assert os.getenv('W61_SLOTS') and os.environ['CODEX_HOOK']=='0'
    OUT.mkdir(parents=True,exist_ok=False)
    assert sha(E03/'inputs.json')=='f3b8a54db6903bd5a97bcf6c639f862b76b1263db93eb41f5bc01a1e145c5d6a'
    assert sha(E04/'inputs.json')=='a88ab16f7c890556f2a858b9fbbe2b8f530c536e613ae7a6a04639f846a821a1'
    docs=read(E04/'inputs.json')
    assert len(docs)==24 and [d['sha256'] for d in docs]==[d['sha256'] for d in read(E03/'inputs.json')]
    meta=dict(id=OUT.name,source=head(),started=time.time(),keys=KEYS,formal=False,**FLAGS)
    put(OUT/'issued.json',meta)
    audit=[];allrows=[]
    for n,doc in enumerate(docs):
        files=list(map(Path,doc['files']))
        assert [sha(f) for f in files]==doc['sha256'] and doc['prefix'] is True
        a=np.concatenate([np.load(f)['control'] for f in files])
        k=np.arange(3100,len(a)-84,5)
        assert np.all(np.rint(a[:,0]*500)==np.arange(len(a))) and len(k)==doc['n']
        channels=[a[:,j:s].copy() for j,s in [(8,20),(26,38),(38,50),(23,26)]]
        obs,writes=public(*channels,k)
        mid=len(k)//2
        cut,_=public(*(x[:k[mid]] for x in channels),k[:mid+1])
        for key in obs:assert np.array_equal(cut[key],obs[key][:mid+1]),key
        prior,_=sensed(*channels,k,True)
        assert np.array_equal(prior[:,5],obs['maps'][:,1].reshape(len(k),-1))
        assert np.array_equal(prior[:,1],obs['maps'][:,8].reshape(len(k),-1))
        lab,address,calls=labels(a,obs)
        audit.append(dict(case=doc['case'],parent=doc['parent'],specimen=doc['specimen'],n=len(k),calls=calls,
                          attempts_overwrites_cells=writes.tolist(),address=address))
        allrows.append(dict(**obs,**lab,run=np.full(len(k),n,dtype='i')))
        put(OUT/'status.json',dict(meta,state='extract',completed=n+1))
    z={key:np.concatenate([d[key] for d in allrows]) for key in allrows[0]}
    np.savez(OUT/'data.npz',**z)
    totals={key:{s:sum(r['address'][key][s] for r in audit) for s in audit[0]['address'][key]} for key in KEYS}
    calls=sum(r['calls'] for r in audit)
    match=[totals[key]['effective'] for key in ['old','rolling','support','near']]==[83,167,5881,6369]
    diff=[r['address']['support']['effective']-r['address']['rolling']['effective'] for r in audit]
    assert len(z['k'])==40656
    summary=dict(meta,state='done',runs=24,windows=len(z['k']),calls=calls,matched=bool(match and calls==73170),
                 improved=sum(x>0 for x in diff),tied=diff.count(0),address=totals,inputs=sha(E04/'inputs.json'),
                 data_sha256=sha(OUT/'data.npz'),finished=time.time(),revisit=z['revisit'].sum((0,2)).tolist())
    put(OUT/'audit.json',audit);put(OUT/'summary.json',summary);put(OUT/'status.json',summary)
    print(json.dumps(summary),flush=True)
if __name__=='__main__':main()
