"""P03-dev-E03. Read-only map ablation on complete, paired P02 histories.
Uses joint encoders, past commands, and a rate gyro. Offline pose/force used
only for drift audits and targets. No oracle ground cells or gait flags.
"""
from pathlib import Path
import hashlib,json,os,time
import numpy as np
import torch
from torch import nn
from p03.encoder import raw,sha,rows,FLAGS,SEEDS,TARGETS,score
from p02x.resident import head,put

OUT=Path('work/p03/P03-dev-E03')
ARMS=('no_map','temporal','geometry_age','private','shift_x120','shared')
STEPS=320
def sensed(q,v,cmd,gyro,k,rolling=False):
    # Body-frame FK for the four 22 mm sphere centers from the fixed Go2 XML.
    a,b,c=np.moveaxis(q.reshape(-1,4,3),2,0)
    sign=np.array([1.,-1.,1.,-1.])
    x=np.array([.1934,.1934,-.1934,-.1934])-.213*(np.sin(b)+np.sin(b+c))-.002*np.cos(b+c)
    z=-.213*(np.cos(b)+np.cos(b+c))+.002*np.sin(b+c)
    y=sign*(.0465+.0955*np.cos(a))-np.sin(a)*z
    z=sign*.0955*np.sin(a)+np.cos(a)*z
    # A small-angle gyro z integral, not an absolute pose measurement.
    yaw=.002*np.cumsum(gyro[:,2].astype('d'))[:,None]
    foot=np.stack([x*np.cos(yaw)-y*np.sin(yaw),x*np.sin(yaw)+y*np.cos(yaw)],2)
    pd=(60*(cmd-q)-5*v).reshape(-1,4,3)
    effort=np.abs(pd[:,:,2])
    likely=np.exp(np.maximum(-12.,-(z-z.min(1,keepdims=True))/.008))*(.2+np.minimum(10.,effort))
    du=(np.diff(foot,axis=0,prepend=foot[:1])*likely[:,:,None]).sum(1)/likely.sum(1,keepdims=True)
    odom=-np.cumsum(du,0)
    xy=foot+odom[:,None,:]
    if rolling:
        # Swap registration only. The write criterion, payload, and temporal
        # arm use the original z and torque proxy, independent of XY.
        from p03.odom import estimate
        odom,_,relative,_=estimate(q,v,cmd,gyro)
        xy=relative[:,:,:2]+odom[:,None,:]
    cell=np.floor(xy/.02).astype('i')
    # Never include the most recent 650 ms in the map. The short history is
    # common to every arm. Process strictly forward in 10 ms increments.
    out=np.zeros((len(k),len(ARMS),4,8),'f')
    shared={}; private=[{} for _ in range(4)]; recent=[None]*4
    t=0
    for j,query in enumerate(k-1):
        while t<=query-325:
            for leg in range(4):
                if z[t,leg]>z[t].min()+.012 or effort[t,leg]<1.:continue
                key=tuple(cell[t,leg])
                data=(t,leg,z[t,leg],effort[t,leg],pd[t,leg,1],v[t,3*leg+2])
                shared[key]=recent[leg]=private[leg][key]=data
            t+=5
        for leg in range(4):
            u,w=cell[query,leg]
            def get(grid,offset):
                # The 3x3 neighborhood avoids making the nearest edge a discontinuity.
                return max((grid.get((u+offset+i,w+j)) for i in (-1,0,1) for j in (-1,0,1)),
                           key=lambda val:val[0] if val is not None else -1)
            hit=get(shared,0)
            for r,mem in enumerate([None,recent[leg],hit,get(private[leg],0),get(shared,6),hit]):
                if mem is None:continue
                last,owner,h,e,p,dv=mem
                assert last<=query-325
                out[j,r,leg,:5]=[1,(query-last)*.002,owner==leg,h,z[query,leg]-h]
                if r!=2:out[j,r,leg,5:]=[e,p,dv]
    return out.reshape(len(k),len(ARMS),-1),odom

def extract(rolling=False):
    rows_out=[]; inputs=[]
    for files,m in raw():
        if m['group']=='W63' or 'narrow' in m['case']:continue
        assert m['prefix'] is True
        a=np.concatenate([np.load(f)['control'] for f in files])
        k=np.arange(3100,len(a)-84,5)
        x,_,y,b,t=rows(a,3100)
        assert (np.rint(a[k,0]*500).astype(int)==t).all()
        sensor=[a[:,8:20],a[:,26:38],a[:,38:50],a[:,23:26]]
        maps,path=sensed(*sensor,k,rolling)
        # A second extraction with future and current row removed must agree.
        j=len(k)//2
        test,_=sensed(*(z[:k[j]] for z in sensor),k[:j+1],rolling)
        assert np.array_equal(test,maps[:j+1])
        drift=np.linalg.norm(path[k-1]-(a[k-1,1:3]-a[0,1:3]),axis=1)
        history=np.c_[x[:,:9].reshape(len(k),-1),sensor[2][k-1],sensor[3][k-1]]
        rows_out.append((history,maps,y,b,np.full(len(k),len(inputs))))
        inputs.append(dict(m,files=list(map(str,files)),sha256=list(map(sha,files)),n=len(k),
            drift_mm=np.percentile(1000*drift,[50,95]).tolist(),
            hit_rate=maps[:,-1,::8].mean(0).tolist(),foreign_rate=(maps[:,-1,::8]-maps[:,-1,2::8]).mean(0).tolist()))
    assert len(inputs)==24
    put(OUT/'inputs.json',inputs)
    return [torch.as_tensor(np.concatenate(a),device='cuda') for a in zip(*rows_out)],inputs

def main(rolling=False):
    global OUT
    reuse=[]
    if rolling:
        OUT=Path('work/p03/P03-dev-E04')
        prior=Path('/root/autodl-tmp/MCP-RL-p03-f61fd474c3d0/work/p03/P03-dev-E03')
        od=Path('/root/autodl-tmp/MCP-RL-p03-e5fc39d52c77/work/p03/P03-dev-OD01/summary.json')
        assert sha(od)=='15c212a21de87cac57ca0abc225cce8320fa44b0054fb51c3a679fafb1359e65'
        assert sha(Path(__file__).with_name('odom.py'))==json.loads(od.read_text())['estimator_sha256']
        assert sha(prior/'fits.json')=='5d32a18362e51f3271926229449e86db228fa3e79e152bec7842af84e39db493'
        reuse=[r for r in json.loads((prior/'fits.json').read_text()) if r['arm'] in ('no_map','temporal')]
        assert len(reuse)==18 and all(sha(prior/r['checkpoint'])==r['digest'] for r in reuse)
    assert os.environ.get('CODEX_HOOK')=='0' and os.environ.get('W61_SLOTS')
    torch.set_num_threads(1)
    OUT.mkdir(parents=True,exist_ok=False)
    meta=dict(id=OUT.name,source=head(),device=torch.cuda.get_device_name(),start=time.time(),targets=TARGETS,
              prior='E01 temporal up to 642ms + last commanded targets and gyro',**FLAGS)
    put(OUT/'status.json',dict(meta,state='extract'))
    (x,m,y,b,g),docs=extract(rolling)
    if rolling:
        assert [d['sha256'] for d in docs]==[d['sha256'] for d in json.loads((prior/'inputs.json').read_text())]
        meta.update(reused=18,control_source=str(prior),odometry=sha(od))
    allrows=[]
    for hold in (630801,630802,630803):
        test=torch.as_tensor([d['specimen']==hold for d in docs],device='cuda')
        tr=torch.where(~test[g])[0]; te=torch.where(test[g])[0]
        assert len(tr)>0 and len(te)>0
        for seed in SEEDS:
            for r,arm in enumerate(ARMS):
                if rolling and r<2:continue
                torch.manual_seed(seed)
                z=torch.cat([x,m[:,r,:]],1)
                sd,mu=torch.std_mean(z[tr],dim=0)
                z=(z-mu)/sd.clamp_min(.0001)
                net=nn.Sequential(nn.Linear(z.shape[1],192),nn.SiLU(),nn.Linear(192,128),nn.SiLU(),nn.Linear(128,16)).cuda()
                opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.001,fused=True)
                base=net[0].weight.detach().clone()
                curve=[]
                for i in range(STEPS):
                    idx=tr[torch.randint(len(tr),(1024,),device='cuda')]
                    loss=nn.functional.binary_cross_entropy_with_logits(net(z[idx]).view(-1,4,4),y[idx])
                    opt.zero_grad(set_to_none=True);loss.backward();opt.step()
                    if i in (0,79,159,319):curve.append(float(loss.detach()))
                with torch.no_grad():
                    name=f'{arm}-{seed}-{hold}'
                    p=net(z[te]).reshape(-1,4,4).sigmoid()
                    delta=float((net[0].weight-base).norm())
                    assert delta>0 and torch.isfinite(p).all() and int(opt.state[net[0].weight]['step'])==STEPS
                    fp=OUT/(name+'.pt')
                    torch.save(dict(net=net.state_dict(),optimizer=opt.state_dict(),mu=mu,sd=sd,seed=seed,arm=arm,
                        held=hold,rng=torch.cuda.get_rng_state(),inputs=sha(OUT/'inputs.json')),fp)
                    net.load_state_dict(torch.load(fp,map_location='cuda',weights_only=True)['net'])
                    assert torch.equal(net(z[te]).reshape_as(p).sigmoid(),p)
                    by_run={str(i):score(p,y[te],b[te],g[te]==i) for i in torch.where(test)[0].tolist()}
                    q=dict(arm=arm,seed=seed,hold=hold,curve=curve,delta=delta,checkpoint=fp.name,digest=sha(fp),
                           brier=score(p,y[te],b[te],slice(None))['brier'],ntrain=len(tr),ntest=len(te))
                    put(OUT/(name+'.json'),dict(q,by_run=by_run))
                    allrows.append(q)
                    put(OUT/'status.json',dict(meta,state='training',models=len(allrows),updates=STEPS*len(allrows),last=q))
    put(OUT/'fits.json',allrows)
    result=dict(meta,models=len(allrows),updates=STEPS*len(allrows),state='done',runs=len(docs),windows=len(x),
        macro_brier={a:np.mean([r['brier'] for r in allrows+reuse if r['arm']==a],0).tolist() for a in ARMS},
        drift_median_of_p50_mm=float(np.median([d['drift_mm'][0] for d in docs])),
        scope='Development rolling proxy. Odometry from joint kinematics. No formal material benefit or action selection.',passed=False)
    put(OUT/'summary.json',result)
    put(OUT/'status.json',result)
    print(json.dumps(result))
if __name__=='__main__':
    import sys
    assert sys.argv[1:]==['--rolling'], 'use frozen f61fd474c3d0 for E03'
    main(True)
