"""Same-input CPU forwards through all six frozen actors. No rollouts or optimization."""
from policy_extract import *
import csv
import torch
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.set_grad_enabled(False)
def writecsv(name,rows):
    with (OUT/name).open('w',encoding='utf-8',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)
def model(s):
    m=torch.nn.Sequential(torch.nn.Linear(45,128),torch.nn.ELU(),torch.nn.Linear(128,128),torch.nn.ELU(),torch.nn.Linear(128,12))
    root=RUN/f'P04-dev-S7-gait-coupled-{s}'
    path=root/'update-000512.pt'
    record=json.loads((root/'receipt.json').read_bytes())
    ck=sha(path)
    assert ck==record['checkpoint']['sha256'] and record['optimizer_steps']==16384
    d=torch.load(path,map_location='cpu',weights_only=True)
    assert d['seed']==s and d['arm']=='keep_avg' and d['treatment']=='coupled' and d['update']==512
    m.load_state_dict(d['actor'],strict=True)
    return m.eval(),ck
def forward(m,x):
    with torch.inference_mode():
        return m(torch.from_numpy(np.ascontiguousarray(x))).tanh().numpy()
def target(a,neutral,bias):
    u=neutral+SCALE*a
    u[...,::3]+=bias[...,None]
    return np.clip(u,LOW,HIGH)
def foot(u):
    # Homogeneous hip-to-sphere chain, evaluated on the desired angles in the body frame.
    a,b,c=np.moveaxis(u.reshape(*u.shape[:-1],4,3),-1,0)
    sa,ca=np.sin(a),np.cos(a)
    side=np.array([1,-1,1,-1],np.float32)
    x=-.213*(np.sin(b)+np.sin(b+c))-.002*np.cos(b+c)
    z=-.213*(np.cos(b)+np.cos(b+c))+.002*np.sin(b+c)
    return x*1000,1000*(side*(.0465+.0955*ca)-sa*z),1000*(side*.0955*sa+ca*z)
def l2(x):return np.linalg.norm(x,axis=-1)
def avg(x):return x.mean(-1)
def mean2(x):return x.mean(-1)
def split(z):return mean2(z[...,:2])-mean2(z[...,2:])
def features(m,x,old,neutral,bias,sgn,seq):
    f=lambda obs:target(forward(m,obs),neutral,bias)
    u=f(x);u0=f(old)
    xx,y,z=foot(u)
    gap=split(z)
    hu=l2(u-u0)
    d=dict(front_x=mean2(xx[...,:2]),rear_x=mean2(xx[...,2:]),x=mean2(xx),
           front_z=mean2(z[...,:2]),rear_z=mean2(z[...,2:]),z_diff=gap,
           y_signed=sgn[:,None]*mean2(y),abs_y=abs(mean2(y)),spread=mean2(y*np.array([1,-1,1,-1])),
           rear_dz=abs(z[...,2]-z[...,3]),front_dz=abs(z[...,0]-z[...,1]),
           ctrl_step=hu,front_step=l2((u-u0)[...,:6]),rear_step=l2((u-u0)[...,6:]))
    # Change a single group by replacing it with the preceding observation's group.
    # No altered control is fed back into a simulator or appended to the logged history.
    for name,ch in [('hist',slice(28,40)),('phase',slice(42,44)),('gyro',slice(24,27)),('pitch',25),('cmd',slice(40,42)),('joint',slice(0,24)),('cue',44)]:
        xx0=x.copy();xx0[...,ch]=old[...,ch]
        ux=f(xx0)
        d[name+'_delta']=l2(ux-u)
        d[name+'_aligned']=((u-ux)*(u-u0)).sum(-1)/np.maximum(1e-7,hu)
        if name in ('cmd','phase','hist'):
            dx,dy,dz=foot(ux)
            d[name+'_dx']=mean2(xx-dx)
            d[name+'_dy']=sgn[:,None]*mean2(y-dy)
            d[name+'_dz']=gap-split(dz)
    for name,ch,step in [('pitch',25,.2),('roll',24,.2),('speed',40,.02)]:
        xp=x.copy();xm=x.copy()
        xp[...,ch]+=step;xm[...,ch]-=step
        up=f(xp);um=f(xm)
        px,py,pz=foot(up);mx,my,mz=foot(um)
        d[name+'_sens']=l2(up-um)/2
        d[name+'_zresponse']=(split(pz)-split(mz))/2
        d[name+'_xresponse']=mean2(px-mx)/2
        d[name+'_yresponse']=mean2(py-my)/2
    # A 0.001 rad scaled shift of the previous-action channel in the direction of the observed history increment.
    # Compare input/output in scaled rad rather than mixed actor units.
    step=(x[...,28:40]-old[...,28:40])*SCALE
    v=step/np.maximum(l2(step)[...,None],1e-8)
    xp=x.copy();xm=x.copy()
    xp[...,28:40]+=v*.001/SCALE;xm[...,28:40]-=v*.001/SCALE
    du=(f(xp)-f(xm))/.002
    d['history_gain']=l2(du)
    d['history_signed_gain']=(v*du).sum(-1)
    return d
def raw_panel(panel,nets,proofs):
    logs=[]
    for s,(m,ck) in zip(SEEDS,nets):
        with np.load(OUT/f'in-{s}-{panel}.npz') as raw:
            log=dict(raw)
        metadata=json.loads(log['meta'].item())
        assert metadata['checkpoint']==ck
        if logs:
            assert np.array_equal(log['hashes'],logs[0]['hashes'])
            assert metadata['matrix']==json.loads(logs[0]['meta'].item())['matrix']
        mask=np.arange(600)[:,None]<=log['first'][None]
        act=forward(m,log['obs'][mask])
        u=target(act,log['q0'][0,7:],log['bias'][mask])
        ma=float(abs(act-log['act'][mask]).max());mu=float(abs(u-log['ctrl'][mask]).max())
        assert ma<2e-5 and mu<2e-5,(s,panel,ma,mu)
        proofs.append(dict(seed=s,panel=panel,valid_predecision_inputs=int(mask.sum()),max_raw_error=ma,max_target_error_rad=mu,
                           matrix=metadata['matrix'],checkpoint=ck,**metadata['sha']))
        logs.append(log)
    return logs
def cases(logs,kind,panel):
    for w0,w in enumerate(K0):
        if (w<128)!=(kind=='stop'):continue
        passes=[s for s,r in enumerate(logs)if r['exchange_joint'][w0]]
        for si,l in enumerate(logs):
            failed=l['fall_late'][w0] if kind=='fall' else l['full'][w0] and not l['dense_settled'][w0]
            if not failed:continue
            assert passes and si not in passes
            ref=int(l['restart' if kind=='fall' else 'stop'][w0])
            yield dict(id=f'{SEEDS[si]}-{panel}-{w}',kind=kind,panel=panel,world=int(w),seed=SEEDS[si],origin=ref,si=si,
                   pass_seeds=' '.join(str(SEEDS[t])for t in passes),passes=passes,wi=w0,
                   side=1 if w%64<32 else -1,cmd_sha=l['hashes'][w0])
def tabulate(logs,caseset,nets,kind):
    # Each observed sequence is a fixed input. Every controller is evaluated on the identical sequence.
    edges=[-20,-10,0,10,20,30,40,50,60,70,80,90,100]if kind=='fall'else[-10,-5,0,1,3,5,8,10,13,15,20]
    keys=sorted({(c['wi'],s,c['origin'])for c in caseset for s in [c['si']]+c['passes']})
    mapping={v:i for i,v in enumerate(keys)}
    offsets=np.arange(edges[0]-1,edges[-1])
    obs=[];bias=[];sign=[]
    for w,s,k in keys:
        l=logs[s]
        assert k+offsets[-1]<=l['first'][w]
        obs.append(l['obs'][k+offsets,w])
        bias.append(l['bias'][k+offsets,w])
        sign.append(1 if K0[w]%64<32 else -1)
    x=np.array(obs);neutral=logs[0]['q0'][0,7:]
    streams=[];labels=None
    for m,_ in nets:
        d=features(m,x[:,1:],x[:,:-1],neutral,np.array(bias)[:,1:],np.array(sign),kind)
        if labels is None:labels=list(d)
        a=np.stack([d[k]for k in labels],axis=-1).astype(float)
        streams.append(np.stack([a[:,l-edges[0]:r-edges[0]].mean(1)for l,r in zip(edges,edges[1:])],axis=1))
    z=np.stack(streams,axis=0)
    assert np.isfinite(z).all()
    out=[]
    for c in caseset:
        i=c['si'];w=c['wi'];k=c['origin'];g=c['passes'];r=mapping[w,i,k]
        # FF and SF use a failed observation. FS and SS use a matched passing observation.
        FF=z[i,r]; SF=np.median(z[g,r],axis=0)
        ss=np.array([z[j,mapping[w,j,k]]for j in g]);fs=np.array([z[i,mapping[w,j,k]] for j in g])
        SS=np.median(ss,axis=0); FS=np.median(fs,axis=0)
        out.append(dict(meta={n:v for n,v in c.items()if n not in ('passes','si','wi')},
                        signals=np.stack([FF,SF,FS,SS,np.median(fs-ss,axis=0)],axis=0)))
    return dict(edges=edges,labels=labels,out=out)
def main():
    nowrite()
    nets=[model(s)for s in SEEDS]
    proofs=[];data={}
    for panel in PANELS:
        logs=raw_panel(panel,nets,proofs)
        print(panel,'error',max(p['max_raw_error']for p in proofs),max(p['max_target_error_rad']for p in proofs),flush=True)
        for kind in ['fall','stop']:
            items=list(cases(logs,kind,panel))
            print(kind,len(items),flush=True)
            t=tabulate(logs,items,nets,kind)
            z=data.setdefault(kind,dict(labels=t['labels'],edges=t['edges'],meta=[],signals=[]))
            z['meta'].extend([o['meta']for o in t['out']]);z['signals'].extend([o['signals']for o in t['out']])
    writecsv('validation.csv',proofs)
    for kind,t in data.items():
        assert len(t['meta'])==(367 if kind=='fall'else 221)
        np.savez(OUT/f'stats-{kind}.npz',edges=t['edges'],labels=t['labels'],meta=json.dumps(t['meta']),signals=t['signals'])
if __name__=='__main__':main()
