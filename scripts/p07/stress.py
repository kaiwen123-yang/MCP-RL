"""Locked diagnostic: delay the *whole* estimator input, including PD9 and clock."""
from p07.common import *
import numpy as np
import torch,time
from p07 import force
from p07.corpus import check_clock
VIEWS=('lag06','lag12','lag20','gap16','lag12_hidden','gap16_hidden')

def history(path,rev):
    root,r=complete(PREFIX+'corpus')
    check(all(sha(root/k)==v for k,v in r['files'].items()),'corpus drift')
    meta=read(root/'meta.json')
    with np.load(root/'corpus.npz') as z:
        a={k:z[k]for k in ('trial','parent','split','tick','x','pd','age','repeat')}
    ids=np.flatnonzero(a['split']==2)
    n=len(ids)
    check(n==3659,'development holdout')
    x=np.empty((n,75,39),np.float32);pd=np.empty((n,75,4),np.float32)
    age=np.empty((n,75),np.float32);repeat=np.empty((n,75),np.float32)
    got=np.zeros(n,int)
    for i in np.unique(a['trial'][ids]):
        trial=meta['trials'][int(i)]
        f=BASE/trial['source']
        check(f.resolve()==f and BASE in f.parents and sha(f/'result.json')==trial['sha256'],'provenance')
        result=read(f/'result.json');start=result['window'][0]
        z=check_clock(f,result,start)
        dest=np.flatnonzero(a['trial'][ids]==i)
        tick=a['tick'][ids[dest]]-start
        index=tick[:,None]+np.arange(-74,1)
        check(index.min()>=0 and index.max()<len(z['at']),'unavailable past')
        x[dest]=z['received'][index+65]
        pd[dest]=z['proxies'][index,4:]
        age[dest]=z['extra_age'][index]*2.
        repeat[dest]=z['source_index'][index+65]==z['source_index'][index+64]
        got[dest]+=1
    check((got==1).all()and all(np.array_equal(a[k][ids],v[:,-65:]) for k,v in
        [('x',x),('pd',pd),('age',age),('repeat',repeat)]),'packet reconstruction')
    # All seven views have the identical labels, offset and decision origin.
    np.savez_compressed(path/'past.npz',ids=ids,x=x,pd=pd,age=age,repeat=repeat)
    return dict(ok=True,n=n,parents=sorted(set(map(int,a['parent'][ids]))),original=r['dataset_sha'],
                profiles=VIEWS,simulation_steps=0,policy_updates=0)

def view(buffer,mode):
    # The PD9 proxy is computed upstream and delivered with its corresponding record.
    # Delays below are applied to that combined message, not to the physical plant.
    j=np.arange(10,75)
    base=mode.split('_')[0]
    if base=='gap16':
        src=np.minimum(j,66) # most recent 8 packets replaced by the preceding one
    elif base=='same':src=j
    else:src=j-int(base[3:])//2
    check((src<=j).all() and src.min()>=0 and len(src)==65,'time travel')
    history=buffer['x'][:,src]
    elapsed=buffer['age'][:,src]+(j-src)[None,:]*2.
    repeated=buffer['repeat'][:,src].copy()
    repeated[:,1:]=np.maximum(repeated[:,1:],np.diff(src)[None,:]==0)
    if mode.endswith('_hidden'):
        elapsed=np.zeros_like(elapsed);repeated.fill(0.)
    return (np.concatenate([history,elapsed[:,:,None]/20.,repeated[:,:,None]],axis=-1).astype('f'),
            buffer['pd'][:,src[-1]].astype('f'))

def score(path,rev,arm,seed,device='cuda'):
    torch.set_num_threads(1)
    if device=='cuda':torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    origin='final' if arm in force.ARMS else 'compare'
    task=PREFIX+f'{origin}-{arm}-{seed}'; model_path,rec=complete(task)
    if arm in force.ARMS:loader=force.load
    else:
        from p07.comparison import load as loader
    weight=model_path/'weights.pt'
    check(rec['roundtrip'] and rec['optimizer_steps']==2048 and rec['checkpoint']==sha(weight),'unverified training')
    net,cfg=loader(weight,device)
    check(cfg['arm']==arm and cfg['seed']==seed and force.digest(net)==rec['weight_digest'],'model mismatch')
    root,r=complete(PREFIX+'stress-data')
    check(r['files']['past.npz']==sha(root/'past.npz'),'changed history')
    with np.load(root/'past.npz') as z:buf=dict(z)
    d,a,splits,pairs,info=force.data('cpu')
    ids=buf['ids'];check(np.array_equal(ids,splits[2])and info['dataset']==r['original']==cfg['corpus']['dataset'],'holdout mismatch')
    base={k:t[ids].to(device)for k,t in d.items()}
    x,pd=view(buf,'same')
    check(np.array_equal(x,base['x'].cpu().numpy()) and np.array_equal(pd,base['pd'].cpu().numpy()),'reference input')
    orig=sha(model_path/'predictions.npz')
    check(orig==rec['files']['predictions.npz'],'prediction provenance')
    forecasts={};reports={};local={k:t[ids]for k,t in a.items()}
    pair=np.searchsorted(ids,pairs[2])
    chk=ids[pair];check(np.array_equal(chk,pairs[2]),'pair mapping')
    with np.load(model_path/'predictions.npz') as z:
        v={k:z[k][ids] for k in ('p_risk','p_risk_redraw','p_confirm','pre_peak','observed_time_ms','predicted_time_ms','confirm_cdf','peak_hat_N','impulse_hat_Ns','curve_mae_N')}
    # In upstream predictions.npz the observed clock is saved separately by the training job.
    for name in ('same',*VIEWS):
        t=time.perf_counter()
        x,pd=view(buf,name)
        inp=dict(base,x=torch.from_numpy(x).to(device),pd=torch.from_numpy(pd).to(device))
        y=force.predict(net,inp)
        if name=='same':
            # Batch shape changes can cause small roundoff differences.
            drift={k:float(np.max(np.abs(y[k]-v[k]))) for k in ('p_confirm','p_risk','peak_hat_N','confirm_cdf')}
            check(max(drift['p_confirm'],drift['p_risk'],drift['confirm_cdf'])<.001 and drift['peak_hat_N']<.1,'clean pass mismatch')
        scores=force.scores(y,local,np.arange(len(ids)))
        by={str(int(j)):force.scores(y,local,np.flatnonzero(local['parent']==j)) for j in np.unique(local['parent'])}
        # Compare only pairs whose delayed inputs still agree.
        i,j=pair.T
        match=(x[i]==x[j]).all((1,2))&(pd[i]==pd[j]).all(1)
        reports[name]=dict(overall=scores,by_parent=by,paired=force.contrasts(y,local,pair[match]),
                        excluded_pairs=int((~match).sum()),wall_s=time.perf_counter()-t)
        forecasts.update({name+'_'+k:y[k] for k in ('p_confirm','p_risk','peak_hat_N','impulse_hat_Ns','time_ms')})
        put(path/'live.json',dict(at=now(),phase=name,n=len(ids)))
    np.savez_compressed(path/'summary.npz',**forecasts,ids=ids)
    put(path/'scores.json',reports)
    return dict(ok=True,model=task,seed=seed,arm=arm,weight=rec['checkpoint'],drift=drift,
                views=VIEWS,n=len(ids),timestamp_mask='hidden removes age and repeat including any native age',
                reference='as recorded, including earlier wire impairment',closed_loop=False,updates=0,
                profiles='extra staleness of full upstream packet incl PD9. gap16 holds final 8 packets.',
                sample='same 3659 archived query windows, 6 S7 test parents. All results descriptive.')

if __name__=='__main__':
    if sys.argv[1]=='data':run('stress-data',history)
    else:
        arm,s=sys.argv[1:]
        run(f'aged-{arm}-{s}',score,arm,int(s))
