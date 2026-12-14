"""S7 causal link perturbations after the archived estimator front end.

The prior travels in the *same* packet as joint telemetry. The native sensor
perturbations, command timing, and PD9 history are retained. No label or future
sample is required by batch(). The caller supplies random numbers; reuse the
same row for matched alternatives and for the visible/hidden timing contrast.
"""
from p07.common import *
from p07.corpus import check_clock
import numpy as np
import torch

EXTRA, WINDOW = 16, 65
TOTAL = EXTRA + WINDOW
FIELDS = ('x','pd','age','repeat')
KINDS = ('clean','fixed','mixed','hidden')
VERSION = 'S7-link-81-v1'
DESIGN = dict(
    clean='Recorded arrival stream, including pre-existing delay, holds and bias.',
    fixed='Additional constant delay, uniformly 0 through 12 ticks (0 through 24 ms).',
    mixed='Equal prior probability of recorded, fixed, ramp, suffix hold, and ramp plus local hold.',
    hidden='Same packet selection as mixed. Mask both native and synthetic age/repeat features.',
    random='Columns: fixed lag, profile, ramp target, hold length, local onset, ramp start, ramp duration, hold base lag.',
    unit='One tick = 2 ms. Extra delay is bounded by 16 ticks; native age is additive.',
    repeat='Equal source stamp to previous delivered packet. First position retains prior upstream repeat.',
    sensor='Old sensor corruption retained. No independent perturbation of q, dq or gyro after computing PD9.')


def digest(x):
    return hashlib.sha256(memoryview(np.ascontiguousarray(x)).cast('B')).hexdigest()


def corpus():
    root,r=complete(PREFIX+'corpus')
    check(r['files']['corpus.npz']==r['dataset_sha']==sha(root/'corpus.npz') and
          r['files']['meta.json']==sha(root/'meta.json'),'S7 corpus digest')
    meta=read(root/'meta.json')
    with np.load(root/'corpus.npz',allow_pickle=False) as z:
        a={k:z[k]for k in ('trial','tick','split',*FIELDS)}
    check(len(a['trial'])==meta['n']==r['n'] and meta['version']=='J6-events-v1','query contract')
    return a,meta,r


def reconstruct(a,meta,ids,progress=None):
    """Gather the 81 archived arrival packets preceding each query."""
    n=len(ids)
    arr=dict(x=np.empty((n,TOTAL,39),np.float32),pd=np.empty((n,TOTAL,4),np.float32),
             age=np.empty((n,TOTAL),np.float32),repeat=np.empty((n,TOTAL),np.float32))
    got=np.zeros(n,np.int8)
    trial_id=a['trial'][ids]
    for count,i in enumerate(np.unique(trial_id),1):
        trial=meta['trials'][int(i)]
        folder=BASE/trial['source']
        check(folder.resolve()==folder and BASE in folder.parents and
              sha(folder/'result.json')==trial['sha256'],'source identity')
        result=read(folder/'result.json')
        start=result['window'][0]
        z=check_clock(folder,result,start)
        dest=np.flatnonzero(trial_id==i)
        tick=a['tick'][ids[dest]]-start
        at=tick[:,None]+np.arange(1-TOTAL,1)
        check(at.min()>=0 and at.max()<len(z['at']),'insufficient past')
        check((z['observation'][at]<a['tick'][ids[dest],None]).all(),'non-causal history')
        arr['x'][dest]=z['received'][at+65]
        arr['pd'][dest]=z['proxies'][at,4:]
        arr['age'][dest]=2*z['extra_age'][at]
        arr['repeat'][dest]=z['source_index'][at+65]==z['source_index'][at+64]
        got[dest]+=1
        if progress is not None and count%32==0:
            put(progress,dict(phase='past',at=now(),trials=count,n=int(got.sum())))
    check((got==1).all(),'missing or repeated window')
    check((arr['age']>=0).all() and (arr['age']%2==0).all(),'age units')
    stamps=2*np.arange(TOTAL)-arr['age']
    check((np.diff(stamps,axis=1)>=0).all() and
          np.array_equal(arr['repeat'][:,1:],np.diff(stamps,axis=1)==0),'packet source order')
    for key,x in arr.items():
        check(np.isfinite(x).all(),'invalid '+key)
        # Bounded memory even for the float32 packet array.
        for j in range(0,n,512):
            check(np.array_equal(x[j:j+512,-WINDOW:],a[key][ids[j:j+512]]),'65-tick drift '+key)
    return arr


def prepare(path,rev):
    torch.set_num_threads(1)
    a,meta,r=corpus()
    n=len(a['trial'])
    ids=np.arange(n)
    arr=reconstruct(a,meta,ids,path/'live.json')
    splits=[int((a['split']==s).sum())for s in range(3)]
    check(sum(splits)==n and all(splits),'split coverage')
    arrays={k:dict(shape=list(x.shape),dtype=str(x.dtype),sha=digest(x)) for k,x in arr.items()}
    dst=path/'past.npz'
    put(path/'live.json',dict(at=now(),phase='compress',n=n))
    np.savez_compressed(dst,**arr)
    with np.load(dst,allow_pickle=False)as z:
        check(set(z.files)==set(FIELDS),'missing archive fields')
        for k in FIELDS:
            v=z[k]
            check(np.array_equal(v,arr[k]) and digest(v)==arrays[k]['sha'],'array readback '+k)
    info=dict(version=VERSION,original=r['dataset_sha'],n=n,splits=splits,extra=EXTRA,
              trials=len(np.unique(a['trial'])),array=arrays,design=DESIGN,source=rev,
              order='same row index as S7 corpus in all splits',max_native_age_ms=float(arr['age'].max()))
    put(path/'meta.json',info)
    return dict(ok=True,n=n,original=r['dataset_sha'],version=VERSION,extra=EXTRA,
                arrays=arrays,splits=splits,past_sha=sha(dst),verified_ticks=WINDOW,
                closed_loop=False,simulation_steps=0,policy_updates=0)


def to_device(arr,device):
    out={k:torch.from_numpy(arr[k]).to(device)for k in FIELDS}
    out['arrival']=torch.arange(EXTRA,TOTAL,device=device,dtype=torch.long)[None,:]
    # Construct exact float32 codebook using the same arithmetic as force.data.
    max_ms=int(arr['age'].max())+2*EXTRA
    out['age_code']=torch.from_numpy(np.arange(max_ms+1,dtype=np.float32)/20.).to(device)
    return out


def pool(device):
    """All corpus rows in original order. No labels enter this buffer."""
    path,r=complete(PREFIX+'augdata')
    root,c=complete(PREFIX+'corpus')
    check(r['files']['past.npz']==r['past_sha']==sha(path/'past.npz') and
          r['files']['meta.json']==sha(path/'meta.json'),'augmentation digest')
    meta=read(path/'meta.json')
    check(meta['original']==r['original']==c['dataset_sha']==c['files']['corpus.npz'] and
          meta['n']==r['n']==c['n'] and meta['array']==r['arrays'] and
          meta['version']==r['version']==VERSION and meta['design']==DESIGN,'augmentation binding')
    with np.load(path/'past.npz',allow_pickle=False)as z:
        check(set(z.files)==set(FIELDS),'augmentation fields')
        arr={k:z[k] for k in FIELDS}
    for k,x in arr.items():
        ref=r['arrays'][k]
        check(x.dtype==np.float32 and list(x.shape)==ref['shape'] and
              x.shape[:2]==(r['n'],TOTAL) and digest(x)==ref['sha'],'stored '+k)
    out=to_device(arr,device)
    out.update(original=r['original'],n=r['n'],past_sha=r['past_sha'])
    return out


def schedule(arrival,random,kind):
    """Extra transmission stage. Nondecreasing arrival indices, no time travel."""
    def pick(col,n):
        return (random[:,col:col+1]*n).long().clamp(0,n-1)
    if kind=='clean':
        return arrival.expand(len(random),-1)
    lag=pick(0,13)
    if kind=='fixed':
        return arrival-lag
    mode=pick(1,5)
    t=arrival-EXTRA
    length=16+pick(6,25)               # 16..40 ticks, so lag grows by <=1 per tick
    elapsed=torch.minimum((t-pick(5,25)).clamp_min(0),length)
    end=pick(2,13)
    ramp=(lag*(length-elapsed)+end*elapsed)//length
    # A held packet carries all its original telemetry, prior and source clock.
    width=1+pick(3,12)
    base=pick(7,5)
    tail=torch.minimum(arrival,EXTRA+WINDOW-1-width)-base
    # Keep the ramp in [0,8] for an additional hold of <=8 ticks.
    first=1+pick(4,56)
    ramp_src=arrival-(ramp*2//3)
    held=ramp_src.gather(1,first-1)
    local=torch.where((t>=first)&(t<first+1+pick(3,8)),held,ramp_src)
    return torch.where(mode==0,arrival,torch.where(mode==1,arrival-lag,
           torch.where(mode==2,arrival-ramp,torch.where(mode==3,tail,local))))


def batch(buffer,indices,random,kind):
    """Return x[B,65,41], pd[B,4] on-device, no random draws or host transfers."""
    check(kind in KINDS and indices.ndim==1 and indices.dtype in (torch.int32,torch.int64)
          and random.shape==(len(indices),8) and random.dtype==torch.float32
          and random.device==indices.device==buffer['x'].device,'augmentation input contract')
    j=buffer['arrival']
    src=schedule(j,random,kind)
    ix=indices.long()
    hist=buffer['x'][ix[:,None],src]
    pd=buffer['pd'][ix,src[:,-1]]
    if kind=='hidden':
        clock=hist.new_zeros((len(ix),WINDOW,2))
    else:
        ms=buffer['age'][ix[:,None],src].long()+2*(j-src)
        stamps=j*2-ms
        first=buffer['repeat'][ix,src[:,0]].unsqueeze(1)
        held=torch.cat((first,(stamps[:,1:]==stamps[:,:-1]).float()),1)
        clock=torch.stack((buffer['age_code'][ms],held),2)
    return torch.cat((hist,clock),2),pd


if __name__=='__main__':
    check(sys.argv[1:]==['prepare'],'usage: -m p07.augment prepare')
    run('augdata',prepare)
