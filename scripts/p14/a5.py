"""A5. Is a new measurement informative about a *fixed* natural continuation?"""
from .common import *
from . import b4_table as tab,j4,j4_core as core,s
import numpy as np
import hashlib

LABEL='P14A5'
PREFIX='P04-dev-PX14A5-'
D=W/LABEL
PLAN=ROOT/'experiments/terrain_memory/p14/a5-protocol.json'
REG=PLAN.with_name('a5.json')
CFG=read(PLAN)
SCOPE=CFG['scope']
GPU=False
TRAIN,VAL=[range(*CFG[n])for n in ('train','validation')]
BLOCK=CFG['group']
TARGETS=CFG['targets']
RECEIVERS=CFG['receivers']
MODELS=CFG['models']
FIT=PREFIX+'observer'
END=PREFIX+'summary'


def groupkey(i):return PREFIX+'read-'+str(i)
def blocks(ids):return range(ids.start,ids.stop,BLOCK)


def build():
    rows={}
    for i in blocks(TRAIN):add(rows,groupkey(i),'report',['read',i],0,ram=2,disk=1)
    add(rows,FIT,'report',['fit'],0,list(rows),ram=2,disk=1)
    for i in blocks(VAL):add(rows,groupkey(i),'report',['read',i],0,[FIT],ram=2,disk=1)
    add(rows,END,'summary',['summary'],0,list(rows),ram=2,disk=1)
    return rows


def load(write=False):return registry(sys.modules[__name__],write)
def binding():return dict(plan_hash=sha(PLAN),source_tree=sha(j4.REG),upstream=tab.REV)
def verify(t):check(t==dict(t,**binding()),'A5 binding')


def await_inputs(t):
    b=read(tab.DATES/'boundary.json')
    check(t['upstream']==b['source']==CFG['J4']and t['source_tree']==b['registry'],'J4 version')
    check(TRAIN==core.TRAIN and VAL==core.VAL and not (set(TRAIN)|set(VAL))&set(core.TEST),'splits')
    check(core.PRE==[0,3,7]and core.CFG['profiles']==['nominal','rate','layer','combined'],'inputs')
    check(core.FEATURES==199 and len(TRAIN)==96 and len(VAL)==32 and BLOCK==16,'dimensions')


def priority(r):return r['args']
def admit(r,active,tasks,rows):
    if active:return False
    if r['args'][0]!='read':return True
    j=r['args'][1]
    return all((tab.DATES/'accepted'/(j4.job(i,h)+'.json')).is_file()
        for i in range(j,j+BLOCK)for h in range(4))


def target(path,r,h):
    """One counterfactual target, including when no new packet reaches the actor."""
    check(r['field']==h and r['pre']==r['assigned_post']==0,'passive target')
    check(sha(path)==r['trajectory_sha256'],'passive receipt')
    f=r['watch'];t=r['decision']
    y=[float(h in (1,3)),float(h in (2,3)),None,None,None]
    if t<0:return y
    check(f in (0,1) and t==r['event']+4,'sensor clock')
    with np.load(path)as d:
        checks,patch,loads=d['checks'],d['patch'],d['loads']
        check(len(checks)==len(loads)==len(patch)==r['ticks'],'trace axes')
        if t+40<=len(checks):
            # log1p of cumulative slip per 5 mm, log1p of absolute depth per mm.
            y[2]=float(np.log1p(max(0.,float(np.sum(checks[t:t+40,5],dtype='f8')))/.005))
            y[4]=float(np.log1p(max(0.,float(np.max(patch[t:t+40,f])))/.001))
        if t+10<=len(loads):
            y[3]=float(loads[t:t+10,[f,3-f]].mean(0,dtype='f8').min())
    return y


def extract(i,h):
    rows,(x,_,_,_,legal,_)=tab.read_tree(i,h)
    old=rows[0];link=tab.UP/j4.job(i,h)/(old['saved_as']+'.npz')
    # All targets have this same source, never an active arm's own future.
    v=target(link,old,h)
    check(all(a['event']==old['event'] for a in rows),'arm identity')
    p=[rows[6*j]for j in range(3)]
    check(np.isfinite(x).all() and np.array_equal(x[:,0:100],np.broadcast_to(x[0,:100],(3,100))),'past')
    rec=dict(parent=i,field=h,speed=old['speed'],profile=old['profile'],time=old['event'],
        watch=old['watch'],natural_exposure=bool(old.get('contact_on_strip',False)),
        labels=v,valid=legal.tolist(),passive_sha256=old['trajectory_sha256'],
        feature_digests=[a['actor_hash'] for a in p],job=j4.job(i,h),
        pulses=[int(a.get('stimulated_ticks',0))for a in p],
        normal_impulse=[a.get('prior_impulse_Ns')for a in p],
        physical_force=[a.get('physical_force')for a in p])
    return rec,x


def collect(out,j):
    rows=[];packets=[];missing=[];entries=[]
    for i in range(j,j+BLOCK):
        prior=tab.signed(j4.entry(i))
        if not prior['entered']:missing.append(i);continue
        entries.append(prior['state'])
        for h in range(4):
            row,x=extract(i,h)
            packets.append(x);rows.append(row)
    f=out/'packets.npz'
    np.savez_compressed(f,x=np.asarray(packets,dtype='f8').reshape(-1,3,core.FEATURES))
    return dict(rows=rows,entries=entries,missing=missing,packets=sha(f),first=j)


def join(ids):
    rows=[];parts=[];entries=[];missing=[]
    for k in blocks(ids):
        key=groupkey(k);record=s.get(key)
        f=W/key/'packets.npz'
        check(record['first']==k and sha(f)==record['packets'],'A5 source')
        with np.load(f)as d:v=d['x']
        for r,x in zip(record['rows'],v):
            check(r['feature_digests']==[core.hash_array(z)for z in x],'feature identity')
        check(len(record['rows'])==len(v),'panel length')
        rows.extend(record['rows']);parts.append(v);entries.extend(record['entries']);missing.extend(record['missing'])
    check(len(entries)==len(set(entries))and len(entries)+len(missing)==len(ids),'input states')
    check([(v['parent'],v['field'])for v in rows]==[(i,h)for i in ids if i not in missing for h in range(4)],'assignment')
    check(len(rows)>0,'no labels')
    return rows,np.concatenate(parts),entries,missing


def channels(x):
    n=len(x)
    check(x.shape==(n,3,199) and np.isfinite(x).all(),'input shapes')
    check(np.array_equal(x[:,:,:100],np.repeat(x[:,:1,:100],3,axis=1)),'same past')
    old=x[:,0,:100]
    toe=old[:,99].astype(int)
    check(np.all((toe==0)|(toe==1)),'front toe')
    output=[old.copy()]
    # Do not use hidden membership, controls beyond the active phase, effort truth or scores.
    for prior in range(3):
        first=x[:,prior,100:148];last=x[:,prior,148:196]
        features=[old,first,last,last-first]
        for packet in (first,last):
            for f in (toe,3-toe):
                idx=np.arange(n)
                normal=packet[idx,4+f];vel=packet[idx,39+f]
                forces=packet[:,23:35].reshape(n,4,3)[idx,f]
                ratio=np.linalg.norm(forces[:,:2],axis=1)/np.maximum(15.,normal)
                features.extend([forces,np.column_stack([normal,vel,ratio,normal*vel])])
        output.append(np.column_stack(features))
    return output


def kernel(a,b,model):
    dot=a@b.T/a.shape[1]
    if model=='linear':return dot
    check(model=='hybrid','kernel')
    distance=np.maximum(0.,(a*a).mean(1)[:,None]+(b*b).mean(1)[None,:]-2*dot)
    return dot+np.exp(-.5*distance)


def state(x,y):
    n=len(y)
    check(x.ndim==2 and y.shape==(n,)and len(x)==n and n>0 and np.isfinite(y).all(),'fit sample')
    center=x.mean(0);scale=np.maximum(x.std(0),1.e-4)
    z=np.clip((x-center)/scale,-6.,6.)
    mu=np.mean(y)
    p=dict(center=center,scale=scale,z=z,mu=np.array([mu]))
    for model in MODELS:
        H=kernel(z,z,model)+CFG['lambda']*np.eye(n)
        p[model]=np.linalg.solve(H,y-mu)
        check(np.max(np.abs(H@p[model]-(y-mu)))<1.e-7,'solve')
    return p


def predict(m,x,k,name):
    z=np.clip((x-m['center'])/m['scale'],-6.,6.)
    pred=kernel(z,m['z'],name)@m[name]+m['mu'][0]
    return np.clip(pred,0.,1.) if k<2 else np.maximum(pred,0.)


def fit_models(x,y,available):
    check(available.shape==(len(x),3) and y.shape==(len(x),len(TARGETS)),'labels')
    params={};sizes={}
    for j,feature in enumerate(channels(x)):
        for k in range(len(TARGETS)):
            keep=np.isfinite(y[:,k])
            if j:keep=keep & available[:,j-1]
            name=f'r{j}y{k}_'
            sizes[name]=int(keep.sum())
            if not keep.any():continue
            block=state(feature[keep],y[keep,k])
            for key,v in block.items():params[name+key]=v
    return params,sizes


def readout(params,x,legal):
    result=np.full((len(x),len(MODELS),4,len(TARGETS)),np.nan)
    mean=[]
    for j,feature in enumerate(channels(x)):
        for k in range(len(TARGETS)):
            name=f'r{j}y{k}_'
            p={key[len(name):]:v for key,v in params.items()if key.startswith(name)}
            if not j:
                mean.append(float(p['mu'][0])if p else None)
            elif not p:
                result[:,:,j,k]=result[:,:,0,k]
                continue
            if not p:continue
            for h,model in enumerate(MODELS):
                pred=predict(p,feature,k,model)
                if j:pred=np.where(legal[:,j-1],pred,result[:,h,0,k])
                result[:,h,j,k]=pred
    return result,mean

def matrices(rows):
    return np.asarray([v['labels']for v in rows],dtype='f8'),np.asarray([v['valid']for v in rows],bool)


def train(out):
    rows,x,entries,missing=join(TRAIN)
    y,available=matrices(rows)
    params,sizes=fit_models(x,y,available)
    # Identical training matrices for different heads get one stored object.
    blobs={};keys={}
    for k,q in params.items():
        check(q.dtype==np.float64,'weight dtype')
        key='h'+hashlib.sha256(str(q.shape).encode()+q.tobytes()).hexdigest()
        blobs[key]=q;keys[k]=key
    file=out/'frozen.npz'
    np.savez_compressed(file,**blobs)
    return dict(weights=sha(file),entries=entries,missing=missing,sizes=sizes,keys=keys,
        parents=sorted({r['parent']for r in rows}),training_items=len(rows))


def evaluation(rows,pred,mean):
    from . import motion_stats as st
    contrasts=[];scores=[]
    for h,model in enumerate(MODELS):
        for k,label in enumerate(TARGETS):
            if mean[k]is None:continue
            for group in ['all','valid_all','natural_strip','natural_outside']:
                select=[i for i,q in enumerate(rows)if q['labels'][k]is not None and (
                    group=='all'or (group=='valid_all'and all(q['valid']))or
                    (group=='natural_strip'and q['natural_exposure'])or
                    (group=='natural_outside'and not q['natural_exposure']))]
                if not select:continue
                block='/'.join([model,label,group])
                parents=[rows[i]['parent']for i in select]
                err={}
                y=np.array([rows[i]['labels'][k]for i in select])
                for j,name in enumerate(RECEIVERS+['constant']):
                    p=pred[select,h,j,k]if j<4 else np.full(len(y),mean[k])
                    check(np.isfinite(p).all(),'estimates')
                    error=p-y
                    err[name]=error**2
                    grouped=[np.mean(err[name][np.asarray(parents)==i])for i in sorted(set(parents))]
                    scores.append(dict(group=group,model=model,target=label,receiver=name,parents=len(grouped),
                        examples=len(error),observed_mean=float(y.mean()),predicted_mean=float(p.mean()),
                        mse=float(np.mean(grouped)),pooled_mse=float(np.mean(error**2)),
                        pooled_mae=float(np.mean(np.abs(error)))))
                for a,b in [('passive','past'),('normal','passive'),('traction','passive'),('traction','normal'),
                            ('normal','past'),('traction','past'),('past','constant'),('passive','constant')]:
                    changes={}
                    for i,v in zip(parents,err[a]-err[b]):changes.setdefault(i,[]).append(float(v))
                    test=st.paired_values(changes,len(parents),'squared_error',a,b,block,'defined natural target')
                    contrasts.append(test)
    return scores,contrasts


def assess(out):
    a=s.get(FIT);f=W/FIT/'frozen.npz'
    check(sha(f)==a['weights']and set(a['parents'])<=set(TRAIN),'fit provenance')
    with np.load(f)as values:params={k:values[v]for k,v in a['keys'].items()}
    rows,x,entries,missing=join(VAL)
    check(not set(a['entries'])&set(entries),'no reused entry')
    y,valid=matrices(rows)
    pred,mean=readout(params,x,valid)
    scores,contrasts=evaluation(rows,pred,mean)
    dest=out/'readout.npz'
    np.savez_compressed(dest,predictions=pred,mean=np.asarray(mean,dtype='f8'))
    status=dict(rows=len(rows),parents=len(entries),unavailable=(~valid).sum(0).tolist(),
               exposed=sum(q['natural_exposure']for q in rows),missing=missing,missing_target=(~np.isfinite(y)).sum(0).tolist())
    primary=[q for q in contrasts if q['block']=='hybrid/log_slip80/all'and q['arm']=='traction'and q['reference']=='passive']
    check(len(primary)<=1,'one primary')
    return dict(scores=scores,contrasts=contrasts,predictions=sha(dest),summary=status,weights=a['weights'],
               primary=primary[0]if primary else None,formal=False,policy_use=False)


def run(out,row,rev):
    task,*args=row['args']
    if task=='read':obj=collect(out,*args)
    elif task=='fit':obj=train(out)
    elif task=='summary':obj=assess(out)
    else:raise ValueError(task)
    put(out/'data.json',obj)
    return dict(status='measured',physical=0,positions=0,digest=sha(out/'data.json'))
