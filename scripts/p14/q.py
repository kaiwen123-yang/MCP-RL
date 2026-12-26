"""Q: finite two-decision policy learning, only after the P3 opportunity test."""
from .common import *
from . import p,p3
from pathlib import Path
import numpy as np
LABEL="P14Q"
PREFIX="P04-dev-PX14Q-"
PLAN=ROOT/'experiments/terrain_memory/p14/q-protocol.json'
REG=PLAN.with_name('q.json')
CONFIG=read(PLAN)
SCOPE=CONFIG['study']
D=W/LABEL
GPU=True
GATE=PREFIX+'read'
END=PREFIX+'summary'
P3W=BASE/('MCP-RL-p04-'+CONFIG['p3'][:12])/'work/p04'
def job(seed):return PREFIX+f"fit-{seed}"
def build():
    rows={}
    add(rows,GATE,'report',['read'],0,ram=1,disk=1)
    for seed in CONFIG['seeds']:add(rows,job(seed),'fit',['fit',seed],0,[GATE],gpu=4096,ram=4,disk=1)
    add(rows,END,'summary',['summary'],0,[GATE],ram=1,disk=1)
    return rows
def load(write=False):return registry(sys.modules[__name__],write)
def binding():return dict(protocol=sha(PLAN),matrix=sha(p3.REG),source_P3=CONFIG['p3'],code=sha(ROOT/'scripts/p14/q_models.py'))
def verify(x):check(all(x[k]==v for k,v in binding().items()),'Q seal')
def await_inputs(report):
    a=read(P3W/p3.LABEL/'boundary.json')
    check(a['registry']==report['matrix']and a['source']==report['source_P3'],'P3 registered owner')
def group(r):return r['kind']
def priority(r):return r['args']
def verified(k,root,source):
    folder,r=verified_job(k)
    check(folder==root/k and r['source']==source and r['digest']==sha(folder/'data.json'),'Q input')
    check(read(PUB/'complete'/(k+'.json'))['source']==source,'published predecessor')
    return read(folder/'data.json')
def local(k):return verified(k,W,read(D/'boundary.json')['source'])
def before_admission(rows,tasks):
    if not tasks[GATE].get('assets')or tasks[GATE]['stage']!='done':return
    if not local(GATE)['train']:
        for s in CONFIG['seeds']:
            if tasks[job(s)]['stage']=='new':tasks[job(s)].update(stage='not_selected',reason='P3 opportunity below gate')
def admit(r,active,tasks,rows):
    if active:return False
    if r['args'][0]=='read':return (P3W/p3.LABEL/'complete.json').is_file()
    if not tasks[GATE].get('assets'):return False
    if r['args'][0]=='summary':
        return all(tasks[job(s)]['stage']=='not_selected'or (tasks[job(s)]['stage']=='done' and tasks[job(s)].get('assets'))
                   or tasks[job(s)]['stage']in ('error','blocked') for s in CONFIG['seeds'])
    return local(GATE)['train']
def acquire(out):
    end=read(P3W/p3.LABEL/'complete.json')
    if end['phase']!='complete':return dict(train=False,issues=end.get('issues'),reason='P3 incomplete')
    z=verified(p3.END,P3W,CONFIG['p3'])
    X=[];Y=[];U=[];ids=[];fold=[];provenance=[];quality=[]
    for i in p.PARENTS:
        key=p3.job(i);v=verified(key,P3W,CONFIG['p3'])
        if i not in z['eligible']:
            check(not v.get('eligible'),'P3 excluded row');continue
        f=P3W/key/'table.npz'
        check(v['eligible']and sha(f)==v['table'],'P3 eligible hash')
        with np.load(f)as q:
            feat=q['features']
            check(np.array_equal(feat,np.broadcast_to(feat[:,:,:1],feat.shape)),'post leak')
            check(np.array_equal(feat[:,:,:,:4],np.broadcast_to(feat[0,0,0,:4],feat[:,:,:,:4].shape)),'prior leak')
            X.append(feat[:,:,0].copy());Y.append(q['milestones']);U.append(q['utilities'])
        quality.append([[a['success'],a['qualified'],a['slip_m'],a['work_J'],a['max_yield_m'],a['changed_by_slot'],a['consumed']>=0]
                    for a in v['rows']])
        ids.append(i);fold.append(p.design(i)['fold']);provenance.append([i,v['table'],sha(f.parent/'data.json')])
    good=bool(z['permission'] and len(ids)>=32 and set(fold)==set(range(5)))
    if good:
        np.savez_compressed(out/'matrix.npz',X=np.array(X),Y=np.array(Y),U=np.array(U),folds=np.array(fold),parents=np.array(ids),
                    quality=np.array(quality).reshape(len(ids),4,3,6,7))
    return dict(train=good,parents=ids,folds=fold,permission=z['permission'],opportunity=z.get('U'),
                invalid=z.get('status_counts'),provenance=provenance,
                matrix=sha(out/'matrix.npz') if good else None,formal=False)
def data(m):
    f=W/GATE/'matrix.npz';check(sha(f)==m['matrix'],'Q dataset')
    with np.load(f)as x:return {k:x[k]for k in x.files}
def summarize(records,info,arr):
    U=arr['U'];scores={};fit=[r['methods']for r in records]
    def interval(z):
        x=z.reshape(len(records),len(U),-1).mean((0,2))
        ix=np.random.default_rng(729615).integers(len(U),size=(20000,len(U)))
        lo,hi=np.quantile(x[ix].mean(1),[.025,.975])
        return dict(mean=float(x.mean()),interval=[float(lo),float(hi)],parents=len(U),positive=int(sum(x>1.e-9)),negative=int(sum(x< -1.e-9)))
    def issued(a):
        i=np.array(a['pre']);j=np.array(a['post'])
        return arr['quality'][np.arange(len(i))[:,None],np.arange(4)[None,:],i[:,None],j]
    val={k:np.array([f[k]['scored']for f in fit])for k in fit[0]}
    forced={k:np.array([f[k]['forced_values']for f in fit]) for k in fit[0]}
    for k,v in val.items():
        raw=np.array([issued(f[k])for f in fit])
        check(np.array_equal(v>0,raw[...,1].astype(bool)),'policy scoring')
        scores[k]=dict(utility=float(v.mean()),success=float((v>0).mean()),
            macro_regret=float((U.max((2,3))[None]-v).mean()),within_probe_regret=float((U.max(3)[None]-forced[k]).mean()),
            missed=float(((U.max(3)[None]>0)&(forced[k]==0)).mean()),slot=float(raw[...,6].mean()),
            changed=float(raw[...,5].mean()),natural_diff=interval(v-val['natural']))
    comparisons={}
    for k in ['constant_dr','direct_dr','first_dr','ips','old_dr','natural','fixed','knn','ridge']:
        comparisons[k]=dict(utility=interval(val['multi_dr']-val[k]),success=interval((val['multi_dr']>0)*1.-(val[k]>0)))
    pairs={}
    for k in ('direct','first','ridge','knn'):
        a=scores[k];b=scores['multi'];d=a['within_probe_regret']
        pairs[k]=dict(advantage=interval(forced['multi']-forced[k]),relative_drop=(1-b['within_probe_regret']/d)if d>0 else None,
            danger_change=b['missed']-a['missed'])
    eff=forced['multi_dr']-forced['old_dr']
    interactions={k:dict(info=interval(eff[:,:,:,j]-eff[:,:,:,0]),net=interval(forced['multi_dr'][:,:,:,j]-forced['multi_dr'][:,:,:,0]),
        fixed_before_cost=interval(forced['old_dr'][:,:,:,j]-forced['old_dr'][:,:,:,0]))for j,k in [(1,'normal'),(2,'tangent')]}
    return dict(models=scores,interaction=interactions,comparisons=comparisons,predictor=pairs,
                gradient=[v['gradients']for v in records],calibration=[v['quality'] for v in records],
                observed=records[0]['observed'],table=records[0]['total'],parents=info['parents'],formal_test=False)
def run(out,row,rev):
    stage=row['args'][0]
    if stage=='read':record=acquire(out)
    elif stage=='fit':
        from . import q_models
        d=data(local(GATE));seed=row['args'][1]
        record=q_models.train(d['X'],d['Y'],d['U'],d['folds'],seed,out=out,
                       predict_steps=CONFIG['world_updates'],actor_steps=CONFIG['policy_updates'])
    elif stage=='summary':
        info=local(GATE)
        if info['train']:
            keys=[job(s) for s in CONFIG['seeds']]
            missing=[k for k in keys if not (W/k/'data.json').exists()]
            record=dict(technical_missing=missing,formal_test=False) if missing else summarize([local(k)for k in keys],info,data(info))
        else:record=dict(not_selected=True,gate=info,formal_test=False)
    else:raise ValueError(stage)
    put(out/'data.json',record)
    return dict(status='measured',physical=0,positions=0,digest=sha(out/'data.json'))
