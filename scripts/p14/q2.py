"""Q2. Change only the available sparse-label budget on the frozen P3 data."""
from .common import *
from . import q
from pathlib import Path
import numpy as np
LABEL='P14Q2'
D=W/LABEL
PREFIX='P04-dev-PX14Q2-'
PLAN=ROOT/'experiments/terrain_memory/p14/q2-protocol.json'
REG=PLAN.with_name('q2.json')
CFG=read(PLAN)
SCOPE=CFG['scope']
GPU=True
QW=BASE/('MCP-RL-p04-'+CFG['Q'][:12])/'work/p04'
END=PREFIX+'summary'
def job(k,seed):return PREFIX+f'fit-{k}-{seed}'
def build():
    rows={}
    for seed in CFG['seeds']:
        for k in CFG['fresh']:add(rows,job(k,seed),'fit',['fit',k,seed],0,ram=3,gpu=2048,disk=1)
    add(rows,END,'summary',['summary'],0,list(rows),ram=2,disk=1)
    return rows
def load(write=False):return registry(sys.modules[__name__],write)
def binding():
    return dict(protocol=sha(PLAN),parent=CFG['Q'],registry_Q=sha(q.REG),matrix=sha(QW/q.GATE/'matrix.npz'),models=sha(ROOT/'scripts/p14/q_models.py'))
def verify(a):check(all(a[k]==v for k,v in binding().items()),'Q2 identity')
def source(k):return q.verified(k,QW,CFG['Q'])
def await_inputs(report):
    m=source(q.GATE);check(m['train'] and m['matrix']==report['matrix'],'original experiment')
    check(read(QW/q.LABEL/'complete.json')['phase']=='complete','complete Q')
    check(CFG['seeds']==q.CONFIG['seeds']and CFG['world_updates']==q.CONFIG['world_updates']and CFG['policy_updates']==q.CONFIG['policy_updates'],'budget only')
def priority(r):return r['args'][1:]
def group(r):return r['kind']
def admit(r,active,tasks,rows):return len(active)<3
def matrix():
    info=source(q.GATE)
    with np.load(QW/q.GATE/'matrix.npz')as z:return info,{k:z[k]for k in z.files}
def summarize(out,info,data,rev):
    answer={}
    for k in CFG['budgets']:
        records=[]
        for seed in CFG['seeds']:
            if k==2:d=source(q.job(seed))
            else:d=q.verified(job(k,seed),W,rev)if (PUB/'complete'/(job(k,seed)+'.json')).is_file()else unposted(job(k,seed),rev)
            check(d['observed']*6==d['total']*k and d['seed']==seed,'inclusion')
            records.append(d)
        result=q.summarize(records,info,data)
        if k==6:
            for d in records:
                for a in ['constant_dr','direct_dr','first_dr','multi_dr']:
                    check(d['methods'][a]['pre']==d['methods']['ips']['pre']and d['methods'][a]['forced_post']==d['methods']['ips']['forced_post'],'complete table estimator identity')
        answer[str(k)]=result
    return dict(conditions=answer,baseline_Q=CFG['Q'],new_training_jobs=15,new_physics=0,formal_test=False)
def unposted(k,rev):
    path,m=verified_job(k)
    check(m['source']==rev and path==W/k and sha(path/'data.json')==m['digest'],'Q2 out')
    return read(path/'data.json')
def run(out,row,rev):
    step,*a=row['args']
    info,data=matrix()
    if step=='fit':
        from . import q_models
        k,seed=a
        with np.load(QW/q.job(seed)/'predictions.npz')as r:
            check(np.array_equal(r['sampled'],q_models.sampled(len(info['parents']),seed,2)),'nested draw')
        z=q_models.train(data['X'],data['Y'],data['U'],data['folds'],seed,out=out,predict_steps=CFG['world_updates'],
                     actor_steps=CFG['policy_updates'],budget=k)
    else:z=summarize(out,info,data,rev)
    put(out/'data.json',z)
    return dict(positions=0,physical=0,status='measured',digest=sha(out/'data.json'))
