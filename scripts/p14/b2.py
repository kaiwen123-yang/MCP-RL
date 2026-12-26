"""Run only if the identical, sealed J2 opportunity filter passes."""
from .common import *
from . import q,j2,s
from pathlib import Path
import numpy as np
LABEL='P14B2'
PREFIX='P04-dev-PX14B2-'
PLAN=ROOT/'experiments/terrain_memory/p14/b2-protocol.json'
REG=PLAN.with_name('b2.json')
CFG=read(PLAN)
SCOPE=CFG['scope']
GPU=True
D=W/LABEL
JW=BASE/('MCP-RL-p04-'+CFG['J2'][:12])/'work/p04'
GATE=PREFIX+'read'
END=PREFIX+'summary'
def job(seed):return PREFIX+'fit-'+str(seed)
def build():
    rows={}
    add(rows,GATE,'report',['read'],0,ram=3,disk=1)
    for seed in CFG['seeds']:add(rows,job(seed),'fit',['fit',seed],0,[GATE],gpu=4096,ram=4,disk=1)
    add(rows,END,'summary',['summary'],0,[GATE],ram=1,disk=1)
    return rows
def load(write=False):return registry(sys.modules[__name__],write)
def binding():
    return dict(protocol=sha(PLAN),predecessor=CFG['J2'],registrar=sha(j2.REG),model=sha(ROOT/'scripts/p14/b2_models.py'))
def verify(d):check(all(d[k]==v for k,v in binding().items()),'B2 identity')
def await_inputs(report):
    b=read(JW/j2.LABEL/'boundary.json')
    check(b['source']==CFG['J2'] and report['registrar']==b['registry'] and sha(j2.PLAN)==b['protocol'],'J2 owner')
def group(row):return row['kind']
def priority(row):return row['args']
def before_admission(rows,tasks):
    if tasks[GATE]['stage']!='done':return
    if not s.get(GATE)['train']:
        for seed in CFG['seeds']:
            t=tasks[job(seed)]
            if t['stage']=='new':t.update(stage='not_selected',reason='J2 original filter did not pass')
def admit(row,active,tasks,rows):
    k=row['args'][0]
    if k=='read':return (JW/j2.LABEL/'complete.json').is_file()
    if k=='summary':return all(tasks[job(seed)]['stage']in ('done','not_selected','error','blocked') for seed in CFG['seeds'])
    return s.get(GATE)['train']and len(active)<3
def check_tree(g,table):
    X,Y,U=table
    check(X.shape==(4,3,3,2,3,198)and Y.shape==(4,3,3,2,3,8) and U.shape==(4,3,3,2),'J2 matrix')
    check(np.array_equal(U,np.array([d['utility']for d in g['rows']]).reshape(U.shape)),'scores')
    for stage in range(3):
        a=X[...,stage,:]
        if stage==0:b=a[0,0,0,0]
        elif stage==1:b=a[:,:,0:1,0:1]
        else:b=a[:,:,:,0:1]
        if stage or g['paired_parent']:check(np.array_equal(a,np.broadcast_to(b,a.shape)),'causal packets')
    miss=X[...,2,197]==0
    check(np.all((U[...,0]==U[...,1])|~miss[...,0]),'inactive choice')
    check(all(np.isfinite(t).all() for t in table),'finite')
def read_bank(out):
    report=read(JW/j2.LABEL/'complete.json')
    check(report['source']==CFG['J2']and report['results']==sha(JW/j2.LABEL/'status.json'),'closed J2')
    if report['phase']!='complete':return dict(train=False,reason='inspect source',registered=report['counts'])
    primary=q.verified(j2.END,JW,CFG['J2'])
    records=[];trees=[];ids=[];folds=[];checked=0
    for i in j2.IDS:
        k=j2.job(i);d=q.verified(k,JW,CFG['J2']);records.append(d)
        if not d.get('entered'):continue
        f=JW/k/'tree.npz';check(sha(f)==d['tree'],'J2 matrix digest')
        with np.load(f)as t:contents=[t[key]for key in ('X','Y','U')]
        check_tree(d,contents)
        for v in d['rows']:
            file=JW/k/(v['key']+'.npz')
            check(sha(file)==v['trajectory_sha256'],'J2 trajectory')
            with np.load(file)as tr:check(j2.p.hash_rows(tr['command'])==v['ctrl_hash'],'command stream')
            checked+=1
        trees.append(contents);ids.append(i);folds.append(d['spec']['fold'])
    new=j2.report(records)
    check(new==primary,'frozen J2 permission')
    good=bool(new['permitted'])
    if good:
        f=out/'matrix.npz'
        X,Y,U=map(np.stack,zip(*trees))
        np.savez_compressed(f,X=X,Y=Y,U=U,parents=np.array(ids),folds=np.array(folds))
    return dict(train=good,reason='J2 permission'if good else 'J2 declined',checked=checked,parents=ids,gate=new,
                matrix=sha(f)if good else None,formal=False)
def summarize(gate,records):
    if not gate['train']:return dict(fits=0,reason=gate['reason'],eligible=False,formal=False,gate=gate.get('gate'))
    check(tuple(v['seed']for v in records)==tuple(CFG['seeds']),'all B2 fits')
    comp={}
    for name in records[0]['crossfit']:
        comp[name]={k:np.mean([r['crossfit'][name][k]for r in records],axis=0).tolist()for k in records[0]['crossfit'][name]}
    grad={k:float(np.mean([r['gradient_error'][k]for r in records]))for k in records[0]['ordered_methods']}
    return dict(fits=len(records),eligible=True,primary=CFG['seeds'][0],formal=False,regret=comp,
            uniform_swing_gradient=grad,fit_coverage=[r['observed']for r in records],possible=records[0]['possible'])
def run(out,row,rev):
    stage,*args=row['args']
    if stage=='read':data=read_bank(out)
    else:
        gate=s.get(GATE)
        if stage=='fit':
            from . import b2_models as m
            f=W/GATE/'matrix.npz'
            check(gate['train'] and gate['matrix']==sha(f),'B2 permission')
            with np.load(f)as t:data=m.train(out,t['X'],t['Y'],t['U'],t['folds'],args[0],CFG['model_updates'],CFG['policy_updates'])
        else:
            records=[s.get(job(i)) for i in CFG['seeds']]if gate['train']else []
            data=summarize(gate,records)
    put(out/'data.json',data)
    return dict(status='measured',physical=0,positions=0,digest=sha(out/'data.json'))
