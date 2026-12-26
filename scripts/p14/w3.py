"""End-to-end DR controlled trial. Independent W61 jobs with a frozen on-device policy."""
from .common import *
from . import w2,w3_data as data,s,s3,s3_fit as fit
from pathlib import Path
import itertools,numpy as np,hashlib
LABEL='P14W3';D=W/LABEL;GPU=True
PREFIX='P04-dev-PX14W3-'
PLAN=ROOT/'experiments/terrain_memory/p14/w3-protocol.json'
REG=PLAN.with_name('w3.json');CFG=read(PLAN);SCOPE=CFG['scope']
END=PREFIX+'summary'
REGIMES=CFG['regimes'];SEEDS=CFG['training_seeds']
PACK=PREFIX+'pack'
TRAIN,DIAG,TEST=data.TRAIN,data.DIAG,data.TEST
IDS=[*TRAIN,*DIAG,*TEST]
def entry(i):return PREFIX+'entry-'+str(i)
def job(i):return PREFIX+'control-'+str(i)
def network(name,seed):return PREFIX+f'fit-{name}-{seed}'
def build():
    rows={}
    for i in IDS:add(rows,entry(i),'entry',['entry',i],1,ram=2.5,disk=1)
    for i in [*TRAIN,*DIAG]:add(rows,job(i),'control',['sample',i],24 if i in TRAIN else 8,[entry(i)],ram=1.8,disk=1)
    add(rows,PACK,'report',['pack'],0,[job(i)for i in [*TRAIN,*DIAG]],ram=3.4,disk=1)
    fits=[add(rows,network(m,v),'fit',['fit',m,v],0,[PACK],ram=6.5,gpu=4096,disk=1)for m,v in itertools.product(REGIMES,SEEDS)]
    for i in TEST:add(rows,job(i),'control',['delivery',i],60,[entry(i),*fits],ram=2,disk=1)
    add(rows,END,'summary',['summary'],0,list(rows),ram=2,disk=1)
    return rows
def load(write=False):return registry(sys.modules[__name__],write)
def binding():
    t=w2.binding()
    return dict(protocol=sha(PLAN),survey=CFG['W2'],S3=sha(s3.PLAN),veto=t['veto'],source_geometry=t['lib'],
                M=t['M'],data=sha(ROOT/'scripts/p14/w3_data.py'))
def verify(t):check(t==dict(t,**binding()),'W3 dependencies')
def await_inputs(t):
    check(sha(w2.LIB)==read(BASE/('MCP-RL-p04-'+CFG['W2'][:12])/'work/p04/P14W2/boundary.json')['lib'],'same survey library')
    check(not set(IDS)&set([*w2.IDS,*w2.j2.IDS,*w2.j3.IDS])and len(set(IDS))==96,'physical groups')
    check(all(CFG[k]==fit.SPEC[k]for k in ('steps','batch')),'original fitting budget')
    w2.j2.params();data.design()
def priority(r):
    k,*v=r['args']
    return (dict(fit=0,pack=1,delivery=2,sample=3,entry=4,summary=5)[k],v)
def group(r):return r['kind']
def admit(r,active,tasks,rows):
    if r['cost'][2]:return not any(v['cost'][2]for v in active)
    peers=0
    for x in ('W2','G3'):
        p=BASE/('MCP-RL-p04-'+CFG[x][:12])/'work/p04'/('P14'+x)/'latest.json'
        peers+=len(read(p).get('active',[]))
    return len(active)<min(int(os.getenv('P14_CPU_WORKERS','15')),max(0,17-peers))
def origin(i):
    q=s.get(entry(i))
    if not q['entered']:return None
    file=W/entry(i)/'integration.npz';check(sha(file)==q['state'],'handover')
    with np.load(file)as v:return v['q0'],v['state']
def sample(i,initial,out):
    target=i in TEST;rows=[];buffer={}
    heads=ensembles()if target else {}
    env=w2.sim.environment(w2.LIB)
    for j in range(12 if target else 8):
        for reg,m in data.task(i,j).items():
            for arm in CFG['tests']if target else ['no_veto']:
                put(out/'live.json',dict(at=now(),phase=[j,reg,arm],completed=len(rows),planned=60 if target else (24 if i in TRAIN else 8)))
                row,pair=data.trial(env,i,j,initial,reg,m,arm,heads,out)
                if pair is not None:buffer.setdefault(reg,[]).append(pair)
                rows.append(row)
    packets={}
    for key,values in buffer.items():
        X,Y=map(np.vstack,zip(*values));p=out/(key+'.npz')
        check(len(X)==8*CFG['samples_per_trace'],'equal packets')
        np.savez_compressed(p,x=X,y=Y);packets[key]=sha(p)
    return dict(parent=i,entered=True,rows=rows,physical=len(rows),packets=packets)
def pool(out):
    groups={}
    for domain in [*REGIMES,'probe']:
        traces=[];hashes=[];x=[];y=[];unique=[]
        for i in (DIAG if domain=='probe'else TRAIN):
            z=s.get(job(i))
            if not z['entered']:continue
            p=W/job(i)/(domain+'.npz')
            check(z['packets'][domain]==sha(p),'matrix digest')
            with np.load(p)as f:x.append(f['x']);y.append(f['y'])
            traces.append(i);hashes.append(z['packets'][domain]);unique.extend([r['unique']for r in z['rows'] if r['regime']==domain])
        check(len(traces)>0,'no acquired states')
        X,Y=np.vstack(x),np.vstack(y)
        p=out/(domain+'.npz');np.savez_compressed(p,x=X,y=Y)
        groups[domain]=dict(ticks=len(X),parents=traces,unique_ticks=sum(unique),trajectories=len(unique),sample_sha=hashes,
            digest=sha(p),threshold_labels=Y.sum(0).tolist(),sampled_near=int(fit.near(X).sum()))
    check(len({groups[d]['ticks']for d in REGIMES})==1,'unbalanced training')
    return dict(groups=groups,proof=hashlib.sha256(json.dumps(groups,sort_keys=True).encode()).hexdigest())
def inputs(name):
    a=s.get(PACK)['groups'][name];p=W/PACK/(name+'.npz')
    check(a['digest']==sha(p),'training source')
    with np.load(p)as z:return z['x'],z['y'],a
def ensembles():
    values={}
    for name in REGIMES:
        series=[]
        for seed in SEEDS:
            key=network(name,seed);p=W/key/'model.npz'
            a=s.get(key)
            check(a['seed']==seed and a['regime']==name and a['digest']==sha(p) and
                 not set(a['train']['parents'])&set([*DIAG,*TEST]),'model identity')
            series.append(fit.parameters(p,3))
        values[name]=series
    return values
def report():
    states=[s.get(entry(i))for i in IDS];missing=[a['parent']for a in states if not a['entered']]
    acquired=[r['state']for r in states if r['entered']]
    check(len(set(acquired))==len(acquired),'different states')
    groups=s.get(PACK)['groups'];models=ensembles()
    stats={};rows=[]
    for i in TEST:
        t=s.get(job(i));rows.extend(t['rows'])
        check(len(t['rows'])==(60 if t['entered']else 0),'delivery')
    for v in CFG['tests']:
        group=[r for r in rows if r['variant']==v]
        stats[v]=dict(n=len(group),passed=sum(x['qualified']for x in group),motion=sum(x['success']for x in group),
              bad=sum(x['unverified_lifts']for x in group),lifts=sum(x['lift_requests']for x in group),
              only_veto_loaded=sum(x['only_veto_loaded']for x in group),invalid=sum(not x['numerical_ok']for x in group),
              max_discrepancy=max([r.get('online_error',0.)for r in group]+[0.]),mismatch=sum(r.get('sample_disagreement',0)for r in group))
    return dict(test=stats,missing=missing,acquired=len(acquired),groups=groups,fits=sum(len(a)for a in models.values()),formal=False)
def run(out,row,rev):
    k,*a=row['args'];n=0
    if k=='entry':
        from .m_run import fresh
        i=a[0];state=fresh(out,i);n=1
        obj=dict(parent=i,entered=state is not None,state=sha(out/'integration.npz')if state else None)
    elif k in ('sample','delivery'):
        i=a[0];state=origin(i)
        obj=sample(i,state,out)if state else dict(parent=i,entered=False,physical=0,rows=[])
        n=obj['physical'];check(n in (0,row['positions']),'task count')
    elif k=='pack':obj=pool(out)
    elif k=='fit':
        name,seed=a
        obj=fit.fit(out,seed,device='cuda',train=inputs(name),valid=inputs('probe'))
        obj['regime']=name
    else:obj=report()
    put(out/'data.json',obj)
    return dict(status='measured'if obj.get('entered',True)else'no_entry',positions=row['positions'],physical=n,digest=sha(out/'data.json'))
