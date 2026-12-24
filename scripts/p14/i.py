from .common import *
from . import g
GREV='62c37e723605436464fe13786954429d5abb115a'
GW=BASE/('MCP-RL-p04-'+GREV[:12])/'work/p04'
from . import common
from collections import Counter
from statistics import median
LABEL='P14I'
PREFIX='P04-dev-PX14I-'
D=W/LABEL
PLAN=ROOT/'experiments/terrain_memory/p14/next-research.json'
REG=PLAN.with_name('i.json')
AUTH='81ae81a32433c0b21737b5675c5482010f2c3454'
SCOPE='06.2 01–04: 456 source arms, 72 historical replay arms, 72 solver conditions, 192 rigid routes, 384 contact fixtures.'
GPU=False
HISTORY=PREFIX+'01'
END=PREFIX+'gate'
def build():
    rows={};jobs=[]
    add(rows,HISTORY,'audit',['01'],0,ram=.8,disk=1)
    def trial(stage,p,b,t,count):
        name=PREFIX+f'control-{stage}-{p}-{b}-{t}'
        add(rows,name,'control',[stage,p,b,t],count,[HISTORY],ram=1.85 if stage=='02b'else 2.2,disk=2)
        jobs.append(name)
        return name
    inputs=[]
    for parent in (15649,15652,15655,15653):
        for b in range(2):
            for t in range(3):
                key=trial('02b',parent,b,t,3)
                if t==0 and parent!=15653:inputs.append((key,parent,b))
    for p in range(15800,15808):
        for b in range(4):
            for t in range(3):trial('03',p,b,t,2)
    for index in range(16):
        jobs.append(add(rows,PREFIX+f'fixture-04-{index:02}','fixture',['04',index],0,[HISTORY],ram=.55,disk=1))
    for band in ('shared','serial'):
        for k,p,b in inputs:
            jobs.append(add(rows,PREFIX+f'qp-02a-{p}-{b}-{band}','qp',['02a',p,b,band],0,
                            [k],ram=.9,disk=1))
    add(rows,END,'gate',['review'],0,[HISTORY]+jobs,ram=1.2,disk=1)
    check(len(jobs)==148 and sum(x['positions'] for x in rows.values())==264,'stage totals')
    return rows

def binding():
    return dict(master_plan=sha(PLAN),simulation_only=True,authorization=AUTH,prior=GREV,prior_status=sha(GW/g.LABEL/'complete.json'),
                clarabel=sha(ROOT/'work/qp62/clarabel/clarabel.abi3.so'))

def verify(x):check(all(x[k]==v for k,v in binding().items()),'I source')
def load(write=False):return registry(sys.modules[__name__],write)
def await_inputs(report0):
    subprocess.run(['git','merge-base','--is-ancestor',AUTH,report0['source']],check=True)
    check(binding()['clarabel']=='b84b62df13711e2c45d7a8f58072c2d812c79480ff4b2dba9b98dc94036db44f','reference solver')
def group(r):return r['args'][0]
def priority(r):
    a,*b=r['args']
    if a=='02a':return (0 if b[-1]=='shared' else 9,b)
    if a in ('01','review'):return (-1,b)
    if a=='04':return (1+b[0]//2,b)
    p,n,t=b
    if a=='02b':return (1+2*t+(0 if n else 1),[0 if p==15653 else 1,p])
    return (1+(p-15800)*3+t,[2, (n-2)%4,p])

def admit(row,active,tasks,rows):
    if row['kind']=='gate':
        return all(tasks[k].get('assets') for k in row['needs'])
    if row['args'][-1]=='serial':
        if active or any(v['stage']=='new' and rows[k]['args'][-1]!='serial' and k!=END for k,v in tasks.items()):return False
    if any(r['args'][-1]=='serial' for r in active):return False
    return common.admit(row,active,tasks,rows)

def audit(out):
    from p08.v3_barrier import verify_publication
    root=GW/g.LABEL
    mark=read(root/'complete.json')
    check(mark['source']==GREV and mark['finished']and mark['results']==sha(root/'status.json'),'prior')
    summary=Counter();ids=[];witness={}
    for k,t in read(root/'status.json')['tasks'].items():
        if t['stage']!='done':continue
        j=read(GW/k/'result.json')
        check(t['result']==sha(GW/k/'result.json')and sha(POOL/(k+'.json'))==t['lease'],'ticket')
        check(t['assets']==verify_publication(k,GREV,t['lease']),'posted')
        ids+=t['assets']
        if j['group']!='control':continue
        doc=read(GW/k/'control.json')
        check(sha(GW/k/'control.json')==j['control_sha']and doc['matched'],'source')
        for a,v in doc['arms'].items():
            p=GW/k/('run-'+a)
            r=read(p/'result.json')
            check(r['ctrl_hash']==v['ctrl_hash'] and sha(p/'pilot.json')==v['pilot']and sha(p/'motion.npz')==v['motion'],'arm lineage')
            summary['attempts']+=1;summary['complete']+=int(r['steps_verified']);summary['missing_choice_c3']+=int(doc['stage']=='c3'and v['choice']is None)
            if r['stop']:summary[r['stop']]+=1
        witness[k]=j['control_sha']
    check(len(set(ids))==len(ids)==78 and (summary['attempts'],summary['complete'],summary['missing_choice_c3'])==(456,429,18),'prior totals')
    put(out/'receipt.json',dict(counts=dict(summary),release_ids=ids,controls=witness,source=GREV))
    return dict(status='verified',physical=0,counts=dict(summary))

def review(out,row):
    from .i_material import assess
    batches=[];qp=[];equality=[];causes=[];results={};fail=Counter();diagnostics=[]
    for k in row['needs']:
        d,z=verified_job(k)
        check(d==W/k,'wrong experiment')
        stage=z['arguments'][0]
        if stage=='04':
            check(sha(d/'fixture.json')==z['fixture_sha'],'fixture drift')
            batches.append(read(d/'fixture.json'))
        if stage=='02a':
            qp.append({i:z[i]for i in ('arguments','passed','cells','failed','recovered','solves')})
        if stage not in ('02b','03'):continue
        x=read(d/'control.json')
        if x.get('arms'):check(sha(d/'control.json')==z['control_sha'],'control digest')
        if not x['arms']:fail[stage+' no_entry']+=1
        for name,v in x['arms'].items():
            if v['stop']:fail[stage+' '+v['stop']]+=1
            if stage=='02b':
                equality.append(v['identical'])
                if x['parent']==15653:
                    log=read(d/('run-'+name)/'audit.json')
                    frames=[f for f in log['frames']if f['k']==4194]
                    calls=[f for f in log['calls']if f['k']==4194]
                    causes.append(dict(key=k,arm=name,frames=frames,calls=calls,choice=v['choice']))
                continue
            i=name+'/'+str(x['block'])
            group0=results.setdefault(i,dict(ok=0,n=0,err=[],violations=0))
            group0['n']+=1
            if v['scored']:
                group0['err'].append(v['rmse'])
                group0['ok']+=int(v['success'] and .90<=v['attainment']<=1.1)
            if v['stop']=='numerical_iteration_failure':group0['violations']+=1
            diagnostics.append(dict(job=k,arm=name,details=v))
    options=[]
    for i,r in results.items():
        speed=(.2,.5,.9,1.2)[int(i[-1])]
        error=median(r['err'])if r['err']else None
        r.update(rmse=error,passed=bool(r['n']==24 and r['ok']>=22 and not r['violations'] and error is not None and error<=.1*speed))
        if r['passed'] and speed>=.9:options.append((speed,-error,i.split('/')[0]))
    eligible=[]
    for speed,err,name in options:
        lower=[s for j,s in enumerate((.2,.5,.9))if s<speed and results.get(name+'/'+str(j),{}).get('passed')]
        if lower:eligible.append((speed,err,name,max(lower)))
    m=assess(batches)
    missing=len(causes)==18 and all(v['frames'] and v['calls'] and not v['frames'][0]['callback']and not all(v['calls'][0]['active'])for v in causes)
    checks=dict(coupons=m['passed'],trace=missing,matching=len(equality)==72 and all(equality),
                allocation=len(qp)==12 and all(x['passed']for x in qp),speed=bool(eligible))
    decision=dict(passed=all(checks.values()),checks=checks,stops=dict(fail),matching=sum(equality),qp=qp,
        performance=results,coupons=m,choice=max(eligible) if eligible else None,
        failed_checks=[k for k,v in checks.items()if not v])
    put(out/'evidence.json',dict(callbacks=causes,speed=diagnostics))
    put(out/'gate.json',decision)
    return dict(status='advance'if decision['passed']else 'diagnosed',physical=0,gate_sha=sha(out/'gate.json'),checks=checks)
def run(out,row,rev):
    stage,*args=row['args']
    if stage=='01':return audit(out)
    if stage=='04':
        from .i_material import run
        return run(out,*args)
    if stage=='02a':
        from .i_qp import run
        return run(out,args,row)
    if stage=='review':return review(out,row)
    from .i_native import group_run
    return group_run(out,row)
