"""P14R: one continuation of the original registrations. No recomputation of accepted physics."""
from .common import *
from . import a,b,common
from .reconcile import ORIGINAL,SNAP,sealed

LABEL='P14R'
PREFIX='P04-dev-PX14R-'
D=W/LABEL
REG=PLAN.with_name('r.json')
SCOPE='P14 01 remaining groups plus unchanged 02-05. 39 prior trajectories reconciled separately.'
PROOF=PREFIX+'reconcile'
GATE=PREFIX+'pass01'
ALL=[k for k,v in a.build().items() if v['kind']=='control']
# All and only issued controls at the immutable P14A snapshot.
OLD=tuple(ALL[:13])
NEW={k:k.replace(a.PREFIX+'control-',PREFIX+'control-01-') for k in ALL if k not in OLD}
FC=[PREFIX+'forecast-'+str(i) for i in range(4)]
FIRST=set(NEW.values())|{GATE,PROOF,*FC}

def build():
    rows={}
    add(rows,PROOF,'reconcile',[],0,ram=3,disk=1)
    for k,j in NEW.items():
        v=a.build()[k]
        add(rows,j,'control',v['args'],3,[PROOF])
    for i,key in enumerate(FC):
        add(rows,key,'forecast',[i],0,[PROOF]+[NEW[k]for k in ALL[i*8:i*8+8]if k in NEW],gpu=4096)
    add(rows,GATE,'gate',[],0,[PROOF,*NEW.values(),*FC])
    def remap(k):
        return k.replace(b.PREFIX,PREFIX)
    for key,v in b.build().items():
        # Suffix 01 names may not collide with the two-digit pilot stage.
        deps=[GATE]+[remap(k)for k in v['needs']]
        add(rows,remap(key),v['kind'],v['args'],v['positions'],deps,gpu=v['cost'][2],
            ram=v['cost'][1],disk=v['cost'][3])
    check(len(rows)==255 and len(NEW)==19 and
          sum(v['positions']for v in rows.values())==1881,'recovery denominator')
    return rows

def load(write=False):
    return registry(sys.modules[__name__],write)

def binding():
    return dict(**base_binding(),prior_snapshots=SNAP,prior_A=sha(a.REG),prior_B=sha(b.REG),
                recovered_keys=list(OLD),reused_positions=39)

def verify(x):
    check(all(x[k]==v for k,v in binding().items()),'different registration')

def group(row):
    if row['kind']=='control' and len(row['args'])==2:return 'continuous01'
    return b.group(row)

def priority(row):
    if group(row)=='continuous01':return (1,0,row['args'])
    return b.priority(row)

def await_inputs(report):
    state=sealed()
    check(set(OLD)=={k for k,t in state.items() if t['stage']=='error'},'old groups changed')
    check(all(state[k]['stage']=='blocked' for k in NEW),'unexpected old work')

def before_admission(rows,tasks):
    failed={group(rows[k]) for k,v in tasks.items() if v['stage']=='error' and rows[k]['kind']=='control'}
    no_pass=tasks[GATE]['stage']=='done' and not read(W/GATE/'result.json')['proceed']
    for k,t in tasks.items():
        if t['stage']!='new':continue
        if k not in FIRST and no_pass:t.update(stage='blocked',reason='insufficient 01 coverage')
        elif group(rows[k]) in failed:t.update(stage='blocked',reason='quarantine group')
        elif any(tasks[q]['stage'] in ('error','blocked') for q in rows[k]['needs']):
            t.update(stage='blocked',reason='unavailable prerequisite')

def admit(row,active,tasks,rows):
    if GATE in row['needs'] and not all(tasks[k].get('assets') for k in FIRST):return False
    if row['kind']=='gate' and not all(tasks[k].get('assets') for k in row['needs']):return False
    return common.admit(row,active,tasks,rows)

def prior():
    path,v=verified_job(PROOF)
    file=path/'recovered.json'
    check(path==W/PROOF and v['file_sha']==sha(file) and v['prior_groups']==13,'recovery changed')
    data=read(file)
    check(set(data)==set(OLD),'incorrect recovery manifest')
    return data

def roots(keys):
    return {k:ORIGINAL/k if k in OLD else W/NEW[k] for k in keys}

def run(out,row,rev):
    kind=row['kind']
    if kind=='reconcile':
        from .reconcile import recover
        return recover(out)
    if group(row)=='continuous01':
        return a.run(out,row,rev)
    if kind=='forecast':
        from .diagnose import forecast
        i=row['args'][0]
        keys=ALL[i*8:i*8+8]
        data=prior()
        dirs=roots(keys)
        for k in keys:
            if k in OLD:check(sha(dirs[k]/'control.json')==data[k]['control'],'old control changed')
            else:check(read(dirs[k]/'result.json')['id']==NEW[k],'new identity')
        return forecast(out,keys,dirs)
    if kind=='gate':
        data=prior()
        results={}
        for k,p in roots(ALL).items():
            c=read(p/'control.json')
            if k in OLD:
                check(sha(p/'control.json')==data[k]['control'] and
                      accounted(c,3)==data[k]['recovered'],'different replay')
                results[k]=c
            else:
                v=read(p/'result.json')
                check(v['source']==rev and v['id']==NEW[k] and not v['blocked'] and v['positions']==3 and
                      all(v[n]==u for n,u in c.items()),'motion mismatch')
                results[NEW[k]]=c
        check(len({(q['parent'],abs(q['bend']))for q in results.values()})==32,'route reuse')
        result=a.summarize(out,results)
        return dict(result,summary=sha(out/'summary.json'),existing=39,additional_positions=57)
    path,v=verified_job(GATE)
    check(path==W/GATE and v['source']==rev and v['proceed'] and
          sha(path/'summary.json')==v['summary'],'01 not passed')
    return b.run_pilot(out,row,gate=GATE)
