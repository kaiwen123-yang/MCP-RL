"""Only formerly unissued P14R jobs. Keep previously issued owners and import their evidence."""
from .common import *
from . import r,a,b,budgets as mem,common
from .memory_tree import R,REV,OPS
from .reconcile import ORIGINAL
from p08.v3_barrier import verify_publication

LABEL='P14U'
PREFIX='P04-dev-PX14U-'
D=W/LABEL
REG=PLAN.with_name('u.json')
SCOPE='P14R unissued suffix only; P14T engineering exclusions; measured resource classes.'
RW=R/'work/p04'
RD=RW/'P14R'
STAMP='20c7e60a61fe4a52ba21afe70f6702fbb5cb8b29e1d9230409280462e2e5310b'
INHERITED={r.PROOF,r.FC[0],*list(r.NEW.values())[:5]}
BRIDGE=PREFIX+'bridge'
def rename(k):return k.replace(r.PREFIX,PREFIX)
GATE=rename(r.GATE)
ALL01={k:(p if p in INHERITED else rename(p))for k,p in r.NEW.items()}
EARLY={BRIDGE,*[rename(k) for k in r.FIRST-INHERITED]}
SUMMARY=PREFIX+'accounting'

def build():
    rows={}
    add(rows,BRIDGE,'bridge',[],0,ram=.875,disk=1)
    for k,v in r.build().items():
        if k in INHERITED:continue
        need=[rename(t) for t in v['needs'] if t not in INHERITED]
        if any(t in INHERITED-{r.PROOF}for t in v['needs']):need.insert(0,BRIDGE)
        add(rows,rename(k),v['kind'],v['args'],v['positions'],need,gpu=v['cost'][2],
            ram=mem.BANDS[mem.kind(v)][0],disk=v['cost'][3])
    add(rows,SUMMARY,'accounting',[],0,list(rows.keys()),ram=.875,disk=1)
    check(len(rows)==250 and sum(x['positions']for x in rows.values())==1866,'U coverage')
    return rows

def load(write=False):
    rows,stamp=registry(sys.modules[__name__],write)
    return mem.restore(rows,D),stamp

def binding():
    return dict(**base_binding(),reserved=sorted(INHERITED),source_r=REV,registry_r=sha(r.REG),
         source_t=mem.TREV,prior_lock=STAMP,rule=mem.RULE,rule_impl=sha(ROOT/'scripts/p14/budgets.py'))

def verify(x):check(all(x[k]==v for k,v in binding().items()),'resource or source drift')
def group(row):return r.group(row)
def priority(row):return r.priority(row)

def held():
    check(sha(RD/'HOLD')==STAMP and read(RD/'boundary.json')['source']==REV and
          {p.stem for p in (RD/'intents').glob('*.json')}==INHERITED,'R overlap')
    q=read(RD/'status.json')
    check(q['source']==REV and q['registry']==sha(r.REG),'R mismatch')
    return q['tasks']

def predecessor(k):
    p,j=verified_job(k)
    receipt=read(RD/'accepted'/(k+'.json'))
    check(p==RW/k and j['source']==receipt['source']==REV and j['registry']==sha(r.REG)
          and receipt['result']==sha(p/'result.json') and receipt['lease']==sha(POOL/(k+'.json'))
          and not receipt['blocked'] and k in INHERITED,'R evidence')
    return p,j,receipt,verify_publication(k,REV,receipt['lease'])

def known():
    p,j,_,_=predecessor(r.PROOF)
    check(sha(p/'recovered.json')==j['file_sha'],'A recovery')
    data=read(p/'recovered.json')
    check(set(data)==set(r.OLD),'recovery inventory')
    return data

def await_inputs(report):
    jobs=held()
    check({p.stem for p in POOL.glob(r.PREFIX+'*.json')}==INHERITED,'other tickets')
    for k,v in read(RD/'HOLD')['sealed'].items():check(sha(RD/'intents'/(k+'.json'))==v,'R intent')
    check(all(v['stage']=='new'for k,v in jobs.items()if k not in INHERITED),'not transferred')
    known()

def before_admission(rows,tasks):
    old=held()
    if any(old[k]['stage'] in ('error','blocked') for k in INHERITED):
        if tasks[BRIDGE]['stage']=='new':tasks[BRIDGE].update(stage='blocked',reason='R predecessor failed')
    fail={group(rows[k])for k,t in tasks.items()if t['stage']=='error' and rows[k]['kind']=='control'}
    no_pass=tasks[GATE]['stage']=='done' and not read(W/GATE/'result.json')['proceed']
    for k,t in tasks.items():
        if t['stage']!='new':continue
        if k not in EARLY and no_pass:t.update(stage='blocked',reason='01 insufficiency')
        elif group(rows[k]) in fail:t.update(stage='blocked',reason='quarantine class')
        elif any(tasks[d]['stage'] in ('blocked','error')for d in rows[k]['needs']):
            t.update(stage='blocked',reason='prerequisite')
    mem.apply(rows,tasks)

def admit(row,active,tasks,rows):
    if row['kind']=='bridge':
        old=held()
        if any(old[k]['stage']!='done' or not old[k].get('assets')for k in INHERITED):return False
    if row['kind'] in ('gate','accounting') and not all(tasks[k].get('assets')for k in row['needs']):return False
    if GATE in row['needs'] and not all(tasks[k].get('assets')for k in EARLY):return False
    if not common.admit(row,active,tasks,rows):return False
    # Reserve room within the project ceiling for the two independent timing workers.
    if not row['cost'][2]:
        t=mem.TW/'P14T'
        other=0 if (t/'complete.json').is_file() else 2
        old=held()
        other+=sum(old[k]['stage']in ('waiting','submitted','running') for k in INHERITED)
        if sum(not r0['cost'][2]for r0 in active)+other>=15:return False
    return True

def run(out,row,rev):
    kind=row['kind']
    if kind=='bridge':
        old=held(); docs={}
        for key in sorted(INHERITED):
            root,d,receipt,ids=predecessor(key)
            check(old[key]['assets']==ids,'asset drift')
            docs[key]=dict(receipt=receipt,assets=ids,physical=d['physical'])
        put(out/'evidence.json',docs)
        return dict(status='prior_verified',physical=0,groups=5,prior_paths=sum(v['physical']for v in docs.values()))
    if group(row)=='continuous01':
        check(row['cmd'][-1] in set(ALL01.values())-INHERITED,'not a new group')
        return a.run(out,row,rev)
    if kind in ('forecast','gate'):
        data=known()
        paths={k:ORIGINAL/k for k in r.OLD}
        paths.update({k:(RW if j in INHERITED else W)/j for k,j in ALL01.items()})
        keys=r.ALL
        if kind=='forecast':
            i=row['args'][0]
            keys=keys[8*i:8*i+8]
        records={}
        for key in keys:
            p=paths[key];c=read(p/'control.json')
            if key in data:
                check(sha(p/'control.json')==data[key]['control'] and accounted(c,3)==data[key]['recovered'],'old motion')
            else:
                k=ALL01[key]
                if k in INHERITED:_,rec,_,_=predecessor(k)
                else:
                    _,rec=verified_job(k)
                    check(rec['source']==rev,'new source')
                check(all(rec[n]==v for n,v in c.items()) and rec['positions']==3,'handover mismatch')
            records[p.name]=c
        if kind=='forecast':
            from .diagnose import forecast
            return forecast(out,[paths[k].name for k in keys],{paths[k].name:paths[k]for k in keys})
        check(len({(v['parent'],abs(v['bend']))for v in records.values()})==32,'coverage')
        result=a.summarize(out,records)
        return dict(result,summary=sha(out/'summary.json'),old_A=39,old_R=15,new=42)
    if kind=='accounting':
        items={k:read(W/k/'memory.json')for k in row['needs']}
        put(out/'classes.json',dict(records=items,rule=mem.RULE))
        return dict(status='profiled',jobs=len(items),physical=0)
    p,v=verified_job(GATE)
    check(p==W/GATE and v['source']==rev and v['proceed'] and sha(p/'summary.json')==v['summary'],'01 gate')
    return b.run_pilot(out,row,gate=GATE)
