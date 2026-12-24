"""Independent diagnostic for the speed ceiling. No replacement of any K observation or gate."""
from .common import *
from . import common,j,k as main
from collections import Counter
from p08.v3_barrier import verify_publication
LABEL='P14L'
PREFIX='P04-dev-PX14L-'
D=W/LABEL
PLAN=main.PLAN
REG=PLAN.with_name('l.json')
SCOPE='03 stride diagnostic only. 4 matched development parents x 3 speeds x 3 commands x 2 durations. This cannot release J.'
GPU=False
END=PREFIX+'review'
SOURCES=[main.PREFIX+f'control-03-15800-{b}-{t}'for b in (2,3)for t in range(3)]
def build():
    rows={};keys=[]
    for parent in range(15800,15804):
        for b in (2,1,3):
            for t in range(3):
                keys.append(add(rows,PREFIX+f'control-stride-{parent}-{b}-{t}','control',
                    ['stride',parent,b,t],2,keys[:1],ram=1.9,disk=2))
    add(rows,END,'read',['review'],0,keys,ram=.7,disk=1)
    return rows
def load(write=False):return registry(sys.modules[__name__],write)
def binding():
    return dict(prior=j.KREV,simulation_only=True,diagnostic=True,excludes_from_K=True,records=SOURCES)
def verify(x):check(all(x[k]==v for k,v in binding().items()),'diagnostic identity')
def await_inputs(report0):
    # These 3 failures per high-speed cell already rule out 22/24. Use only released parents.
    import time
    while True:
        q=read(j.KD/'status.json')['tasks']
        if all(q[a].get('assets')for a in SOURCES):break
        time.sleep(15)
    for key in SOURCES:
        p,r=verified_job(key)
        check(r['source']==j.KREV and sha(p/'control.json')==r['control_sha'] and
               verify_publication(key,j.KREV,q[key]['lease'])==q[key]['assets'],'unverified speed trigger')
        z=read(p/'control.json')
        check(len(z['arms'])==2 and not any(m['success']for m in z['arms'].values()),'speed condition')
    put(D/'reason.json',dict(at=now(),source=j.KREV,cases=SOURCES,reason='two high-speed cells cannot reach 22/24 for either K controller'))
def admit(row,active,tasks,rows):
    if not all(tasks[k].get('assets') for k in row['needs']):return False
    q=read(j.KD/'latest.json')
    if len(q.get('active',[]))+len(active)>=15:return False
    return len(active)<3 and common.admit(row,active,tasks,rows)
def priority(r):
    if r['kind']!='control':return (0,)
    s,p,b,t=r['args']
    return (1,t,p,(2,1,3).index(b))
def run(out,row,rev):
    if row['kind']=='control':
        from .l_stride import run
        return run(out,row,rev)
    counts={};records={}
    for key in row['needs']:
        p,z=verified_job(key)
        check(z['source']==rev and sha(p/'control.json')==z['digest'],'diagnostic record')
        data=read(p/'control.json')
        records[key]=data
        for method,v in data['arms'].items():
            b=method+'_'+str(data['block'])
            counts.setdefault(b,Counter())[v['stop']or('completed'if v['success']else 'poor_tracking')]+=1
    put(out/'summary.json',dict(by_speed={k:dict(v)for k,v in counts.items()},records=records,
                usage='diagnostic only, assess a new version on independent parents before any new gate'))
    return dict(status='diagnosed',physical=0,digest=sha(out/'summary.json'))
