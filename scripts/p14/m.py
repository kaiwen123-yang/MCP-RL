"""M standalone diagnostic. It cannot release the old J or silently replace K."""
from .common import *
from . import j,k
from collections import Counter
from statistics import median
LABEL='P14M'
PREFIX='P04-dev-PX14M-'
D=W/LABEL
PLAN=ROOT/'experiments/terrain_memory/p14/m-speed.json'
REG=PLAN.with_name('m.json')
GPU=False
SCOPE='Hard floor independent speed requalification. Replays 96, new 96, long 16, ablations 32, legacy reserve 16.'
END=PREFIX+'summary'
BLOCKS={'replay':(15800,8,12),'fresh':(16320,8,14),'inner':(15800,8,2),'ablate':(15800,4,8)}
def build():
    rows={}
    for stage,(p,n,arms) in BLOCKS.items():
        for parent in range(p,p+n):
            key=PREFIX+f'control-{stage}-{parent}'
            add(rows,key,'control',[stage,parent],arms,ram=2.4 if stage in ('fresh','inner')else .8,disk=1)
    add(rows,END,'summary',['summary'],0,list(rows),ram=.7,disk=1)
    check(len(rows)==29 and sum(r['positions'] for r in rows.values())==256,'M study')
    return rows
def load(write=False):return registry(sys.modules[__name__],write)
def binding():
    return dict(simulation_only=True,protocol=sha(PLAN),controller=sha(ROOT/'work/fast62/m_trot.so'),
          engine=sha(ROOT/'scripts/p14/m_trot.cpp'),historical=j.KREV,
          prior_gate=sha(j.KW/k.END/'gate.json'))
def verify(x):check(all(x[k]==v for k,v in binding().items()),'M version')
def await_inputs(report):
    manifest=read(PLAN)
    check(report['controller']==manifest['binary']and report['engine']==manifest['cpp'],'frozen controller')
    check(read(j.KW/k.END/'gate.json')['failed_checks']==['speed'],'K decision')
def group(r):return r['args'][0]
def priority(r):
    s=r['args'][0]
    if s=='summary':return -1
    return (r['args'][1]-BLOCKS[s][0])*4+list(BLOCKS).index(s)
def admit(row,active,tasks,rows):
    return len(active)<int(os.environ.get('P14_CPU_WORKERS','12')) and all(tasks[x].get('assets')for x in row['needs'])
def summarize(records):
    cohorts={}
    for stage in ('fresh','replay','long','inner','ablate'):
        result={}
        for speed in (.2,.5,.9,1.2):
            arms=[x for x in records if x['stage']==stage and x['speed']==speed]
            if not arms:continue
            by_arm=sorted(set(r['key'][:-1] for r in arms)) if stage=='ablate' else ['all']
            for tag in by_arm:
                subset=[r for r in arms if tag=='all'or r['key'][:-1]==tag]
                good=[r for r in subset if not r['stop']]
                med=lambda name:median([r[name]for r in good]) if good and name in good[0] else None
                ok=sum(r['success']for r in subset)
                limit=24 if stage in ('fresh','replay')else 8
                verdict=len(subset)==limit and ok>=limit-(2 if limit==24 else 0) and bool(good) and med('rmse')<=.10*speed
                result[str(speed)+'/'+tag]=dict(n=len(subset),ok=ok,passed=bool(verdict) if stage in ('fresh','replay','long') else None,
                    reasons=dict(Counter(r['stop']or('passed'if r['success']else 'tracking')for r in subset)),
                    median_rmse=med('rmse'),median_steady=med('steady_speed'),median_slip=med('slip_m'),median_work=med('work_J'),
                    median_saturation=med('projection_fraction'),median_yaw_error=med('yaw_rmse'),
                    lifts=sum(r.get('lift_requests',0)for r in subset),verified_lifts=sum(r.get('paired_load_ok',0)for r in subset))
        cohorts[stage]=result
    return cohorts
def run(out,row,rev):
    stage=row['args'][0]
    if stage=='summary':
        records=[];miss=[]
        for key in row['needs']:
            p,r=verified_job(key)
            check(r['source']==rev and p==W/key and sha(p/'control.json')==r['digest'],'bad group')
            items=read(p/'control.json')['arms']
            if len(items)!=r['positions']:miss.append(key)
            records.extend(items)
        c=summarize(records)
        passed=not miss and all(c[g][str(s)+'/all']['passed']for g in ('fresh','replay','long')for s in (.9,1.2))
        put(out/'summary.json',dict(cohorts=c,missing=miss,attempts=len(records),planned=256,passed=passed,automatic_J=False))
        return dict(status='qualified_in_sim'if passed else 'review',physical=0,passed=passed,report=sha(out/'summary.json'))
    from .m_run import baseline,sim_group
    parent=row['args'][1]
    records=baseline(out,parent) if stage=='inner' else sim_group(out,stage,parent)
    check(len(records)in (0,row['positions']),'partial recording')
    put(out/'control.json',dict(stage=stage,parent=parent,arms=records))
    return dict(status='measured'if records else 'no_entry',positions=row['positions'],physical=len(records),digest=sha(out/'control.json'))
