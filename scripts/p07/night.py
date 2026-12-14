"""Optional matched 2x2x2 completion. Only unissued whole seed blocks are optional."""
from p07.common import *
from p07 import queue
import fcntl,time,collections,shutil,statistics
PARENT='ed55f192dd8eeaf6d9caf0c5cb27817e32ec1a52'
RIGID=BASE/('MCP-RL-p04-'+PARENT[:12])/'work/p04/S7-rigid'
GOAL='2026-12-15T16:00:00+08:00'
TARGET=datetime.datetime.fromisoformat(GOAL).timestamp()
NIGHT=W/'S7-night'
LOCK=POOL.parent/'p07-night.lock'
ARMS=('holdonly','swaponly','holdband','swapband')
SEEDS=tuple(range(7911,7917))

def plan():
    items={}
    # Within each block all four weights start first; only final weights are scored.
    for seed in SEEDS:
        for panel in ('','now','lag30','straight'):
            for arm in ARMS:
                a=[arm,str(seed)];tag='gait-'+'-'.join(a)
                if panel:a.append(panel)
                id='panel-'+'-'.join(a) if panel else tag
                items[id]=dict(id=id,seed=seed,args=a,needs=[tag]if panel else [],
                     cost=[1,6,5600,2] if panel else [1,4,4400,1],
                     module='p07.panel'if panel else 'p07.gait',state='standby')
    return dict(source=revision(),parent=PARENT,at_target='no additional selection, never stop running work',
                desired_coverage=GOAL,deadline=None,selector='duration midpoint; never read evaluation accuracy for admission',
                seeds=list(SEEDS),arms=list(ARMS),items=items)

def choose(d,reg,clock,free):
    waiting=next((i for i in SEEDS if any(r['state']=='standby' and r['seed']==i for r in d['rows'].values())),None)
    if waiting is None:return
    if any(r['state'] in queue.ACTIVE or r['state']=='pending'for r in d['rows'].values()):return
    if d['activated'] and 'seconds' not in d['activated'][-1]:
        block=d['activated'][-1]
        block['seconds']=round(clock-block['opened_unix'],2)
    remain=TARGET-clock
    base=read(RIGID/'status.json')
    check(base['source']==PARENT and base['plan']==sha(RIGID/'plan.json'),'main lineage')
    reason=None
    if not base.get('finished'):
        d['phase']='waiting for main panel endpoints'
        if remain>0:return
        reason='target coverage already supplied by core'
    elif base['issues'] or any(t['state']!='done'for t in base['rows'].values()):
        reason='main endpoint missing; do not substitute'
    elif any(r['state']in ('failed','blocked')for r in d['rows'].values()):
        reason='technical exception in previous block'
    if not reason:
        tt=statistics.median([z['seconds']for z in d['activated']]) if d['activated'] else estimate(base)
        d['last_estimate_s']=int(tt)
        # Continue iff adding one complete seed gives a closer expected finish than stopping now.
        if remain<.50*tt:reason='remaining time shorter than half an expected complete block'
        elif free<110:
            d['phase']='disk reserve';return
    if reason:
        d.update(closure=reason)
        for r in d['rows'].values():
            if r['state']=='standby':r.update(state='not_needed',reason=reason)
        return
    chosen=[r for r in d['rows'].values()if r['seed']==waiting]
    check(len(chosen)==16 and all(r['state']=='standby' for r in chosen),'unbalanced')
    baseline=[base['rows'][f'gait-{a}-{waiting}']['seed_check'] for a in ('predict','events','band','coupled')]
    check(len(set(map(tuple,baseline)))==1,'base actors not paired')
    for r in chosen:r.update(state='pending')
    d['activated'].append(dict(seed=waiting,opened_unix=clock,estimated_s=int(tt),remaining_s=int(remain),n=16))
    d['phase']='active'

def estimate(base):
    # Median training and panel wall times, four lanes per seed and three panel waves.
    train=[];panel=[]
    for k in base['rows']:
        j=read(POOL/(PREFIX+k+'.json'))
        sec=(datetime.datetime.fromisoformat(j['ended'])-datetime.datetime.fromisoformat(j['started'])).total_seconds()
        if k.startswith('gait-'):train.append(sec)
        else:panel.append(sec)
    check(len(train)==24 and len(panel)==72 and min(train+panel)>0,'main timing')
    return statistics.median(train)+3*statistics.median(panel)

def main():
    key=revision()
    check(ROOT.name=='MCP-RL-p04-'+key[:12] and os.environ.get('TMUX') and os.environ.get('CODEX_HOOK')=='0','server-only')
    NIGHT.mkdir(exist_ok=True)
    guard=LOCK.open('a');fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    spec=plan();mp=NIGHT/'plan.json';f=NIGHT/'status.json'
    if not mp.exists():put(mp,spec)
    check(read(mp)==spec,'plan drift')
    d=read(f) if f.exists() else dict(at=now(),source=key,started=now(),plan=sha(mp),activated=[],deadline=None,rows=spec['items'])
    check(d['source']==key and d['plan']==sha(mp),'different state')
    rows=d['rows'];procs={}
    def save():
        d.update(at=now(),counts=dict(collections.Counter(r['state']for r in rows.values())),
            errors={k:r['error']for k,r in rows.items() if 'error'in r})
        put(f,d)
    while True:
        if d.get('finished'):break
        for k in spec['items']:
            r=rows[k]
            if r['state']in queue.ACTIVE:
                try:
                    queue.audit(r,key)
                    if r['state']=='issued' and k in procs and procs[k].poll()is not None:
                        check((POOL/(PREFIX+k+'.json')).exists(),'launcher ended before lease')
                except Exception as ex:r.update(state='failed',error=repr(ex))
        for proc in procs.values():proc.poll()
        d.update(held=(NIGHT/'HOLD').exists()or(W/'S7-HOLD').exists(),free_gib=round(shutil.disk_usage(BASE).free/2**30,1))
        if not d['held']:choose(d,spec,time.time(),d['free_gib'])
        live=[r for r in rows.values() if r['state']in queue.ACTIVE]
        if any(r['state']in ('failed','blocked')for r in rows.values()):
            for r in rows.values():
                if r['state']=='pending':r.update(state='blocked',error='quarantined after an execution error')
        if not d['held'] and d['free_gib']>90 and len(live)<4:
            for k in spec['items']:
                r=rows[k]
                if r['state']!='pending' or any(rows[u]['state']!='done'for u in r['needs']):continue
                r.update(state='issued',issued=now());save()
                try:procs[k]=queue.launch(r,key);print(now(),k,flush=True)
                except Exception as ex:r.update(state='blocked',error=repr(ex))
                break
        save()
        if all(r['state']in queue.END or r['state']=='not_needed'for r in rows.values()):
            d['finished']=now();d['phase']='complete' if not d['errors'] else 'inspect';save()
            print('Closed',now(),d['counts'],flush=True)
            break
        time.sleep(10 if d.get('phase')=='active' else 60)
if __name__=='__main__':main()
