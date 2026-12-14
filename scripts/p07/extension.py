"""Extend only by entire matched controls while capacity remains. No time limit after issue."""
from p07.common import *
import time,statistics,shutil,fcntl,collections
from p07 import queue
SEEDS=(7661,7662,7663)
G1='6d58773897499a76cb6f2af439ed3717260394b8'
G2='3e2958d41b6972dcfe92edb43b354e9a6f428ebb'
GOAL=datetime.datetime.fromisoformat('2026-12-15T16:00:00+08:00').timestamp()
LOCK=POOL.parent/'p07-extension.lock'
OUT=W/'S7-extra'
def manifest():
    rows={}
    for seed in SEEDS:
        for kind,names,request in [('large',('plainmix','rolemix','actionmix'),32768),
                                   ('ranking',('match','gain','order'),22528)]:
            for arm in names:
                label=f'extra-{kind}-{arm}-{seed}'
                rows[label]=dict(id=label,state='standby',seed=seed,kind=kind,module='p07.extension',args=[kind,arm,str(seed)],
                                 cost=[1,6,request,2])
    return dict(source=revision(),required=[G1,G2],deadline=None,goal='admission-only 2026-12-15T16:00:00+08:00',rows=rows)

def previous():
    walls=[]
    for src,line,n in ((G1,'wide',12),(G2,'rank',9)):
        root=BASE/('MCP-RL-p04-'+src[:12])/'work/p04'/('S7-'+line)
        doc=read(root/'status.json')
        check(doc['source']==src and doc['plan']==sha(root/'plan.json') and len(doc['rows'])==n,'predecessor identity')
        if doc.get('issues'):return 'inspect',None
        if not doc.get('finished'):return 'pending',None
        elapsed=[]
        for key,r in doc['rows'].items():
            check(r['state']=='done','prerequisite')
            loc,record=complete(PREFIX+key)
            check(record['source']==src and sha(loc/'receipt.json')==r['receipt']and record['optimizer_steps']==2048,'verified model')
            t=read(POOL/(PREFIX+key+'.json'))
            elapsed.append((datetime.datetime.fromisoformat(t['ended'])-datetime.datetime.fromisoformat(t['started'])).total_seconds())
        # The slowest lane carries three rank jobs, while wide jobs use two lanes.
        walls.append(statistics.median(elapsed)*(2 if line=='wide' else 3))
    return 'ready',max(walls)

def admission(doc,clock,free):
    rows=doc['rows']
    if any(r['state']in queue.ACTIVE or r['state']=='pending'for r in rows.values()):return
    remain=GOAL-clock
    group=next((s for s in SEEDS if any(r['state']=='standby'and r['seed']==s for r in rows.values())),None)
    if group is None:return
    reason=None
    if doc['blocks'] and not doc['blocks'][-1].get('actual_s'):
        z=doc['blocks'][-1];z['actual_s']=clock-z['start']
    if remain<=0:reason='target covered by admitted work'
    elif any(r['state']in ('blocked','failed')for r in rows.values()):reason='isolated'
    else:
        phase,estimate=previous()
        if phase=='pending':
            doc['phase']='waiting for full-width controls';return
        if phase=='inspect':reason='inspect upstream'
        else:
            if doc['blocks']:estimate=statistics.median(x['actual_s'] for x in doc['blocks'])
            doc['estimate_s']=round(estimate)
            # Leave additional capacity for concurrent rigid evaluations.
            if remain<1.10*estimate:reason='reserve for main control tasks'
            elif free<115:doc['phase']='disk reserve';return
    if reason:
        for r in rows.values():
            if r['state']=='standby':r.update(state='not_needed',reason=reason)
        doc['closure']=reason;return
    selected=[v for v in rows.values()if v['seed']==group];check(len(selected)==6 and all(t['state']=='standby'for t in selected),'cohort')
    for r in selected:r.update(state='pending')
    doc.update(phase='running')
    doc['blocks'].append(dict(seed=group,start=clock,at=now(),remaining_s=round(remain),estimate_s=round(estimate)))

def loop():
    key=revision()
    check(os.getenv('TMUX')and os.getenv('CODEX_HOOK')=='0'and ROOT.name=='MCP-RL-p04-'+key[:12],'frozen')
    lock=LOCK.open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    os.environ['PYTORCH_CUDA_ALLOC_CONF']='expandable_segments:True'
    OUT.mkdir(exist_ok=True)
    plan=manifest();m=OUT/'plan.json';f=OUT/'status.json'
    if not m.exists():put(m,plan)
    check(plan==read(m),'registration')
    doc=read(f)if f.exists()else dict(start=now(),line='extra',source=key,blocks=[],deadline=None,plan=sha(m),rows=plan['rows'])
    check(doc['source']==key and doc['plan']==sha(m),'status')
    rows=doc['rows'];kids={}
    def save():
        doc.update(at=now(),counts=dict(collections.Counter(j['state']for j in rows.values())),
                   issues={k:v['error']for k,v in rows.items()if 'error'in v})
        put(f,doc)
    while not doc.get('finished'):
        for k,r in rows.items():
            if r['state']not in queue.ACTIVE:continue
            try:
                queue.audit(r,key)
                if r['state']=='issued'and k in kids and kids[k].poll()is not None:
                    check((POOL/(PREFIX+k+'.json')).is_file(),'launcher exit')
                if r['state']=='done':
                    d,z=complete(PREFIX+k)
                    check(z['roundtrip'] and z['optimizer_steps']==2048 and z['config']['reference'],'endpoint')
            except Exception as e:r.update(state='failed',error=repr(e))
        for p in kids.values():p.poll()
        free=shutil.disk_usage(BASE).free/2**30
        doc['held']=(OUT/'HOLD').exists()or free<95
        if any(r['state']=='failed'for r in rows.values()):
            for r in rows.values():
                if r['state']=='pending':r.update(state='blocked',error='isolated')
        if not doc['held']:
            admission(doc,time.time(),free)
            live=[t for t in rows.values()if t['state'] in queue.ACTIVE]
            if any(r['state']=='pending'for r in rows.values()) and all(
                t['state']=='running' and t.get('live',{}).get('optimizer_steps',0)>=4 for t in live):
                mem=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).splitlines()[0])
                for k in plan['rows']:
                    r=rows[k]
                    if r['state']!='pending' or mem<r['cost'][2]+2200:continue
                    if sum(v['kind']==r['kind'] for v in live)>=(2 if r['kind']=='large'else 1):continue
                    r.update(state='issued',issued=now());save()
                    kids[k]=queue.launch(r,key);print(now(),k,flush=True);break
        if all(r['state']in queue.END or r['state']=='not_needed'for r in rows.values()):doc.update(finished=now(),phase='closed')
        save()
        if not doc.get('finished'):time.sleep(10 if doc.get('phase')=='running'else 60)

if __name__=='__main__':
    if len(sys.argv)==1:loop()
    else:
        group,arm,num=sys.argv[1:];seed=int(num);ident=f'extra-{group}-{arm}-{num}'
        check(ident in manifest()['rows'],'scope')
        if group=='large':
            from p07 import wide
            run(ident,wide.runfit,arm,seed)
        else:
            from p07 import rank
            run(ident,rank.runfit,arm,seed,'clean')
