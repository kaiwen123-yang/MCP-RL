"""CPU dispatch only. All physics and learning go through original leases, never time-killed."""
from p07.common import *
from p07 import queue
import time,fcntl,collections,shutil
def plan(kind):
    jobs={}
    for seed in (7661,7662,7663):
        arms=('match','gain','order') if kind=='rank' else ('joint','action','plain','role','tiny','independent','full')
        for arm in arms:
            label=f'{kind}-{arm}-{seed}'
            ref='final'if arm in ('joint','action','plain','role') else 'compare'
            cost=[1,5,22272,2] if kind=='rank'else [1,5,8192,1]
            deps=['corpus','augdata'] if kind=='rank'else ['corpus','stress-data',f'{ref}-{arm}-{seed}']
            jobs[label]=dict(id=label,module='p07.'+kind,args=[arm,str(seed)],state='pending',cost=cost,needs=deps)
    return dict(source=revision(),jobs=jobs,width=1,deadline=None)
def main(kind):
    check(kind in ('rank','menu'),'unknown')
    key=revision()
    check(ROOT.name=='MCP-RL-p04-'+key[:12] and os.environ.get('TMUX') and os.environ['CODEX_HOOK']=='0','frozen manager')
    lock=(POOL.parent/('p07-'+kind+'.lock')).open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    os.environ['PYTORCH_CUDA_ALLOC_CONF']='expandable_segments:True'
    folder=W/('S7-'+kind);folder.mkdir(exist_ok=True)
    spec=plan(kind);m=folder/'plan.json';f=folder/'status.json'
    if not m.exists():put(m,spec)
    check(read(m)==spec,'sealed plan')
    doc=read(f) if f.exists()else dict(source=key,plan=sha(m),line=kind,deadline=None,started=now(),rows=spec['jobs'])
    check(doc['plan']==sha(m) and doc['source']==key,'identity')
    rows=doc['rows'];processes={}
    def save():
        doc.update(at=now(),counts=dict(collections.Counter(i['state']for i in rows.values())),issues={k:j['error']for k,j in rows.items()if 'error'in j})
        put(f,doc)
    save()
    while not doc.get('finished'):
        for k,v in rows.items():
            if v['state'] not in queue.ACTIVE:continue
            try:
                queue.audit(v,key)
                if v['state']=='issued' and k in processes and processes[k].poll()is not None:
                    check((POOL/(PREFIX+k+'.json')).exists(),'unregistered')
                if v['state']=='done':
                    _,r=complete(PREFIX+k)
                    check(r['roundtrip'] and (kind!='rank' or r['optimizer_steps']==2048),'missing calibration or optimizer')
            except Exception as e:v.update(state='failed',error=repr(e))
        for c in processes.values():c.poll()
        held=(folder/'HOLD').exists()or (W/'S7-HOLD').exists()or shutil.disk_usage(BASE).free<95*2**30
        doc.update(held=held)
        if sum(r['state']=='failed'for r in rows.values())>=1:
            for r in rows.values():
                if r['state']=='pending':r.update(state='blocked',error='quarantine after technical failure')
        if not held and not any(v['state']in queue.ACTIVE for v in rows.values()):
            for k in spec['jobs']:
                r=rows[k]
                if r['state']!='pending':continue
                deps=[queue.supply(z,rows)for z in r['needs']]
                if 'failed'in deps:r.update(state='blocked',error='dependency failed');continue
                if not all(z=='done' for z in deps):continue
                mem=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).splitlines()[0])
                if mem<r['cost'][2]+1600:break
                r.update(state='issued',issued=now());save()
                processes[k]=queue.launch(r,key);print(now(),k,flush=True);break
        if all(v['state']in queue.END for v in rows.values()):doc.update(finished=now())
        save()
        if not doc.get('finished'):time.sleep(12)
if __name__=='__main__':main(sys.argv[1])
