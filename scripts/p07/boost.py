"""Finite high-throughput runs under the shared W61 locks. Ramp on measured optimizer and VRAM."""
from p07.common import *
from p07 import queue
import time,fcntl,collections,shutil
K=POOL.parent/'p07-wide.lock'
OUT=W/'S7-wide'
def plan():
    jobs={}
    for seed in (7661,7662,7663):
        for kind in ('mixed','hidden','fixed','clean'):
            name=f'wide-{kind}-{seed}'
            jobs[name]=dict(id=name,module='p07.wide',args=[kind,str(seed)],
                            cost=[1,6,30720,2],needs=['corpus','augdata','capacity'],state='pending')
    return dict(source=revision(),deadline=None,selection='all 12 final-only',rows=jobs)

def update(row,rev):
    queue.audit(row,rev)
    if row['state']=='done':
        path,r=complete(PREFIX+row['id'])
        check(r['optimizer_steps']==2048 and r['roundtrip']and r['batch']==1920 and r['checkpoint']==sha(path/'weights.pt'),'wide endpoint')
        row['paired']=[r['config'][i]for i in ('initial','schedule','delay_samples')]

def ready(rows,active):
    if not active:return True
    # Do not open a new process before the previous one has reached full memory demand.
    if any(v['state']!='running' or v.get('live',{}).get('optimizer_steps',0)<4 for v in active):return False
    if len(active)>=3:return False
    peak=max([v.get('live',{}).get('reserved',0) for v in active])
    if len(active)==2 and peak>28800:return False
    info=subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True)
    return int(info.splitlines()[0])>=max(31500,peak+4200)

def main():
    rev=revision()
    check(os.environ.get('TMUX')and os.environ['CODEX_HOOK']=='0' and ROOT.name=='MCP-RL-p04-'+rev[:12],'scope')
    lock=K.open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    OUT.mkdir(exist_ok=True)
    os.environ['PYTORCH_CUDA_ALLOC_CONF']='expandable_segments:True'
    jobs=plan();p=OUT/'plan.json';f=OUT/'status.json'
    if not p.exists():put(p,jobs)
    check(read(p)==jobs,'manifest')
    status=read(f) if f.exists()else dict(source=rev,plan=sha(p),started=now(),deadline=None,rows=jobs['rows'])
    check(status['plan']==sha(p)and status['source']==rev,'source')
    order=list(plan()['rows']);rows=status['rows'];procs={}
    def save():
        status.update(at=now(),counts=dict(collections.Counter(t['state']for t in rows.values())),
                      issues={k:v['error'] for k,v in rows.items() if 'error' in v})
        put(f,status)
    save()
    while not status.get('finished'):
        for k in order:
            v=rows[k]
            if v['state'] not in queue.ACTIVE:continue
            try:
                update(v,rev)
                if v['state']=='issued' and k in procs and procs[k].poll() is not None:
                    check((POOL/(PREFIX+k+'.json')).exists(),'unsigned process exit')
            except Exception as e:v.update(state='failed',error=repr(e))
        active=[v for v in rows.values() if v['state']in queue.ACTIVE]
        for proc in procs.values():proc.poll()
        status['held']=(OUT/'HOLD').exists()or (W/'S7-HOLD').exists()or shutil.disk_usage(BASE).free<100*2**30
        if any(z['state']=='failed'for z in rows.values()):
            for z in rows.values():
                if z['state']=='pending':z.update(state='blocked',error='isolated after upstream exception')
        if not status['held'] and ready(rows,active):
            for k in order:
                v=rows[k]
                if v['state']!='pending':continue
                check(all(queue.supply(x,rows)=='done' for x in v['needs']),'input dependency')
                v.update(state='issued',issued=now());save()
                procs[k]=queue.launch(v,rev);print(now(),k,flush=True)
                break
        if all(r['state']in queue.END for r in rows.values()):
            status['finished']=now()
            status['pairing']={str(seed):len({tuple(v['paired'])for v in rows.values()if v['id'].endswith(str(seed)) and 'paired'in v})==1 and all(v['state']=='done'for v in rows.values()if v['id'].endswith(str(seed)))for seed in (7661,7662,7663)}
        save()
        if not status.get('finished'):time.sleep(8)
if __name__=='__main__':main()
