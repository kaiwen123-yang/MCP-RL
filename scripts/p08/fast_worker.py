"""Original-ticket PPO with a separately hashed, qualified compute backend.
Each peer has an independent W61 CPU/GPU reservation for the full duration.
An unpaired reservation falls back before creating the training directory.
"""
from pathlib import Path
import sys,os,time,json,hashlib,fcntl,subprocess,traceback
HERE=Path(__file__).resolve().parent
if Path(sys.path[0]).resolve()==HERE:del sys.path[0]
import p08
p08.__path__.append(str(HERE))
from p07.common import W,POOL,ROOT,revision,check,read,put,sha,now
from p08 import train as single


def alive(pid):
    try:
        return pid is not None and Path('/proc',str(pid),'stat').read_text().rsplit(')',1)[1].split()[0] not in ('Z','X')
    except FileNotFoundError:return False

def rendezvous(job,peer,permit,seal,base,mode):
    # The short pairing window limits time spent waiting for a second startup
    # reservation. It never limits or interrupts a running optimizer.
    group='__'.join(sorted([job,peer]))
    state=base/(group+'.json')
    deadline=time.monotonic()+90
    with (base/(group+'.lock')).open('a') as gate:
        while True:
            with_lock=False
            try:
                fcntl.flock(gate,fcntl.LOCK_EX);with_lock=True
                if state.is_file():
                    record=read(state)
                    check(record.get('group')==group and record.get('approval_sha256')==seal and
                          record.get('route')in (mode,'native'),'incompatible prior pairing')
                    if record['route']!= 'native':
                        check(record['leader']==min(job,peer),'wrong pair leader')
                        for k,other in ((job,peer),(peer,job)):
                            t=read(POOL/(k+'.json'))
                            check(t['peer']==other and t['approval_sha256']==seal and t['mode']==mode and
                                (k!=record['leader'] or t['pid']==record['leader_pid']),'cross-pair execution')
                    return record
                members=[]
                for k,other in ((job,peer),(peer,job)):
                    path=POOL/(k+'.json')
                    if not path.exists():continue
                    ticket=read(path)
                    if ticket.get('state')=='running' and ticket.get('peer')==other and ticket.get('approval_sha256')==seal and ticket.get('mode')==mode and alive(ticket['pid']) and alive(ticket['owner_pid']):
                        members.append(ticket)
                if len(members)==2 and not (base/'DISABLE').exists():
                    leader=min(job,peer)
                    leader_pid=next(t['pid']for t in members if t['job']==leader)
                    doc=dict(route=mode,leader=leader,leader_pid=leader_pid,group=group,
                        cpus=sorted({n for t in members for block in t['cpu_groups'] for n in block}),
                        approval_sha256=seal,at=now())
                elif time.monotonic()>=deadline or (base/'DISABLE').exists():
                    doc=dict(route='native',group=group,approval_sha256=seal,reason='peer not jointly reserved',at=now())
                else:doc=None
                if doc:
                    put(state,doc)
                    return doc
            finally:
                if with_lock:fcntl.flock(gate,fcntl.LOCK_UN)
            time.sleep(1)

def main(job,mode,arm,seed,peer,file):
    a=Path(file);permit=read(a);seal=sha(a);base=a.parent
    rev=revision()
    check(os.getenv('CODEX_HOOK')=='0' and os.getenv('W61_SLOTS') and sha(a)==os.environ['P08_APPROVAL_SHA256']
        and rev==permit['base_rev'] and permit['mode']==mode and job in permit['allowed_jobs']
        and permit['backend_rev']==os.getenv('P08_BACKEND_REV') and permit['peers'].get(job,'none')==peer,'unbound backend')
    check(job==f'P04-dev-P8-fit-{arm}-{seed}' and (W/(job+'.issued')).read_text().strip()==rev,'job')
    meta=dict(backend_rev=permit['backend_rev'],requested_mode=mode,approval_sha256=seal,
              gate=permit['gate'],base_rev=rev,worker=sha(Path(__file__)))
    try:
        from p08.fast_graph import enabled
        from p08.fast_vector import train_many
        ready=True
    except ImportError as exc:
        with (base/'DISABLE').open('a') as f:f.write(f'{now()} backend import {type(exc).__name__}\n')
        ready=False
    if mode in ('vector','both'):
        check(permit['peers'].get(peer)==job,'asymmetric peers')
        route=rendezvous(job,peer,permit,seal,base,mode)
    else:
        route=dict(route='native' if (base/'DISABLE').exists() else 'graph')
    meta['route']=route
    if route['route'] in ('vector','both') and job!=route['leader']:
        while not (W/job/'result.json').exists():
            if not alive(route['leader_pid']):
                check((W/job/'result.json').exists(),'paired worker stopped before a result')
                break
            time.sleep(2)
        result=read(W/job/'result.json')
        check(result['id']==job and result['source']==rev and result['implementation']==meta,'peer binding')
        return
    jobs=[job,peer] if route['route'] in ('vector','both') else [job]
    paths=[W/k for k in jobs]
    if len(paths)==2:
        check(all((W/(k+'.issued')).read_text().strip()==rev for k in jobs),'paired sources')
        # Preserve affinity of the leader. Its peer holds its own reservation and waits.
    for path in paths:
        path.mkdir(exist_ok=False)
        put(path/'implementation.json',meta)
    if len(paths)==2:
        specs=[(k.split('-')[-2],int(k.split('-')[-1])) for k in jobs]
        rows=train_many(paths,rev,specs,512,graph=mode=='both')
    else:
        stats=dict(kind="native",graph_active=False)
        if route['route']=='graph' and ready:
            with enabled(True) as ctrl:
                rows=[single.train(paths[0],rev,'train',arm,int(seed))]
            stats=ctrl.stats()
        else:
            rows=[single.train(paths[0],rev,'train',arm,int(seed))]
        put(paths[0]/'backend.json',dict(implementation=meta,graph=stats))
    for path,r in zip(paths,rows):
        check(r['id']==path.name and r['source']==rev and r['optimizer_steps']==16384 and
              r['update']==512 and r['physics_steps']==838860800 and r['training_complete'] and
              r['wrapper']==sha(ROOT/'scripts/p08/train.py') and sha(path/'update-000512.pt')==r['checkpoint']['sha256'],'full record')
    # Both lanes fully validated before publishing either immutable result.
    for path,r in zip(paths,rows):
        put(path/'result.json',dict(r,implementation=meta,source=rev,id=path.name,finished=now(),blocked=False))
if __name__=='__main__':
    try:main(*sys.argv[1:])
    except BaseException:
        with (Path(sys.argv[-1]).parent/'DISABLE').open('a') as f:
            f.write(f'{now()} worker exception {sys.argv[1]}\n')
        raise
