"""Detached finite DAG. Only data receipts release descendants. Never reissue a physical job."""
import os, sys, uuid, fcntl, json, hashlib, subprocess as sp, traceback
from datetime import datetime
from zoneinfo import ZoneInfo
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path
from dataclasses import dataclass
from p01.protocol import ROOT, DATA, JOBS, CFG, read, require, head, sha


def now():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')


def save(p, d):
    tmp = p.with_suffix('.pending')
    with tmp.open('w') as f:
        json.dump(d,f,ensure_ascii=False,sort_keys=True,allow_nan=False)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(p)


def module(name,*args):
    return [sys.executable,'-B','-u','-m','p01.'+name,*map(str,args)]


@dataclass
class Task:
    cmd: list
    deps: tuple = ()
    kind: str = 'offline'
    barrier: bool = False


def lease(name, cmd, pair=False):
    return [sys.executable,'-B','-u',str(ROOT/'scripts/w61/lease.py'),'--runtime',str(ROOT),
            '--job',name,'--slots','2' if pair else '1','--cores','2' if pair else '1',
            '--ram-gib','12' if pair else '4','--gpu-mib','0' if pair else '4096',
            '--scratch-gib','10' if pair else '1','--',*cmd]


def plan(mode,folder):
    tasks = {k:Task(module(v)) for k,v in [('panel','protocol'),('value','value'),('views','views')]}
    tasks['boundary'] = Task(module('boundary','--self-test'))
    if mode=='d57':
        tasks['site'] = Task(module('tasks','site'),('panel',))
        jobs = tuple(read(CFG)['cases'])
        for j in jobs:
            tasks[j] = Task(lease(j,module('paired',j),True),('site',),'physical')
        tasks['aggregate'] = Task(module('tasks','aggregate'),jobs,barrier=True)
        for j in jobs:
            tasks['ship-'+j] = Task(module('delivery',j),(j,),'publish')
        tasks['gpu'] = Task(lease('p01-v1-gpu-'+head()[:12],module('shuffle','--cuda')),('model',),'gpu')
    else:
        tasks['shuffle'] = Task(module('shuffle'),('model',))
    if mode=='beds':
        names = []
        for seed in range(3201,3209):
            key = f'bed-{seed}'
            tasks[key] = Task(module('bed',seed))
            names.append(key)
        tasks['model'] = Task(module('model',folder/'out'),tuple(names))
    else:
        tasks['model'] = Task(module('model',DATA/'beds'))
    return tasks


def sequence(tasks,folder,source,workers=6,publish=False):
    folder.mkdir(parents=True,exist_ok=True)
    for sub in ('out','logs'):
        (folder/sub).mkdir(exist_ok=True)
    fp = folder/'state.json'
    out = folder/'out'
    lock = (folder/'lock').open('a')
    try:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        raise RuntimeError('already running')
    with lock:
        todo,done = set(tasks),set()
        while todo:
            ready = {k for k in todo if set(tasks[k].deps)<=done}
            require(ready,'cycle or missing prerequisite')
            todo -= ready
            done |= ready
        digest = hashlib.sha256(json.dumps({k:vars(t) for k,t in tasks.items()},sort_keys=True).encode()).hexdigest()
        state = read(fp) if fp.exists() else dict(source=source,dag=digest,tasks={},wall_deadline_enabled=False)
        require(state['source']==source and state['dag']==digest,'run identity changed')
        log = state['tasks']

        def record(k,status,note='',signature=None):
            log[k] = dict(state=status,note=note,sha256=signature,at=now())
            save(fp,state)
            print(log[k]['at'],k,status,note,flush=True)

        for k,t in tasks.items():
            last = log.get(k,{}).get('state')
            dest = out/(k+'.json')
            if last=='done':
                require(dest.exists() and sha(dest)==log[k]['sha256'],f'done output changed {k}')
                if t.kind=='physical':
                    require(sha(JOBS/k/'receipt.json')==read(dest)['receipt_sha256'],f'changed physical receipt {k}')
            elif t.kind=='physical' and (last in ('running','issue','error') or (JOBS/k).exists()):
                if (JOBS/k/'receipt.json').exists():
                    record(k,'pending','receipt only')
                else:
                    record(k,'issue','unsealed or ambiguous, no automatic reissue')
            else:
                record(k,'pending')
        if 'aggregate' in tasks and any(log[k]['state']=='pending' for k in tasks['aggregate'].deps):
            record('aggregate','pending')

        def run(k):
            t = tasks[k]
            dest = out/(k+'.json')
            with (folder/'logs'/(k+'.log')).open('ab') as stream:
                try:
                    def call(cmd):
                        p = sp.run(cmd,stdout=sp.PIPE,stderr=stream,cwd=ROOT)
                        stream.write(p.stdout)
                        stream.flush()
                        p.check_returncode()
                        return p.stdout
                    if t.kind=='physical':
                        if not (JOBS/k/'receipt.json').exists():
                            call(t.cmd)
                        raw = call(module('tasks',k))
                    else:
                        cmd = list(t.cmd)
                        if t.kind=='gpu':
                            cmd[cmd.index('--job')+1] += '-'+uuid.uuid4().hex[:10]
                        raw = call(cmd)
                    try:
                        payload = json.loads(raw)
                    except ValueError:
                        payload = json.loads(raw.splitlines()[-1])
                    require(payload.get('ok') is True,'missing acceptance receipt')
                    if t.kind=='publish':
                        require(payload.get('job')==t.deps[0] and payload.get('source_commit')==source
                                and payload.get('receipt_sha256')==read(out/(t.deps[0]+'.json'))['receipt_sha256'],
                                'delivery identity')
                    save(dest,payload)
                    return 'done', ('negative or partial, see receipt' if payload.get('complete') is False
                                     or payload.get('all_observed') is False else ''), sha(dest)
                except Exception as e:
                    stream.write(traceback.format_exc().encode())
                    return ('issue' if t.kind=='physical' else 'error'),type(e).__name__,None

        def journal():
            with (folder/'logs/journal.log').open('ab') as f:
                return sp.run(module('journal'),cwd=ROOT,stdout=f,stderr=f).returncode

        with ThreadPoolExecutor(max_workers=workers) as pool, ThreadPoolExecutor(max_workers=1) as writer:
            pending = set(k for k in tasks if log[k]['state']=='pending')
            live = {}
            post = None
            peak = 0
            while pending or live:
                for k,t in tasks.items():
                    if k not in pending or len(live)>=workers:
                        continue
                    deps = [log[d]['state'] for d in t.deps]
                    if any(d in ('running','pending') for d in deps):
                        continue
                    pending.remove(k)
                    if not t.barrier and any(d!='done' for d in deps):
                        record(k,'blocked','parent receipt unavailable')
                        continue
                    record(k,'running')
                    live[pool.submit(run,k)] = k
                    peak = max(peak,len(live))
                if live:
                    for future in wait(live,return_when=FIRST_COMPLETED)[0]:
                        record(live.pop(future),*future.result())
                    if publish and (post is None or post.done()):
                        post = writer.submit(journal)
            status = all(x['state']=='done' for x in log.values())
            if publish:
                if post is not None:
                    post.result()
                rc = writer.submit(journal).result()
                if rc:
                    print('journal queued for retry',flush=True)
                    status = False
                if log['aggregate']['state']=='done' and not read(out/'aggregate.json')['all_observed']:
                    status = False
            return dict(ok=status,peak_new_processes=peak,done=sum(v['state']=='done' for v in log.values()),
                        tasks=len(tasks),source=source)


def main(mode):
    require(mode in ('check','beds','d57') and __debug__,'select check, beds or d57')
    src = head()
    if mode=='d57':
        require(os.environ.get('TMUX') and os.environ.get('P01_COMMIT')==src,'use tmux launcher')
        paths = ['scripts/p01','scripts/w61','scripts/w62','scripts/w63','scripts/autodl_d57_env.sh','src','experiments/terrain_memory','docs/research/20261210-p01']
        sp.run(['git','diff','--quiet','HEAD','--',*paths],check=True)
        require(not sp.check_output(['git','ls-files','--others','--exclude-standard','--',*paths]),'untracked source')
    folder = ROOT/'work/p01'/mode
    result = sequence(plan(mode,folder),folder,src,publish=mode=='d57')
    print(json.dumps(result),flush=True)
    return int(not result['ok'])


if __name__=='__main__':
    sys.exit(main(sys.argv[1]))
