"""Retire only the two superseded delivery loops at a request boundary."""
import fcntl,os,signal,time,sys
from pathlib import Path
from .resident import ROOT,DATA,POOL,read,put,head,FLAGS
from .storage import check,now
from .fast_delivery import SPEC,q

def retire(index):
    name=SPEC['retire_jobs'][index]
    home=ROOT.parent/('MCP-RL-p02x-'+SPEC['previous'][index])
    f=POOL/'jobs'/(name+'.json')
    ticket=read(f)
    method=('p02x.release_queue','p02x.release5')[index]
    check(ticket['job']==name and ticket['runtime']==str(home)
        and ticket['command']==['python','-B','-u','-m',method,'serve'],'not a delivery worker')
    if ticket['state']=='ended':return
    check(ticket['state']=='running','unresolved lease')
    pid=ticket['pid'];proc=Path('/proc')/str(pid)
    check((proc/'cwd').resolve()==home and (proc/'cmdline').read_bytes().split(b'\0')[-3:-1]==[method.encode(),b'serve'],'different command')
    born=(proc/'stat').read_text().split()[21]
    def safe():
        if len(list((proc/'task').iterdir()))!=1:return False
        if any((home/'work/p02x/outbox').glob('tmp*/*.tar')):return False
        children=(proc/'task'/str(pid)/'children').read_text().split()
        if not children:return 'sleep' in (proc/'wchan').read_text()
        if len(children)!=1:return False
        try:args=(Path('/proc')/children[0]/'cmdline').read_bytes().split(b'\0')
        except FileNotFoundError:return False
        return (args[1:2]==[b'ls-remote'] or
                (args[1:2]==[b'api'] and args[2].startswith(b'repos/') and b'--method' not in args))
    print(now(),'awaiting upload boundary',name,pid,flush=True)
    with q.LOCK.open('a') as w:
        while read(f)['state']=='running':
            if safe():
                try:fcntl.flock(w,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:
                    time.sleep(.25);continue
                try:
                    if safe() and (proc/'stat').read_text().split()[21]==born:
                        put(DATA/(name+'.handoff.json'),dict(at=now(),prior_job=name,prior_source=home.name,
                             successor=head(),state='between writes; no tar, POST or Git transaction',**FLAGS))
                        os.kill(pid,signal.SIGINT)
                        break
                finally:fcntl.flock(w,fcntl.LOCK_UN)
            time.sleep(.25)
    while read(f)['state']!='ended':time.sleep(.5)
    print(now(),'closed',name,read(f)['exit_code'],flush=True)

if __name__=='__main__':
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(2) as executor:list(executor.map(retire,(0,1)))
