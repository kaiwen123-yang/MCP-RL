"""Profile full payloads and serialization, including every COW child and W61 owner.
No sampler threads in a process that may fork a physical branch.
"""
import os,sys,resource,time,subprocess,select
from pathlib import Path
from .memory_tree import tree,account,read,put,now
from .common import ROOT,W,POOL,check

def probe(key,pid):
    ticket=read(POOL/(key+'.json'))
    check(ticket['job']==key and ticket['pid']==pid and ticket['runtime']==str(ROOT)
          and ticket['state']=='running','unknown sample root')
    owner=ticket['owner_pid']
    peak={}
    start=time.monotonic()
    while True:
        account(peak,tree(owner,ROOT),time.time())
        if select.select([0],[],[],.25)[0]:
            done=os.read(0,1)
            if done!=b'1':return
            account(peak,tree(owner,ROOT),time.time())
            break
    check(peak.get('samples',0)>0,'empty sample')
    put(W/key/'peak.json',dict(job=key,source=os.environ['P04_SHA'],at=now(),units='KiB',
        demand=ticket['demand'],duration_s=time.monotonic()-start,**peak))

def instrument(runner):
    def run(out,row,rev):
        key=out.name
        p=subprocess.Popen([sys.executable,'-B','-m','p14.meter',key,str(os.getpid())],
                 stdin=subprocess.PIPE,cwd=ROOT)
        try:
            result=runner(out,row,rev)
        finally:
            if p.poll() is None:
                p.communicate(b'1')
        check(p.returncode==0,'no valid memory profile')
        profile=read(out/'peak.json')
        profile.update(worker_hwm=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            child_hwm=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
            kind=row['kind'],args=row['args'])
        torch=sys.modules.get('torch')
        if torch and torch.cuda.is_initialized():
            profile.update(cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
                           cuda_reserved_bytes=torch.cuda.max_memory_reserved())
        put(out/'memory.json',profile)
        print('PSS peak KiB',profile['pss'],'largest process HWM',profile['single_hwm'],flush=True)
        return result
    return run

if __name__=='__main__':probe(sys.argv[1],int(sys.argv[2]))
