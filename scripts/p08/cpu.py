"""Temporary W61 CPU headroom for P08 only. No change to jobs, slots or other limits."""
import os,fcntl,signal,time,json,sys,hashlib,datetime,subprocess
from pathlib import Path
B=Path('/root/autodl-tmp')
P=B/'MCP-RL-w61-joint/work/w61/pool'
D=B/'P08-cpu-20261215'
OLD=B/'MCP-RL-w62/work/w62/dedicated-gpu/shared-capacity.json'
PIN='90e63d1b4497402b46d5453dc827f9022f584103ff4f5cc82e7a111e71e8def3'
CG=Path('/sys/fs/cgroup')
def read(f):return json.loads(f.read_bytes())
def check(x):
    if not x:raise RuntimeError('unexpected W61 capacity or owner')
def cpu():return {k:int(v)for k,v in (s.split() for s in (CG/'cpu.stat').read_text().splitlines())}
def now():return datetime.datetime.now().astimezone().isoformat(timespec='seconds')
def live():
    other=[];ours=0
    for i in range(30):
        with (P/f'slot-{i}.lock').open() as f:
            try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                k=json.load(f)['job']
                if k.startswith('P04-dev-P8-'):ours+=1
                else:other.append(k)
    return ours,other
def change(wanted):
    with (P/'admission.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        path=P/'capacity.json'
        check(path.is_symlink() and hashlib.sha256(OLD.read_bytes()).hexdigest()==PIN)
        original=read(OLD)
        check(original['spare_cpu']==3 and len(original['cpu_groups'])==30)
        ours,foreign=live()
        prev=path.resolve()
        check(prev==OLD or (prev.parent==D and prev.name in ('cpu-0.75.json','cpu-1.5.json')))
        if foreign or not ours or (CG/'cpu.max').read_text().split()!=['2500000','100000']:wanted=3
        target=OLD if wanted==3 else D/f'cpu-{wanted}.json'
        if target!=OLD:
            obj=dict(original,spare_cpu=wanted)
            if not target.exists():
                with target.open('x')as f:json.dump(obj,f,indent=2)
            check(read(target)==obj)
        if prev!=target:
            temp=P/f'capacity-p8-{os.getpid()}.link'
            temp.symlink_to(target);os.replace(temp,path)
        check(path.resolve()==target)
        return dict(ours=ours,foreign=foreign,previous=read(prev)['spare_cpu'],reserve=read(target)['spare_cpu'])
def stopped(*args):raise SystemExit
def main():
    check(os.getenv('CODEX_HOOK')=='0' and sys.argv[1] in ('run','restore') and D.is_dir() and D.resolve()==D)
    if sys.argv[1]=='restore':
        (D/'HOLD').touch();print(change(3));return
    check(os.getenv('TMUX'))
    lock=(D/'controller.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for sig in (signal.SIGTERM,signal.SIGINT,signal.SIGHUP):signal.signal(sig,stopped)
    reg=read(D/'runtime.json')
    check(len(reg)==9 and sum(v['jobs']for v in reg.values())==575)
    last=cpu();start=time.monotonic()
    try:
        while True:
            time.sleep(4 if not (D/'latest.json').exists() else 20)
            states=[]
            for k,s in reg.items():
                q=B/('MCP-RL-p04-'+s['source'][:12])/'work/p04'/('P08-'+k)
                st=read(q/'status.json')
                check(st['registry']==s['registry'] and st['source']==s['source'])
                states.append(st)
            new=cpu();t=time.monotonic()
            cores=(new['usage_usec']-last['usage_usec'])/(t-start)/1e6
            frac=(new['nr_throttled']-last['nr_throttled'])/max(1,new['nr_periods']-last['nr_periods'])
            io=float((CG/'io.pressure').read_text().splitlines()[0].split()[1].split('=')[1])
            last,start=new,t
            finish=all(s.get('finished')for s in states) or (D/'HOLD').exists()
            want=3 if finish or frac>.1 or io>8 or cores>24.7 else (1.5 if frac>.02 or io>4 else .75)
            row=dict(at=now(),mean_cores=round(cores,3),quota_pct=round(cores*4,2),
                     throttled_fraction=round(frac,4),io_some_pct=io,**change(want))
            print(json.dumps(row),flush=True)
            tmp=D/'latest.new';tmp.write_text(json.dumps(row));tmp.replace(D/'latest.json')
            if finish:break
    finally:
        print(now(),change(3),flush=True)
if __name__=='__main__':main()
