"""Per-W61 job Linux memory accounting. The sampler never changes a ticket or a process."""
import os,json,time,sys,hashlib,fcntl
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo

BASE=Path('/root/autodl-tmp')
POOL=BASE/'MCP-RL-w61-joint/work/w61/pool/jobs'
OPS=BASE/'P14-measure-20261223'
REV='037bd64859d0461c3fe74b9c5bb9dfa2ff1dabb6'
R=BASE/('MCP-RL-p04-'+REV[:12])
def now():return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')
def read(p):return json.loads(p.read_bytes())
def put(p,v):
    f=p.with_suffix('.%d.tmp'%os.getpid())
    f.write_text(json.dumps(v,sort_keys=True,ensure_ascii=False)+'\n')
    f.replace(p)
def stats(f,keys):
    return {k[:-1]:int(n) for k,n,*_ in (x.split() for x in f.read_text().splitlines()) if k[:-1] in keys}
def tree(pid,root):
    todo=[pid];seen=set();parts=[]
    while todo:
        k=todo.pop()
        if k in seen:continue
        p=Path('/proc')/str(k)
        try:
            if (p/'cwd').resolve()!=root:continue
            if k!=pid and int((p/'stat').read_text().split()[3]) not in seen:continue
            seen.add(k)
            todo.extend(map(int,(p/'task'/str(k)/'children').read_text().split()))
            d=stats(p/'smaps_rollup',('Pss','Pss_Anon','Pss_File','Pss_Shmem','Rss'))
            d.update(stats(p/'status',('VmHWM',)))
            if 'Pss' in d:parts.append(d)
        except (OSError,ValueError,IndexError):pass
    if not parts:return {}
    return dict(pss=sum(x['Pss'] for x in parts),anon=sum(x.get('Pss_Anon',0) for x in parts),
        rss=sum(x.get('Rss',0) for x in parts),single_hwm=max(x.get('VmHWM',0)for x in parts),processes=len(parts))

def account(e,v,t):
    if not v:return
    if 'first' not in e:e.update(first=t,samples=0)
    e.update(last=t,samples=e['samples']+1,gap=max(e.get('gap',0),t-e.get('last',t)))
    for k,x in v.items():
        if x>e.get(k,0):
            e[k]=x
            if k=='pss':e['at_peak']=t

def watch():
    home=OPS/'measure'
    home.mkdir(exist_ok=True)
    with (home/'owner.lock').open('a')as fh:
        fcntl.flock(fh,fcntl.LOCK_EX|fcntl.LOCK_NB)
        info=home/'latest.json'
        seen=read(info)['jobs'] if info.exists()else {}
        last=0
        while True:
            active=[]
            for f in sorted(POOL.glob('P04-dev-PX14R-*.json')):
                j=read(f);k=f.stem
                if j['runtime']!=str(R) or j['job']!=k:continue
                if j['state']=='ended' and k in seen:
                    seen[k].update(complete=True,exit_code=j['exit_code'],ended=j['ended'])
                    continue
                if j['state']!='running':continue
                active.append(k)
                t=time.time()
                e=seen.setdefault(k,dict(started=j['started'],complete=False,first_age_s=t-datetime.fromisoformat(j['started']).timestamp()))
                account(e,tree(j['owner_pid'],R),t)
                try:
                    live=read(R/'work/p04'/k/'live.json')
                    arm=live.get('phase')
                    if arm:e.setdefault('arms',{})[arm]=e.get('pss',0)
                except (OSError,ValueError):pass
            done=(R/'work/p04/P14R/complete.json').exists() or (OPS/'R-superseded.json').is_file()
            if time.monotonic()-last>4 or done:
                put(info,dict(units='KiB, sampled process tree PSS including W61 owner; RSS double counts shared pages',at=now(),
                    source=REV,code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),jobs=seen,active=active,done=done))
                last=time.monotonic()
            if done and not active:return
            time.sleep(.5 if active else 2)
if __name__=='__main__':watch()
