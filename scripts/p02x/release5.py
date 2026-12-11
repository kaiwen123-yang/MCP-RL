"""Ship a disjoint set of D57 graphs. Reuse the original Git writer and volume protocol."""
import os,sys,time,fcntl,subprocess as sp
from pathlib import Path
from . import release_queue as q
from .resident import DATA,ROOT,PLAN,POOL,FLAGS,head,read,put
from .storage import now,check

cfg=read(PLAN/'delivery5.json')
graphs=cfg['graphs']
check(not set(graphs)&q.PARENTS.keys(),'duplicate delivery owner')
q.PARENTS.update(graphs)
first=ROOT.parent/('MCP-RL-p02x-'+cfg['publisher'][:12])
bridge=first/'work/p02x/bridge.json'

def inherited():
    if not bridge.is_file():return False
    a=read(bridge)
    if a.get('retired') or a['source']!=cfg['publisher']:return False
    p=Path('/proc')/str(a['pid'])
    try:
        fields=(p/'stat').read_text().split()
        return (fields[21]==a['start'] and int(fields[3])==a['parent'] and
                (p/'cwd').resolve()==first and b'p02x.release_queue' in (p/'cmdline').read_bytes())
    except FileNotFoundError:return False

def route():
    link=inherited()
    url='http://127.0.0.1:17985' if link else q.OFFICIAL
    if not url:return False
    os.environ.update({k:url for k in q.ROUTE_KEYS})
    os.environ.update(GIT_CONFIG_COUNT='1',GIT_CONFIG_KEY_0='http.proxy',GIT_CONFIG_VALUE_0=url)
    r=sp.run(['git','ls-remote','--exit-code','origin','refs/heads/main'],capture_output=True,cwd=ROOT)
    put(q.STORE/'upstream.json',dict(at=now(),route='ssh' if link else 'academic',available=r.returncode==0))
    return r.returncode==0

def jobs():
    out=[]
    for n in graphs:
        try:out.extend(q.pending(n))
        except Exception as exc:
            put(q.STORE/(n+'.blocked.json'),dict(at=now(),reason=type(exc).__name__))
    return out

def serve():
    check(os.getenv('W61_SLOTS'),'delivery lease')
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    q.STORE.mkdir(parents=True,exist_ok=True)
    q.tx.LEDGER=q.STORE
    with (q.LOCK.parent/'delivery5.lock').open('a') as lk:
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        put(q.STORE/'launch.json',dict(at=now(),parents=graphs,source=head(),**FLAGS))
        # One two-volume wave per turn. A long upload cannot own the Git lock.
        last={}
        while True:
            rows=jobs()
            if not rows or not route():
                time.sleep(20)
                continue
            q.post([j for j in rows if not j['media']])
            heavy=[j for j in rows if j['media']]
            if not heavy:continue
            j=min(heavy,key=lambda x:(last.get(x['token'],0),x['r']['finished_unix']))
            try:q.ship(j)
            except Exception as exc:q.tx.error(j['ep'],exc)
            last[j['token']]=time.time()
            if len(heavy)==1:time.sleep(5)

if __name__=='__main__':
    if sys.argv[1]=='serve':serve()
    elif sys.argv[1]=='compact':
        q.STORE.mkdir(parents=True,exist_ok=True)
        q.tx.LEDGER=q.STORE
        with (q.LOCK.parent/'delivery5.lock').open('a') as lk:
            fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
            q.post([j for j in jobs() if not j['media']])
    else:raise SystemExit('serve or compact')
