"""D57 only. Drop clean page-cache copies of closed, delivered, idle traces.
No file content changes or unlinks. --check only measures. --once performs one
sweep. --watch tracks delivered P08 evaluations until the registered queues end.
"""
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import time

BASE=Path('/root/autodl-tmp')
POOL=BASE/'MCP-RL-w61-joint/work/w61/pool/jobs'
PUB=BASE/'P04-release-20261212-d57'
OLD={
 'P7-queue':('792db3025807','8dd2db85a213830185048d6fdd7aa9cd2081bf7aad945c3464e87c7ac43d3420',r'P7-h-0[0-4][0-9]'),
 'p07j-grid':('18f75006b39a','f99f8d4c621e6f5ea5207ddd249cac3bda3f2866730f4e810bdababf10e75405',r'J7-grid-1[12][0-9]'),
 'p07j-feedback':('121ee7ec79fa','3833fb83e1da188ffd92dedfbeebcb65db01440f97055052986abf23da172607',r'J7-feedback-1[23][0-9]'),
 'S7-rigid':('ed55f192dd8e','4b90a526eeeb08ef4710911b576498dc8f5897b1d98e1f9db50eacca94adde96',r'S7-panel-[a-z]+-791[1-6]-(now|straight|lag30)'),
 'S7-night':('7ee742344082','fe2081c1c33adb84a3d7717e8abb5a8b5ccc4456d7149d228c006e1a03062e81',r'S7-panel-[a-z]+-791[1-6]-(now|straight|lag30)')}
CURRENT={'rigid':r'r-[0-8][0-9]','learn':r'e-[a-z]+-[78][0-9]{3}-(now|straight|lag30)',
         'bench':r'b(?:3|6|9|12)-8[0-3][0-9]','candidate':r'c-9[0-4][0-9]','timing':r't-9[0-4][0-9]'}
PHYS=re.compile(r'(?:support|approach|(?:short_brake|hidden_hold)-[a-zA-Z0-9_]+)/'
                r'(?:(?:material|actuation)-[0-9]+|w55-f/(?:drift|control)-[0-9]+|domain-physics|trajectory)\.npz')
PANEL={'recordings/native500.npz','recordings/commands.npz'}

def check(v,m):
    if not v:
        raise ValueError(m)

def load(f):
    return json.loads(f.read_bytes())

def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()

def available():
    c=Path('/sys/fs/cgroup')
    m=dict(line.split() for line in (c/'memory.stat').read_text().splitlines())
    return dict(available_mib=round((int((c/'memory.max').read_text())-int((c/'memory.current').read_text())+
                                    int(m['inactive_file']))/2**20,2),
                active_file_mib=round(int(m['active_file'])/2**20,2))

def busy():
    paths=set()
    for p in Path('/proc').glob('[0-9]*'):
        try:
            for fd in (p/'fd').iterdir():
                try:
                    s=os.readlink(fd)
                except FileNotFoundError:
                    continue
                if s.endswith('.npz'):
                    paths.add(s)
            with (p/'maps').open(errors='replace') as file:
                for line in file:
                    if '.npz' in line:
                        paths.add(line.split(None,5)[-1].strip())
        except (FileNotFoundError,ProcessLookupError):
            continue
    return paths

def verify(root,rev,k,entry,group):
    path=root/'work/p04'/k
    ticket=POOL/(k+'.json')
    lease=load(ticket)
    digest=sha(ticket)
    check(lease['job']==k and lease['runtime']==str(root) and lease['state']=='ended' and lease['exit_code']==0,'lease')
    check(path.resolve()==path and (path.parent/(k+'.issued')).read_text().strip()==rev,'issue')
    receipt=load(PUB/'complete'/ticket.name)
    check(receipt['job']==k and receipt['source']==rev and receipt['ticket_sha256']==digest and receipt['assets'],'delivery')
    for j,a in enumerate(sorted(receipt['assets'],key=lambda x:x['name'])):
        name=k+f'-{j:04d}.tar'
        check(a['source']==rev and a['state']=='uploaded' and a['id']>0 and a['name']==name and a['size']>0 and
              a['url']=='https://github.com/kaiwen123-yang/MCP-RL/releases/download/'+a['tag']+'/'+name
              and re.fullmatch('[0-9a-f]{64}',a['sha256']) and load(PUB/'proofs'/(name+'.json'))==a and
              all(a.get(x)==y for x,y in load(PUB/'plans'/name).items()),'GitHub proof')
    result=path/('receipt.json' if group.startswith('S7-') else 'result.json')
    expected=entry.get('result',entry.get('receipt',entry.get('receipt_sha',entry.get('result_sha'))))
    check(sha(result)==expected and digest==entry.get('lease',entry.get('lease_sha',entry.get('ticket_sha',digest))),'registry')
    r=load(result)
    check(r['id']==k and r['source']==rev and not r.get('blocked'),'identity')
    if group.startswith('S7-') or group=='learn':
        check(r['stops']['n']==320 and (r.get('ok') or r.get('status')=='scored'),'score')
        return [path/s for s in PANEL]
    if group=='rigid':
        check(r['status']=='complete' and r['physical']==320 and 'traces.npz' in r['files'],'fork')
        return [path/'traces.npz']
    check(r['status'] in ('complete','no_decision','no_source'),'native')
    return [f for f in path.rglob('*.npz') if PHYS.fullmatch(f.relative_to(path).as_posix())]

def resident(paths):
    total=0
    for i in range(0,len(paths),200):
        s=subprocess.check_output(['fincore','-r','-n','-b','-o','RES','--',*paths[i:i+200]],text=True)
        total+=sum(map(int,s.splitlines()))
    return total

def process(files,dry):
    selected=[]
    skipped=0
    for f in files:
        try:
            z=f.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISREG(z.st_mode) and z.st_nlink==1 and z.st_size>=262144 and f.resolve()==f:
            selected.append((f,z))
    before=resident([f for f,z in selected])
    if not before:
        return dict(files=len(selected),resident_before=0,resident_after=0,busy_skips=0)
    opened=busy()
    for f,z in selected:
        if str(f) in opened:
            skipped+=1
            continue
        if dry:
            continue
        fd=os.open(f,os.O_RDONLY|os.O_NONBLOCK|os.O_NOFOLLOW)
        try:
            now=os.fstat(fd)
            check(os.path.samestat(z,now) and now.st_nlink==1 and (now.st_size,now.st_mtime_ns)==(z.st_size,z.st_mtime_ns),'changed')
            os.posix_fadvise(fd,0,0,os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
    after=before if dry else resident([f for f,z in selected])
    return dict(files=len(selected),resident_before=before,resident_after=after,busy_skips=skipped)

def sweep(done,dry):
    groups=[]
    finished=True
    errors={}
    for group,(prefix,pin,regex) in OLD.items():
        q=BASE/('MCP-RL-p04-'+prefix)/'work/p04'/group
        s=load(q/'status.json')
        check(s['source'].startswith(prefix) and s.get('plan',s.get('plan_sha'))==pin==sha(q/'plan.json')
              and s['finished'] and not s.get('issues'),'legacy source '+group)
        groups.append((group,q,s['source'],s['rows'],regex))
    for g,regex in CURRENT.items():
        for f in BASE.glob('MCP-RL-p04-*/work/p04/P08-'+g+'/status.json'):
            q=f.parent
            s=load(f)
            plan=load(q/'plan.json')
            check(q.parents[2].name=='MCP-RL-p04-'+s['source'][:12] and s['source']==plan['source'] and
                  plan['line']==g and s['registry']==sha(q/'plan.json') and set(s['tasks'])==set(plan['rows']),'P08 source')
            finished=finished and bool(s.get('finished'))
            groups.append((g,q,s['source'],s['tasks'],'P8-'+regex))
    stats={}
    before=available()
    for group,q,rev,entries,regex in groups:
        todo={}
        for key,entry in entries.items():
            k='P04-dev-S7-'+key if group.startswith('S7-') else key
            if not re.fullmatch('P04-dev-'+regex,k) or k in done or k=='P04-dev-P7-h-000':
                continue
            if entry.get('stage',entry.get('state'))!='done':
                continue
            if group in CURRENT and not entry.get('assets'):
                continue
            try:
                todo[k]=verify(q.parents[2],rev,k,entry,group)
            except Exception as exc:
                errors[k]=repr(exc)
        if todo:
            try:
                row=process([f for fs in todo.values() for f in fs],dry)
            except (OSError,ValueError,subprocess.CalledProcessError) as exc:
                errors[group]=repr(exc)[:200]
                continue
            stats[group]=dict(row,jobs=len(todo))
            if not row['busy_skips']:
                done.update(todo)
    return dict(at=datetime.datetime.now().astimezone().isoformat(timespec='seconds'),before=before,after=available(),
          groups=stats,processed=len(done),errors=errors,finished=finished,dry=dry)

if __name__=='__main__':
    check(sys.argv[1:] in (['--check'],['--once'],['--watch']) and os.getenv('CODEX_HOOK')=='0','mode')
    mode=sys.argv[1]
    if mode!='--check':
        lock=os.open(PUB,os.O_DIRECTORY|os.O_RDONLY)
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    done=set()
    while True:
        row=sweep(done,mode=='--check')
        print(json.dumps(row),flush=True)
        if mode!='--watch' or row['finished'] or (PUB/'P08-PAGES-HOLD').exists():
            break
        time.sleep(90)
