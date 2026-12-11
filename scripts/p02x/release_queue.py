"""Cross-graph delivery. Keep transfers outside the Git lock. Never dispatch physics."""
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
from .resident import DATA,PLAN,ROOT,POOL,FLAGS,read,put,digest,head
from .storage import GH,REPO,KEYS,now,check
from .ladder import sha
from . import resume_delivery as tx
from . import publish as pub
from w63 import delivery
import os,sys,subprocess as sp,json,time,fcntl

CFG=read(PLAN/'delivery-repair.json')
PARENTS=CFG['parents']
LOCK=ROOT.parent/('MCP-RL-p02x-'+PARENTS['A']['source'][:12])/'work/p02x/writer'
BEFORE=ROOT.parent/('MCP-RL-p02x-'+CFG['predecessor'])/'work/p02x/repair'
STORE=DATA/'outbox'
ORIGINAL_LIMIT=delivery.LIMIT

def source(name):
    spec=PARENTS[name]
    root=ROOT.parent/('MCP-RL-p02x-'+spec['source'][:12])
    d=root/'work/p02x'
    graph=read(d/'graph.json');state=read(d/'state.json')
    check(graph['sha']==spec['source'] and graph['hash']==state['hash']==spec['graph'],'unregistered runtime')
    check(not (d/'PUBLISH').exists(),'another publisher owns '+name)
    return root,d,graph,state['tasks']

def pending(name):
    root,d,g,rows=source(name)
    for k,r in rows.items():
        if r['state'] not in ('done','issue'):continue
        token=pub.key_for(k,r)
        ack=d/'publication'/(token+'.json')
        if ack.exists():continue
        ep=STORE/(token+'.event.error')
        if not tx.due(ep):continue
        if r['state']=='issue':
            yield dict(name=name,k=k,r=r,g=g,root=root,ack=ack,token=token,ep=ep,x={},media=False)
            continue
        receipt=d/(k+'.json')
        job=POOL/'jobs'/(r['job']+'.json')
        check(sha(receipt)==r['sha256'] and sha(job)==r['lease_sha256'] and
              read(job)['state']=='ended' and read(job)['exit_code']==0,'unsealed '+k)
        x=read(receipt)
        check(x.get('ok') is True and read(job)['runtime']==str(root),'job binding')
        media=(d/'artifacts'/k).exists() or k in ('L3_extraction','L6_rigid_baseline') or (
               k.startswith('L7_') and x.get('job','').startswith('p02x-'))
        yield dict(name=name,k=k,r=r,g=g,root=root,ack=ack,token=token,ep=ep,x=x,media=media)

def bind(job):
    tx.bind(job['root']);pub.ACK.mkdir(exist_ok=True)
    # Older releases have immutable volume extents. Use smaller volumes only
    # for new, unpublished series on the unreliable upstream link.
    delivery.LIMIT=ORIGINAL_LIMIT if job['name'] in ('A','B') else 32*1024**2

def catalog(src):
    tag='p02x-'+src[:12]
    if pub.api('releases/tags/'+tag) is None:
        check(pub.api('commits/'+src)['sha']==src,'unpublished source')
        pub.gh('release','create',tag,'--repo',REPO,'--target',src,'--latest=false',
               '--title','P02 development '+src[:12],'--notes','Original simulation data and member manifests.')
    rid,assets=tx.catalog(src)
    if len(assets)>=30:
        page=1;assets={}
        while True:
            group=pub.api('releases/'+str(rid)+'/assets?per_page=100&page='+str(page))
            assets.update((a['name'],a) for a in group)
            if len(group)<100:break
            page+=1
    return rid,assets

def post(jobs):
    if not jobs:return
    events=[];files={};sources=[];records=[]
    for job in jobs:
        bind(job)
        try:
            f,t,k,src=pub.event(job['k'],job['r'],job['g'],job['token'])
            check(not set(f)&files.keys(),'duplicate event path')
            events.append((k,t,f));files.update(f);sources.append(src);records.append(job)
        except Exception as exc:tx.error(job['ep'],exc)
    if not events:return
    key=digest(['P02 batch',sorted(k for k,t,f in events)])
    with LOCK.open('a') as lk:
        fcntl.flock(lk,fcntl.LOCK_EX)
        try:
            revision=pub.push(files,'',key,sources[0],sources=sources,events=events)
        except Exception as exc:
            for j in records:tx.error(j['ep'],exc)
            return
        for j in records:
            put(j['ack'],dict(commit=revision,verified=now(),task=j['k'],batch=key))
        print(now(),'committed',revision,len(records),[j['k'] for j in records],flush=True)

def prior_attempt(name,ep):
    old=BEFORE/(name+'.error')
    # Keep all prior unsuccessful volume attempts in the new accounting.
    if old.exists() and not ep.exists():put(ep,read(old))
    return tx.due(ep)

def ship(job,recover_only=False):
    bind(job)
    k=job['k'];src=job['g']['sha'];short=src[:12]
    tag='p02x-'+short
    parts=list(delivery.volumes(pub.files_for(k,job['x'])))
    rid,live=catalog(src)
    tasks=[];receipts=[]
    for i,part in enumerate(parts,1):
        label=f'{k}-{short}-p{i:04d}.tar';ack=pub.ACK/(label+'.json')
        ep=STORE/(label+'.error');receipts.append(ack)
        if ack.exists():
            old=read(ack)
            check(label in live and all(live[label][key]==old[key] for key in KEYS) and
                  live[label]['state']=='uploaded','changed asset')
            continue
        if label in live:
            tx.transfer(src,k,i,part,rid,live,ack)
        elif not recover_only and prior_attempt(label,ep):
            old=BEFORE/(label+'.input.json')
            if old.exists() and not (STORE/old.name).exists():put(STORE/old.name,read(old))
            tasks.append((ep,(src,k,i,part,rid,live,ack)))
    if tasks:
        with ThreadPoolExecutor(2) as workers:
            futures={workers.submit(tx.transfer,*args):e for e,args in tasks[:2]}
            for f in as_completed(futures):
                try:f.result()
                except Exception as exc:tx.error(futures[f],exc)
    n=sum(r.exists() for r in receipts)
    put(STORE/(short+'-'+k+'.progress.json'),dict(at=now(),task=k,verified=n,total=len(parts),source=src))
    print(now(),short,k,n,'/',len(parts),flush=True)
    if n==len(parts):post([job])

def tick(mode,names):
    jobs=[]
    for name in names:
        try:jobs.extend(pending(name))
        except Exception as exc:
            if mode!='serve':raise
            put(STORE/(name+'.blocked.json'),dict(at=now(),reason=type(exc).__name__))
    light=[j for j in jobs if not j['media']]
    post(light)
    if mode=='compact':return bool(light)
    heavy=[j for j in jobs if j['media']]
    if mode=='recover':heavy=[j for j in heavy if j['name'] in ('A','B')]
    # Give small controller and evaluation archives a turn before large
    # legacy volumes. Archive scans never block the single journal writer.
    for j in sorted(heavy,key=lambda j:j['name'] in ('A','B')):
        try:ship(j,mode=='recover')
        except Exception as exc:tx.error(j['ep'],exc)
    return bool(light or heavy)

def run(mode,names):
    STORE.mkdir(parents=True,exist_ok=True)
    tx.LEDGER=STORE
    if mode!='compact':
        check(os.getenv('W61_SLOTS'),'W61 delivery lease')
        os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    with (LOCK.parent/'delivery-queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        put(STORE/'launch.json',dict(at=now(),source=head(),mode=mode,parents=names,**FLAGS))
        if mode!='serve':
            tick(mode,names)
            return
        while True:
            # A proxy outage should not consume the attempt count for every
            # pending archive. Only a real main lookup can open a delivery pass.
            waiting=False
            for n in names:
                try:
                    if next(pending(n),None):waiting=True;break
                except Exception as exc:
                    put(STORE/(n+'.blocked.json'),dict(at=now(),reason=type(exc).__name__))
            if not waiting:
                time.sleep(30)
                continue
            check_remote=sp.run(['git','ls-remote','--exit-code','origin','refs/heads/main'],capture_output=True,cwd=ROOT)
            if check_remote.returncode:
                put(STORE/'upstream.json',dict(at=now(),available=False,pending=True))
                time.sleep(60)
                continue
            put(STORE/'upstream.json',dict(at=now(),available=True,base=check_remote.stdout.decode().split()[0]))
            tick(mode,names)
            time.sleep(20)

if __name__=='__main__':
    mode=sys.argv[1];check(mode in ('compact','recover','one','serve'),'delivery mode')
    run(mode,sys.argv[2:] or list(PARENTS))
