"""P02 consolidated upload queue. Fixed volume extents, async replenishment and a separate Git writer."""
from concurrent.futures import ThreadPoolExecutor,wait,FIRST_COMPLETED
from collections import Counter,deque
from pathlib import Path
import os,sys,fcntl,json,time,tempfile,tarfile,io,subprocess as sp
from .resident import ROOT,PLAN,DATA,read,put,head,FLAGS,POOL
from .storage import now,check,KEYS
from .ladder import sha
from .release5 import q,first,inherited,graphs as newer
from .fast_http import Client,LinkError,route

SPEC=read(PLAN/'upload-pool.json')
STORE=q.STORE
COHORT=os.getenv('P02_UPLOADS')
FOCUS=COHORT in ('focus6','tail6','strain7','stride7','return7','chart7','seal7')
BASE_ONLY=os.getenv('P02_UPLOADS')=='base'
OWNER=ROOT.parent/('MCP-RL-p02x-'+SPEC['newer_pool'][:12])
GROUPS={k:v for k,v in q.PARENTS.items() if not BASE_ONLY or k not in newer}
if FOCUS:
    own=read(DATA/'graph.json')
    check(own['sha']==head() and own['tasks']==read(PLAN/(COHORT+'-repair.json'))['tasks'],'wrong graph')
    GROUPS={COHORT:dict(source=head(),graph=own['hash'])}
    check(COHORT not in q.PARENTS,'different publisher')
    if COHORT in ('return7','chart7','seal7'):
        GROUPS.update(read(PLAN/(COHORT+'-repair.json'))['priors'])
    q.PARENTS.update(GROUPS)
if BASE_ONLY:
    check(set(GROUPS)==set(read(PLAN/'delivery-repair.json')['parents']),'overlapping job sets')

def jobs():
    out=[]
    for name in GROUPS:
        try:out.extend(q.pending(name))
        except Exception as exc:
            put(STORE/(name+'.blocked.json'),dict(at=now(),reason=type(exc).__name__))
    return out

def concurrency():
    if not BASE_ONLY:return SLOTS
    peer=OWNER/'work/p02x/outbox/live.json'
    if not peer.exists():return SLOTS
    load=read(peer)
    return min(SLOTS,max(4,SPEC['aggregate_limit']-len(load['active'])))
LEDGERS=[ROOT.parent/('MCP-RL-p02x-'+s)/'work/p02x/outbox' for s in SPEC['previous']]
SLOTS=4 if FOCUS else SPEC['inflight']
LOG=DATA/'transfers.jsonl'

def record(kind,**data):
    row=dict(kind=kind,at=now(),unix=time.time(),**data)
    with LOG.open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
    print(row['at'],kind,data.get('name',data.get('job','')),data.get('size',''),data.get('reason',''),flush=True)

def load_prior():
    # Preserve any earlier (including exhausted) attempts and tar inputs.
    for base in LEDGERS+[q.EARLIER,q.BEFORE]:
        for pattern in ('*.event.error','*.tar.input.json','*.tar.error'):
            for f in base.glob(pattern):
                out=STORE/f.name
                if not out.exists():put(out,read(f))

def pack(path,part,src,key,limit):
    # Explicit limit per plan: never read a mutable module-level volume size
    # within transfer threads. Original W63 tar order and padding are retained.
    members=[]
    with tarfile.open(path,'w') as tar:
        for file,arc,offset,n,total in part:
            ent=tarfile.TarInfo(arc if total<=limit else arc+'.offset-'+str(offset))
            ent.size=n
            with file.open('rb') as stream:
                stream.seek(offset)
                tar.addfile(ent,stream)
            members.append(dict(member=ent.name,source=arc,offset=offset,bytes=n,original_bytes=total))
        data=json.dumps(dict(job=key,source_commit=src,members=members),ensure_ascii=False).encode()
        ent=tarfile.TarInfo('W63-members.json');ent.size=len(data)
        tar.addfile(ent,io.BytesIO(data))
    q.tx.checkpart(path,part,src,key)
    return path.stat().st_size,sha(path)

def plan(job):
    q.bind(job)
    src=job['g']['sha'];k=job['k']
    limit=q.delivery.LIMIT
    parts=list(q.delivery.volumes(q.pub.files_for(k,job['x'])))
    labels=[f'{k}-{src[:12]}-p{i+1:04d}.tar' for i in range(len(parts))]
    rec={label:q.pub.ACK/(label+'.json') for label in labels}
    return dict(job=job,k=k,src=src,limit=limit,parts=dict(zip(labels,parts)),ack=rec,
                last=0.,progress=STORE/(src[:12]+'-'+k+'.progress.json'))

def size_of(part):
    return sum(item[3] for item in part)

def transfer(client,link,p,label,catalog):
    src=p['src'];key=p['k'];limit=p['limit'];part=p['parts'][label]
    ack=p['ack'][label];rid,live=catalog;tag='p02x-'+src[:12]
    check(not ack.exists(),'already acknowledged')
    tick=time.monotonic()
    expected=STORE/(label+'.input.json')
    # Locate confirmed objects before doing any network write. A failed
    # upstream POST may leave a permanent 'starter' with a declared length.
    name=label;skipped=[]
    a=live.get(name)
    if a is not None and a['state']!='uploaded':
        check(a['state']=='starter' and not a.get('digest'),'foreign incomplete upload')
        skipped.append(int(a['id']))
    if skipped or any(k.startswith(label[:-4]+'-recover-') for k in live):
        n,h=q.tx.stream_digest(part,src,key,limit)
        if expected.exists():check(read(expected)==dict(bytes=n,sha256=h),'changed logical volume')
        if a is None or a['state']!='uploaded':
            candidates=[label[:-4]+f'-recover-{h[:16]}-{i}.tar' for i in range(1,7)]
            present=[k for k in candidates if live.get(k,{}).get('state')=='uploaded']
            if present:name=present[0]
            elif skipped:
                for candidate in candidates:
                    if candidate not in live:
                        name=candidate;break
                    stub=live[candidate]
                    check(stub['state']=='starter' and not stub.get('digest'),'ambiguous recovery volume')
                    skipped.append(stub['id'])
                else:raise ValueError('no unused recovery label')
            a=live.get(name)
    posted=STORE/(label+'.posted.json')
    if posted.exists() and a is None:
        # A successful POST followed by an interrupted GET has a stable ID.
        # Resolve the ID, never resend these bytes.
        known=read(posted);name=known['name']
        a=client.verify(link,known)
    if a is not None:
        check(a['state']=='uploaded','asset not closed')
        n,h=q.tx.stream_digest(part,src,key,limit)
        if expected.exists():check(read(expected)==dict(bytes=n,sha256=h),'changed previous input')
        q.tx.row_receipt(a,name,n,h,tag)
        action='reconciled'
        elapsed=0.;packed=0.
    else:
        with tempfile.TemporaryDirectory(dir=STORE) as td:
            path=Path(td)/label
            n,h=pack(path,part,src,key,limit)
            if expected.exists():check(read(expected)==dict(bytes=n,sha256=h),'changed previous input')
            else:put(expected,dict(bytes=n,sha256=h))
            packed=time.monotonic()-tick
            start=time.monotonic()
            with path.open('rb') as body:
                a=client.call(link,f'releases/{rid}/assets?name={name}',body=body)
            elapsed=time.monotonic()-start
            q.tx.row_receipt(a,name,n,h,tag)
            put(STORE/(label+'.posted.json'),dict(id=a['id'],name=name,size=n,digest=a['digest']))
            action='uploaded'
    live_row=client.verify(link,a)
    proof=q.tx.row_receipt(live_row,name,n,h,tag)
    if name!=label:
        proof.update(logical_name=label,incomplete_asset_ids=skipped)
    put(ack,proof)
    return dict(name=label,remote=name,size=n,sha256=h,asset_id=proof['id'],link=link,action=action,
                seconds=time.monotonic()-tick,post_s=elapsed,pack_s=packed,starter_ids=skipped)

def progress(p):
    ready=sum(f.exists() for f in p['ack'].values())
    put(p['progress'],dict(at=now(),task=p['k'],source=p['src'],verified=ready,total=len(p['ack']),
        remaining_payload_bytes=sum(size_of(p['parts'][k]) for k,f in p['ack'].items() if not f.exists())))
    return ready==len(p['ack'])

def actionable(p,catalog):
    rid,live=catalog;pending=[]
    for label,ack in p['ack'].items():
        if ack.exists():
            old=read(ack);a=live.get(old['name'])
            check(a and a['state']=='uploaded' and all(a[k]==old[k] for k in KEYS),'acknowledged asset changed')
        else:pending.append(label)
    return pending

def journal():
    # This process owns no transfer thread. Rebinding the publication module
    # therefore cannot change active packing or upload work.
    link=next((route(i) for i in range(3) if route(i)),q.OFFICIAL)
    if not link:return
    os.environ.update({k:link for k in q.ROUTE_KEYS})
    os.environ.update(GIT_CONFIG_COUNT='1',GIT_CONFIG_KEY_0='http.proxy',GIT_CONFIG_VALUE_0=link)
    batch=[]
    for job in jobs():
        if job['media']:
            src=job['g']['sha']
            f=STORE/(src[:12]+'-'+job['k']+'.progress.json')
            if not f.exists():continue
            x=read(f)
            if x['verified']!=x['total']:continue
            p=plan(job)
            if len(p['ack'])!=x['total'] or not all(f.exists() for f in p['ack'].values()):continue
        batch.append(job)
    if batch:q.post(batch)

def bridge(i):
    check(i in (1,2) and os.environ.get('SSH_CONNECTION'),'operator SSH endpoint only')
    pid,parent,born=q.owner()
    f=DATA/f'link-{i}.json'
    with (DATA/f'link-{i}.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        put(f,dict(at=now(),pid=pid,parent=parent,start=born,source=head(),**FLAGS))
        while os.getppid()==parent and not read(f).get('retire'):time.sleep(5)

def close_links():
    for i in (1,2):
        f=DATA/f'link-{i}.json'
        if route(i):put(f,dict(**read(f),retire=now()))
    if inherited():
        f=first/'work/p02x/bridge.json'
        put(f,dict(**read(f),retired=now(),reason='verified delivery backlog drained'))

def inventory():
    check(os.getenv('W61_SLOTS'),'inventory lease')
    client=Client()
    stats=[];checked=set()
    for n in q.PARENTS:
        root,d,g,rows=q.source(n)
        for k,r in rows.items():
            if r['state']!='done':continue
            token=q.pub.key_for(k,r)
            if (d/'publication'/(token+'.json')).is_file():continue
            receipt=d/(k+'.json')
            check(sha(receipt)==r['sha256'],'changed input')
            job=dict(root=root,g=g,k=k,name=n,x=read(receipt))
            p=plan(job)
            if not p['parts']:continue
            total=sum(size_of(part) for part in p['parts'].values())
            missing=sum(size_of(part) for label,part in p['parts'].items() if not p['ack'][label].exists())
            row=dict(task=k,source=g['sha'],size=total,remaining=missing,volumes=len(p['parts']),verified=sum(f.exists() for f in p['ack'].values()))
            stats.append(row);print(k,len(p['parts']),row['verified'],round(missing/2**30,3),flush=True)
            if p['limit'] not in checked:
                for label,ack in p['ack'].items():
                    if not ack.exists():continue
                    a=read(ack)
                    m,h=q.tx.stream_digest(p['parts'][label],g['sha'],k,p['limit'])
                    check(a['size']==m and a['digest']=='sha256:'+h,'different extent')
                    remote=client.verify(0,a)
                    q.tx.row_receipt(remote,label,m,h,'p02x-'+g['sha'][:12])
                    checked.add(p['limit'])
                    row['byte_identity_sample']=a
                    break
    put(DATA/'inventory.json',dict(at=now(),jobs=stats,remaining=sum(x['remaining'] for x in stats),confirmed_limits=sorted(checked),**FLAGS))
    print('payload',sum(x['remaining'] for x in stats),sorted(checked))

def serve():
    check(os.environ.get('W61_SLOTS'),'shared lease')
    locks=[]
    names=('delivery-base.lock',) if BASE_ONLY else ('delivery-queue.lock','delivery5.lock','delivery-base.lock')
    if FOCUS:names=tuple('delivery-'+name+'.lock' for name in sorted(GROUPS))
    for name in names:
        f=(q.LOCK.parent/name).open('a')
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);locks.append(f)
    for key in SPEC['retire_jobs']:
        check(read(POOL/'jobs'/(key+'.json'))['state']=='ended','former publisher still live')
    if not FOCUS:load_prior()
    client=Client()
    prepare=ThreadPoolExecutor(1,thread_name_prefix='plan')
    planning={}
    net=ThreadPoolExecutor(SLOTS,thread_name_prefix='send')
    meta=ThreadPoolExecutor(2,thread_name_prefix='catalog')
    plans={};seen=set();books={};refresh={};again={};active={};last={};recent=deque()
    published=restored=0;started=time.time();writer=None;need_post=False
    next_scan=next_status=next_post=0.
    put(STORE/'launch.json',dict(at=now(),started=started,source=head(),graphs=GROUPS,**FLAGS))
    record('start',workers=SLOTS,parents=len(GROUPS))
    while True:
        t=time.time()
        for future,entry in list(active.items()):
            if not future.done():continue
            del active[future]
            p,label,link=entry;src=p['src'];err=STORE/(label+'.error')
            try:
                result=future.result()
                if result['action']=='uploaded':
                    published+=result['size'];recent.append((t,result['size']))
                else:restored+=result['size']
                record('verified',**result)
            except Exception as exc:
                q.tx.error(err,exc)
                record('pending',name=label,link=link,reason=str(exc)[:60] if isinstance(exc,(LinkError,ValueError)) else type(exc).__name__)
                # Re-read the release after every unconfirmed write, before
                # considering this physical name again. No blind re-upload.
                again[label]=time.time()
            if progress(p):need_post=True
        for src,(future,stamp) in list(refresh.items()):
            if not future.done():continue
            del refresh[src]
            err=STORE/(src[:12]+'.listing.error')
            try:
                catalog=future.result()
                books[src]=(stamp,catalog)
                if err.exists():err.rename(err.with_suffix('.confirmed-'+str(time.time_ns())))
                record('catalog',name=src[:12],assets=len(catalog[1]))
            except Exception as exc:
                q.tx.error(err,exc)
        for future,job in list(planning.items()):
            if not future.done():continue
            del planning[future];token=job['token']
            try:
                p=future.result()
                record('planned',job=p['k'],source=p['src'],total=len(p['ack']),
                    pending_bytes=sum(size_of(p['parts'][k]) for k,f in p['ack'].items() if not f.exists()))
                plans[token]=p
                if not p['ack']:
                    progress(p);need_post=True
            except Exception as exc:
                q.tx.error(job['ep'],exc)
                seen.discard(token)
        if t>=next_scan:
            for job in jobs():
                token=job['token']
                if not job['media']:
                    need_post=True;continue
                if token in seen:continue
                seen.add(token)
                planning[prepare.submit(plan,job)]=job
            for token,p in list(plans.items()):
                if p['job']['ack'].exists():del plans[token]
                elif p.get('checked') and progress(p):need_post=True
            next_scan=t+20.
        links=[i for i in range(3) if route(i)] or [0]
        outstanding={label for p,label,i in active.values()}
        loads=Counter(i for p,label,i in active.values())
        running=Counter(p['k'] for p,label,i in active.values())
        candidates={}
        for token,p in plans.items():
            src=p['src'];recorded=books.get(src)
            if recorded and not p.get('checked'):
                try:
                    todo=actionable(p,recorded[1])
                    p['checked']=True;p['dispute']=False
                    progress(p)
                    if not todo:need_post=True
                except ValueError as exc:
                    if not p.get('dispute'):record('review',job=p['k'],reason=str(exc))
                    p['dispute']=True
            wanted=not recorded
            ready=[]
            for label,ack in p['ack'].items():
                if ack.exists() or label in outstanding:continue
                ep=STORE/(label+'.error')
                if not recorded:continue
                stamp,catalog=recorded
                if again.get(label,0)>=stamp:
                    wanted=True;continue
                if label in catalog[1] and catalog[1][label]['state']=='uploaded':rank=0
                elif ep.exists() and not q.tx.due(ep):continue
                elif label in catalog[1]:rank=1
                else:rank=2
                ready.append((rank,label))
            if wanted and src not in refresh and q.tx.due(STORE/(src[:12]+'.listing.error')):
                link=links[len(refresh)%len(links)]
                refresh[src]=(meta.submit(client.catalog,link,src),time.time())
            if ready and not p.get('dispute') and p.get('checked'):
                candidates[token]=deque(sorted(ready))
        available=concurrency()
        while len(active)<available and candidates:
            # Keep both large and small queues moving under skewed link speeds.
            # No pairwise barriers. Age breaks ties within the least loaded job.
            k=min(candidates,key=lambda x:(running[plans[x]['k']],candidates[x][0][0],last.get(x,0.)))
            rank,label=candidates[k].popleft()
            if not candidates[k]:del candidates[k]
            p=plans[k];link=min(links,key=lambda i:loads[i])
            loads[link]+=1;running[p['k']]+=1;last[k]=time.time()
            record('dispatch',name=label,link=link,size=size_of(p['parts'][label]),intent=['verify','repair','send'][rank])
            future=net.submit(transfer,client,link,p,label,books[p['src']][1])
            active[future]=(p,label,link)
        if need_post and t>=next_post and (writer is None or writer.poll() is not None):
            writer=sp.Popen([sys.executable,'-B','-u','-m','p02x.fast_delivery','journal'],cwd=ROOT,
                    stdin=sp.DEVNULL,start_new_session=True)
            next_post=t+15;need_post=False
        if t>=next_status:
            while recent and recent[0][0]<t-300:recent.popleft()
            left={p['k']:dict(total=len(p['ack']),verified=sum(a.exists() for a in p['ack'].values()),
                  bytes=sum(size_of(p['parts'][k]) for k,a in p['ack'].items() if not a.exists())) for p in plans.values()}
            put(STORE/'live.json',dict(at=now(),elapsed_s=t-started,workers=SLOTS,admission=available,connected=links,
                  active={label:i for p,label,i in active.values()},planning=len(planning),jobs=left,uploaded_bytes=published,reconciled_bytes=restored,
                  confirmed_300s_bytes=sum(b for stamp,b in recent),remaining_bytes=sum(x['bytes'] for x in left.values()),**FLAGS))
            next_status=t+5
            if not FOCUS and not BASE_ONLY and not planning and not plans and not active and not refresh and not need_post and not jobs() and (writer is None or writer.poll() is not None):
                # Include physical jobs not yet sealed. Release temporary
                # operator bridges after all visible producers are quiet.
                closed=True
                for n in q.PARENTS:
                    _,d,g,rows=q.source(n)
                    if any(r['state'] in ('waiting','submitted','running') or
                       (r['state'] in ('done','issue') and not (d/'publication'/(q.pub.key_for(k,r)+'.json')).exists()) for k,r in rows.items()):
                        closed=False;break
                if closed:close_links()
        if active or refresh or planning:wait([*active,*planning,*[f for f,t in refresh.values()]],timeout=1.,return_when=FIRST_COMPLETED)
        else:time.sleep(5)

if __name__=='__main__':
    STORE.mkdir(parents=True,exist_ok=True);q.tx.LEDGER=STORE
    if sys.argv[1]=='serve':serve()
    elif sys.argv[1]=='link':bridge(int(sys.argv[2]))
    elif sys.argv[1]=='journal':journal()
    elif sys.argv[1]=='inventory':inventory()
    else:raise SystemExit('serve, link or journal')
