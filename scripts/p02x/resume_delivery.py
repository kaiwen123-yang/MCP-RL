"""Repair D57 P02 publications after job-level retry exhaustion. No physics entry."""
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
from collections import defaultdict
import os,time,json,hashlib,tarfile,tempfile,fcntl,subprocess as sp,re,sys
from . import publish as pub
from .resident import ROOT,DATA,POOL,read,put,digest,FLAGS
from .storage import check,GH,REPO,KEYS,now
from .ladder import sha
from .retire_long import header
from w63 import delivery
PARENTS=('a6abc1fd87f685b2194be23a9af4804468299da6','465c2db47fe13ffe6c8e6ec7339d74b87392fdcb')
LEDGER=DATA/'repair'
LEASE=POOL/'jobs'
def invoke(*args):
    result=sp.run([GH,*map(str,args)],capture_output=True)
    if result.returncode:
        reason=result.stderr.decode(errors='replace').lower()
        label=next((t for t in ('tls handshake timeout','connection reset','unexpected eof','http 502','http 403','http 422','http 503','http 504','context deadline exceeded','broken pipe','connection refused','i/o timeout') if t in reason),'unconfirmed network request')
        raise RuntimeError(label)
    return json.loads(result.stdout)

def catalog(src):
    tag='p02x-'+src[:12]
    d=invoke('api','repos/'+REPO+'/releases/tags/'+tag)
    check(d['tag_name']==tag and not d['draft'],'foreign release')
    check(invoke('api','repos/'+REPO+'/commits/'+tag)['sha']==src,'tag moved')
    return d['id'],{a['name']:a for a in d['assets']}

def checkpart(path,part,src,k):
    with tarfile.open(path) as t:
        doc=json.load(t.extractfile('W63-members.json'))
        check(doc['job']==k and doc['source_commit']==src,'archive identity')
        for (p,arc,start,n,total),m in zip(part,doc['members'],strict=True):
            check((arc,start,n,total)==(m['source'],m['offset'],m['bytes'],m['original_bytes']),'extent')
            with t.extractfile(m['member']) as body,p.open('rb') as f:
                f.seek(start);size=0
                while buf:=body.read(1<<20):
                    check(buf==f.read(len(buf)),'mismatching source member')
                    size+=len(buf)
                check(size==n,'short member')

def stream_digest(part,src,k,limit=None):
    # Reconstruct the original byte stream into a hash, without writing another
    # copy of a volume that already exists at GitHub.
    if limit is None:limit=delivery.LIMIT
    h=hashlib.sha256();size=0;members=[]
    def emit(b):
        nonlocal size
        h.update(b);size+=len(b)
    for f,arc,start,n,total in part:
        name=arc if total<=limit else arc+'.offset-'+str(start)
        emit(header(name,n))
        with f.open('rb') as inp:
            inp.seek(start);left=n
            while left:
                b=inp.read(min(left,2**20));check(b,'short source');emit(b);left-=len(b)
        emit(bytes(-n%512))
        members.append(dict(member=name,source=arc,offset=start,bytes=n,original_bytes=total))
    b=json.dumps(dict(job=k,source_commit=src,members=members),ensure_ascii=False).encode()
    emit(header('W63-members.json',len(b)));emit(b);emit(bytes(-len(b)%512+1024));emit(bytes(-size%10240))
    return size,h.hexdigest()

def bind(root):
    pub.ROOT=root; pub.DATA=root/'work/p02x';pub.ACK=pub.DATA/'publication'

def pending(src):
    root=ROOT.parent/('MCP-RL-p02x-'+src[:12]);bind(root)
    state=read(pub.DATA/'state.json');g=read(pub.DATA/'graph.json')
    check(state['hash']==g['hash'] and g['sha']==src,'source graph')
    for key,r in state['tasks'].items():
        token=pub.key_for(key,r);error=pub.ACK/(token+'.error')
        if (pub.ACK/(token+'.json')).exists() or not error.exists() or read(error)['attempt']<6:continue
        if r['state']!='done':continue
        receipt=pub.DATA/(key+'.json')
        ticket=LEASE/(r['job']+'.json')
        check(sha(receipt)==r['sha256'] and read(receipt)['ok'] and sha(ticket)==r['lease_sha256']
              and read(ticket)['state']=='ended' and read(ticket)['exit_code']==0,'unsealed job')
        x=read(receipt)
        yield key,r,token,g,x

def due(p):
    if not p.exists():return True
    e=read(p)
    return e['attempt']<6 and e['after']<=time.time()
def error(p,exc):
    n=1 if not p.exists() else read(p)['attempt']+1
    reason=str(exc)[:100] if isinstance(exc,RuntimeError) else type(exc).__name__
    put(p,dict(at=now(),attempt=n,reason=reason,after=time.time()+15*2**(n-1)))
    print(now(),'publication pending',p.name,n,reason,flush=True)

def row_receipt(a,name,n,h,tag):
    record=pub.check_asset(a,name,n,h)
    check(record['browser_download_url']==f'https://github.com/{REPO}/releases/download/{tag}/{name}','asset URL')
    return record

def transfer(src,k,i,part,release_id,live,ack):
    name=f'{k}-{src[:12]}-p{i:04d}.tar'
    tag='p02x-'+src[:12];attest=LEDGER/(name+'.input.json')
    if name in live:
        n,h=stream_digest(part,src,k)
        proof=row_receipt(live[name],name,n,h,tag)
        put(ack,proof)
        print(now(),'recovered existing volume',name,n,flush=True)
        return
    with tempfile.TemporaryDirectory(dir=LEDGER) as tmp:
        path=Path(tmp)/name;delivery.tarball(path,part,src,k)
        n=path.stat().st_size;h=sha(path)
        checkpart(path,part,src,k)
        if attest.exists():check(read(attest)==dict(bytes=n,sha256=h),'changed volume')
        else:put(attest,dict(bytes=n,sha256=h))
        url=f'https://uploads.github.com/repos/{REPO}/releases/{release_id}/assets?name={name}'
        posted=invoke('api','--method','POST',url,'-H','Content-Type: application/octet-stream','--input',path)
        row_receipt(posted,name,n,h,tag)
        a=invoke('api',f'repos/{REPO}/releases/assets/'+str(posted['id']))
        check(a['id']==posted['id'],'different uploaded item')
        put(ack,row_receipt(a,name,n,h,tag))
        print(now(),'verified new volume',name,n,flush=True)

def pass_once(src):
    todo=list(pending(src))
    if not todo:return False
    lookup=LEDGER/(src[:12]+'.lookup.error')
    if not due(lookup):return False
    try:rid,live=catalog(src)
    except RuntimeError as e:
        error(lookup,e)
        return False
    if lookup.exists():lookup.rename(lookup.with_suffix('.resolved-'+str(time.time_ns())))
    batches=defaultdict(list);jobs=[];activity=False
    for k,r,token,g,x in todo:
        issue=LEDGER/(token+'.publish.error')
        if not due(issue):continue
        try:
            parts=list(delivery.volumes(pub.files_for(k,x)))
            names=[]
            for i,part in enumerate(parts,1):
                name=f'{k}-{src[:12]}-p{i:04d}.tar'
                ack=pub.ACK/(name+'.json');ep=LEDGER/(name+'.error')
                names.append(name)
                if ack.exists():
                    v=read(ack)
                    check(name in live and all(live[name][field]==v[field] for field in KEYS)
                          and live[name]['state']=='uploaded','acknowledged release changed')
                elif due(ep):
                    batches[k].append((0 if name in live else i,ep,(src,k,i,part,rid,live,ack)))
            jobs.append((k,r,token,g,x,names,issue))
        except Exception as e:error(issue,e)
    work=sorted([item for rows in batches.values() for item in rows],key=lambda x:x[0])[:12]
    if work:
        with ThreadPoolExecutor(4) as e:
            futures={e.submit(transfer,*args):ep for _,ep,args in work}
            for f in as_completed(futures):
                try:f.result()
                except Exception as exc:error(futures[f],exc)
        activity=True
    for k,r,token,g,x,names,issue in jobs:
        count=sum((pub.ACK/(n+'.json')).exists() for n in names)
        put(LEDGER/(k+'.progress.json'),dict(task=k,source=src,total=len(names),verified=count,at=now()))
        if count!=len(names):continue
        try:
            # Hold the common Git lock only during the final journal transaction.
            with (ROOT.parent/('MCP-RL-p02x-'+PARENTS[0][:12])/'work/p02x/writer').open('a') as f:
                fcntl.flock(f,fcntl.LOCK_EX)
                if (pub.ACK/(token+'.json')).exists():continue
                check(sha(pub.DATA/(k+'.json'))==r['sha256'],'changed source')
                revision=pub.publish_one(k,r,g,token)
                put(pub.ACK/(token+'.json'),dict(commit=revision,task=k,verified=now(),
                    prior_attempts=6,repair='P02 volume reconciliation',assets=count))
                print(now(),'published',k,revision,flush=True)
            activity=True
        except Exception as e:error(issue,e)
    return activity

def serve():
    check(os.getenv('W61_SLOTS') and os.getenv('W62_EFFECTIVE_EGRESS')=='autodl-academic','W61 and official egress')
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    LEDGER.mkdir(exist_ok=True,parents=True)
    with (LEDGER/'lock').open('a') as lk:
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        put(LEDGER/'launch.json',dict(at=now(),parents=PARENTS,**FLAGS))
        while True:
            changed=False
            for src in PARENTS:
                try:changed=pass_once(src) or changed
                except Exception as exc:
                    print(now(),src[:12],type(exc).__name__,flush=True)
            if not changed:
                pending_keys=[(src[:12],k) for src in PARENTS for k,*_ in pending(src)]
                if not pending_keys:
                    print(json.dumps(dict(ok=True,finished=now(),**FLAGS)));return
                time.sleep(20)
if __name__=='__main__':serve()
