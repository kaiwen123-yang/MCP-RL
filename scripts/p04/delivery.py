"""D57-only release service. No execution, archive relay, overwrite or deletion."""
from p03.release_api import transport as tx
from p03.official_resume import source
from p03.evidence import BASE,POOL,pack,sha
from p02x.resident import put,read
from pathlib import Path
import os,re,time,sys,fcntl,tempfile,subprocess,json
D=BASE/'P04-release-20261212-d57'
tx.DIR=D
def check(value,label):
    if not value: raise ValueError(label)
def bind_source(c,rev):
    tag='p04-dev-'+rev[:12]
    check(c.call('commits/'+rev)['sha']==rev,'GitHub source missing')
    r=c.call('releases/tags/'+tag,missing=True)
    if r is None:
        old=c.call('git/ref/tags/'+tag,missing=True)
        if old:check(c.call('commits/'+tag)['sha']==rev,'tag conflict')
        r=c.call('releases',obj=dict(tag_name=tag,target_commitish=rev,make_latest='false',
            name='P04 simulation '+rev[:12],body='D57 simulation and offline data. See docs/S1_DAILY_WORKLOG.md.'))
    check(r['tag_name']==tag and not r['draft'] and c.call('commits/'+tag)['sha']==rev,'release conflict')
    return tag,r['id']
def closed(f):
    rec=read(f)
    k=f.stem
    root=Path(rec['runtime'])
    check(rec['job']==k and root.parent==BASE and root.resolve()==root and root.name.startswith('MCP-RL-p04-'),'scope')
    out=root/'work/p04'
    rev=(out/(k+'.issued')).read_text().strip()
    check(root.name=='MCP-RL-p04-'+rev[:12] and source(root)==rev,'runtime identity')
    check(rec['state']=='ended' and rec['exit_code']==0,'open or interrupted')
    d=out/k
    q=re.fullmatch(r'P04-dev-(P[1-4]|P3U|P3F|P2R)-(\d\d)',k)
    if q:d=out/q[1]/('parent-'+q[2])
    check(d.is_dir() and d.resolve()==d and any((d/h).exists() for h in ('result.json','receipt.json','summary.json','ledger.json')),'missing receipt '+k)
    paths=[f,out/(k+'.issued')]
    for a in sorted(d.rglob('*')):
        if a.is_symlink():
            check(k=='P04-dev-force-summary' and a.is_dir() and a.resolve().is_relative_to(BASE),'unexpected symlink')
            continue
        if a.is_file():
            check(a.resolve()==a and not a.name.startswith('.') and (a.name in ('r60-current-call.bin','r60-python-stacks.log') or a.suffix in ('.json','.jsonl','.npz','.npy','.pt','.xml','.csv','.tsv','.txt','.md','.gz','.parquet','.error')), 'unclassified member '+a.name)
            paths.append(a)
    return rev,paths
def push(c,rev,tag,rid,name,files):
    target=D/'plans'/name
    proof=D/'proofs'/(name+'.json')
    stamp=D/'posted'/(name+'.json')
    with tempfile.TemporaryFile(dir=D) as f:
        size,digest=pack(f,files)
        plan=dict(name=name,source=rev,rid=rid,tag=tag,size=size,sha256=digest,members=len(files))
        if target.exists():check(plan==read(target),'sealed plan drift')
        else:put(target,plan)
        a=c.listing(rid).get(name)
        if a is None:
            check(not proof.exists() and not stamp.exists(),'posted id missing')
            attempt=D/'attempts'/name
            log=read(attempt) if attempt.exists() else []
            check(len(log)<6,'attempt limit')
            put(attempt,log+[tx.now()])
            a=c.call(f'releases/{rid}/assets?name={name}',body=f)
            put(stamp,dict(id=a['id']))
        tx.bind(a,name,size,digest)
        if stamp.exists():check(read(stamp)['id']==a['id'],'asset replaced')
        row=c.call('releases/assets/'+str(a['id']))
        tx.bind(row,name,size,digest)
        check(row['id']==a['id'],'id conflict')
        result=dict(plan,id=a['id'],url=row['browser_download_url'],state=row['state'],route=c.route,at=tx.now(),verification='GitHub asset id, name, size and SHA256; no download')
        put(proof,result)
        print(tx.now(),name,size,a['id'],flush=True)
        return result
def send(ticket,c,cache):
    rev,files=closed(ticket)
    if rev not in cache:cache[rev]=bind_source(c,rev)
    tag,rid=cache[rev]
    groups=[[]];size=0
    for a in files:
        n=a.stat().st_size
        check(n<=1150*1024**2,'member needs subdivision')
        if size+n>1150*1024**2:groups.append([]);size=0
        groups[-1].append(a);size+=n
    assets=[push(c,rev,tag,rid,f'{ticket.stem}-{i:04d}.tar',group) for i,group in enumerate(groups)]
    return dict(job=ticket.stem,source=rev,assets=assets,ticket_sha256=sha(ticket))
def main():
    check(os.getenv('TMUX') and os.environ.get('CODEX_HOOK')=='0','tmux only')
    D.mkdir(mode=0o700,exist_ok=True)
    for q in ['plans','proofs','posted','attempts','complete']:(D/q).mkdir(exist_ok=True)
    lock=(D/'writer.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    cache={};fail={};next_try={};tries={};c=None;expiry=0.
    while True:
        completed=[];pending=[];issues={};recovered={}
        for f in sorted(POOL.glob('P04-dev-*.json')):
            if read(f)['state']!='ended':pending.append(f.stem);continue
            if read(f)['exit_code']!=0:issues[f.stem]='failed W61 ticket';continue
            plan=D/'complete'/f.name
            if not plan.exists() and time.monotonic()>=next_try.get(f.stem,0):
                try:
                    if c is None or time.monotonic()>expiry:
                        c=tx.Client(tx.pick());expiry=time.monotonic()+240
                    put(plan,send(f,c,cache))
                    fail.pop(f.stem,None)
                except Exception as exc:
                    c=None
                    tries[f.stem]=n=tries.get(f.stem,0)+1
                    fail[f.stem]=tx.error(exc)
                    next_try[f.stem]=time.monotonic()+min(900,15*2**min(6,n))
                    print(tx.now(),f.stem,fail[f.stem],flush=True)
            if plan.exists():completed.extend(read(plan)['assets'])
        check(len({a['id'] for a in completed})==len(completed),'duplicate ID')
        if 'P04-dev-B09' in issues and (D/'complete/P04-dev-B09rank.json').exists():
            fix=read(POOL/'P04-dev-B09rank.json')
            rec=read(Path(fix['runtime'])/'work/p04/P04-dev-B09rank/recovery.json')
            check(rec['original_sha']==sha(POOL/'P04-dev-B09.json'),'B09 changed')
            recovered['P04-dev-B09']=dict(original=issues.pop('P04-dev-B09'),via='P04-dev-B09rank',new_integrations=0)
        if 'P04-dev-force-negative' in issues and (D/'complete/P04-dev-force-negative-r1.json').exists():
            fix=read(POOL/'P04-dev-force-negative-r1.json')
            rec=read(Path(fix['runtime'])/'work/p04/P04-dev-force-negative-r1/recovery.json')
            check(rec['original_sha']==sha(POOL/'P04-dev-force-negative.json'),'force predecessor changed')
            recovered['P04-dev-force-negative']=dict(original=issues.pop('P04-dev-force-negative'),via='P04-dev-force-negative-r1',new_training=0)
        old='P04-dev-X5-bench'
        retry=old+'-r1'
        if old in issues and (D/'complete'/(retry+'.json')).exists():
            # A refused preflight is kept as failed in W61. Resolve delivery only
            # when the exact failed ticket was included in the verified R1 asset.
            try:
                fixed=read(POOL/(retry+'.json'))
                proof=read(D/'complete'/(retry+'.json'))
                target=Path(fixed['runtime'])/'work/p04'/retry
                rc=read(target/'receipt.json');history=read(target/'recovery.json')
                check(fixed['state']=='ended' and fixed['exit_code']==0 and rc['ok'] and len(rc['rows'])==8,'incomplete benchmark')
                check(proof['ticket_sha256']==sha(POOL/(retry+'.json')) and
                      rc['files']['recovery.json']==sha(target/'recovery.json'),'unverified R1')
                check(history['original_sha']==sha(POOL/(old+'.json')) and history['old_samples']==0 and
                      history['error']['message']=='four cores required' and history['original']==read(POOL/(old+'.json')),'preflight changed')
                check(proof['assets'] and all(a['state']=='uploaded' for a in proof['assets']),'no posted proof')
                recovered[old]=dict(original=issues.pop(old),via=retry,original_samples=0,
                    recovered_samples=len(rc['rows']),asset_ids=[a['id']for a in proof['assets']])
            except Exception as exc:
                issues[old]='recovery mismatch '+type(exc).__name__
        put(D/'delivery.json',dict(at=tx.now(),verified=len(completed),bytes=sum(a['size'] for a in completed),recovered=recovered,
            active=pending,issues={**issues,**fail},assets=completed))
        if (D/('retire-'+Path(__file__).resolve().parents[2].name)).exists():break
        if (D/'finish').exists() and not pending and not fail:break
        time.sleep(15)
if __name__=='__main__':main()
