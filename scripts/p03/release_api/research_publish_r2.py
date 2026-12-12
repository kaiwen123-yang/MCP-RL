"""New, separately identified P03 developmental jobs. Receipts only for ended leases.
Never invoke the obsolete readback workers, never fetch an asset body.
"""
import os,json,time,sys,subprocess as sp,fcntl
from pathlib import Path
import pipeline
from batch import guard
from p03.official_resume import chunks
from transport import DIR,OK,ST,PL,e,read,save,now,error,check,source
from metadata import audit_group
O=DIR/'science'
O.mkdir(exist_ok=True)
BASE=e.BASE
POOL=e.POOL
IRQ=BASE/'MCP-RL-p03-8241ebccf343/work/p03/IROS-queue'
GPQ=BASE/'MCP-RL-p03-47ed6f1f6744/work/p03/rigid-series'
POST=BASE/'MCP-RL-p03-9451a26fe8b9/work/p03/E09post'
def state(d):
    try:return read(d/'status.json')
    except FileNotFoundError:return {}
def register():
    q={k:dict(rev=v['rev'][:12],dest=k) for k,v in read(GPQ/'plan.json').items()}
    def add(key,ver,folder=None):
        k='P03-dev-'+key
        check(k not in q and len(ver)==12,'registration')
        q[k]=dict(rev=ver,dest=folder or k)
    for k,rev in [
        ('IROS-audit','77e0bfd07615'),('IROS-events-preview','d9388a077e71'),
        ('IROS-events-final','d9388a077e71'),('IROS-R1-summary','8241ebccf343'),
        ('IROS-paired-01','235fbcb32f50'),('B05','4af6071a63aa'),('B06','ce85451ff4dc'),
        ('B07','d94612c47307'),('B08','d9388a077e71'),
        ('E09pilot-mirror-7320','6bb2f7fa8edc'),('E09pilot-recover-7324','339f26553b45'),
        ('E09eval-recover-7324-24','339f26553b45')]:add(k,rev)
    for i in range(24):
        add(f'IROS-R1-{i:02d}','ce85451ff4dc' if i<4 else '8241ebccf343',f'IROS-R1/parent-{i:02d}')
    check(len(q)==98,'scientific denominator')
    for key in read(POST/'plan.json')['jobs']:
        check(key.startswith('P03-dev-E09post-'),'unexpected post job')
        add(key.removeprefix('P03-dev-'),'9451a26fe8b9')
    for suffix in ('preview','final'):add('IROS-cost-'+suffix,'842793922449')
    check(len(q)==131 and q==read(O/'plan.json'),'extended audit denominator')
    add('IROS-strata','c5a69dc73ce2')
    check(len(q)==132,'read-only extension')
    return q
def describe(plan):
    a=state(IRQ).get('rows',{});b=state(GPQ).get('rows',{})
    decisions={d.get('job'):d['state'] for d in a.values()}
    decisions.update({k:v['state'] for k,v in b.items()})
    decisions.update({k:v['state'] for k,v in state(POST).get('rows',{}).items()})
    cost=POOL/'P03-dev-IROS-cost-final.json'
    if cost.exists() and read(cost)['state']=='ended' and read(cost).get('exit_code')!=0:
        decisions['P03-dev-IROS-strata']='blocked'
    waiting=[];ready=[];done=[];bad={};blocked=[]
    for job,v in plan.items():
        p=POOL/(job+'.json')
        proof=O/(job+'.verified.json')
        if proof.exists():
            d=read(proof)
            check(d['state']=='metadata_digest_verified' and d['lease_sha256']==e.sha(p),'proof changed')
            done.append(job);continue
        if decisions.get(job) in ('blocked','reconcile','technical_failure','unissued'):
            blocked.append(job);continue
        if not p.exists():waiting.append(job);continue
        t=read(p)
        if t['state']!='ended':waiting.append(job);continue
        if t['exit_code']!=0 or t['runtime']!=str(BASE/('MCP-RL-p03-'+v['rev'])):
            bad[job]='lease_or_source';continue
        ready.append(job)
    return dict(at=now(),planned=len(plan),pending=waiting,ready=ready,verified=done,blocked=blocked,issues=bad,mode='release_api_only')
def publish(key,config):
    p=POOL/(key+'.json')
    t=read(p);root=Path(t['runtime']);src=source(root)
    check(t['job']==key and t['state']=='ended' and t['exit_code']==0 and src.startswith(config['rev']),'binding')
    path=root/'work/p03'/config['dest']
    check(path.is_dir() and path.resolve()==path and path.is_relative_to(BASE),'missing source')
    files=[p,path]
    log=root/'work/p03'/(key+'.log')
    # Keep warning counts with their corresponding original hashes; no raw
    # process output, environment dumps or credentials in release archives.
    mark=dict(id=key,lease=e.sha(p),source=src)
    if log.is_file():
        mark.update(log_sha256=e.sha(log),line_search_warning_lines=sum(b'linesearch iterations limit' in s for s in log.open('rb')))
    audit=O/(key+'.origin.json')
    if not audit.exists():save(audit,mark)
    check(read(audit)==mark,'source changed')
    files.append(audit)
    if 'E08-' in key and 'eval' not in key or 'E09-' in key and 'eval' not in key:
        rec=read(path/'receipt.json');ck=rec['checkpoint']
        check(rec['update']==512 and e.sha(path/ck['name'])==ck['sha256'],'training source')
    guard(path)
    pieces=list(chunks(files,False))
    check(pieces and sum(map(len,pieces))>2,'missing science')
    display=key.removeprefix('P03-dev-')
    check(display not in {v['key'] for v in read(DIR/'closed-inventory.json').values()},'already owned')
    # Never use e.Client or any asset-body download here.
    pipeline.locks[src]=pipeline.threading.Lock()
    targets={}
    for i,items in enumerate(pieces):
        name=f'{display}-{i:04d}.tar'
        targets[name]=dict(source=src,files=items,count=len(items),bytes=sum(f.stat().st_size for f in items),key=display)
    pipeline.targets=targets
    for name in sorted(targets):
        # A recorded POST attempt without a response is ambiguous. Require
        # the original release, listing and per-ID metadata before adopting it.
        manifest=PL/(name+'.json')
        written=DIR/(name+'.posted')
        attempts=DIR/(name+'.attempts')
        if attempts.exists() and not written.exists():
            check(manifest.exists() and len(read(attempts))>0,'attempt_without_plan')
            spec=read(manifest)
            check(spec['source']==src and spec['members']==targets[name]['count'],'manifest_drift')
            api=pipeline.Client(pipeline.proxy())
            tag='p03-dev-'+src[:12]
            rel=api.call('releases/tags/'+tag)
            check(rel['id']==spec['rid'] and rel['tag_name']==tag and not rel['draft']
                  and api.call('commits/'+tag)['sha']==src,'unknown_binding')
            item=api.listing(spec['rid']).get(name)
            check(item is not None,'ambiguous_post_absent_do_not_resend')
            info=api.call('releases/assets/'+str(item['id']))
            for z in (item,info):
                pipeline.bind(z,name,spec['size'],spec['sha256'])
            check(info['id']==item['id'],'different_ids')
            signed=dict(id=info['id'],name=name,digest=info['digest'])
            save(O/(name+'.adopted.json'),dict(signed,source=src,size=spec['size'],at=now()))
            save(written,signed)
        result=pipeline.send(name)
        check(written.exists(),'existing_unowned_name')
        pipeline.mark(name,'api_matched',asset_id=result['id'],mode='metadata_only')
    rows=audit_group(src,list(targets.items()),pipeline.proxy())
    check(len(rows)==len(pieces),'part_count')
    save(O/(key+'.verified.json'),dict(job=key,source=src,lease_sha256=e.sha(p),at=now(),state='metadata_digest_verified',assets=rows))
def worker():
    check(os.getenv('W61_SLOTS'),'no worker lease')
    guard(DIR/'lock')
    plan=read(O/'plan-r2.json')
    keys=read(O/'wave-r2.json')
    for job in keys:
        if (O/(job+'.verified.json')).exists():continue
        try:publish(job,plan[job])
        except Exception as ex:
            print(now(),job,error(ex),flush=True)
            save(O/(job+'.issue.json'),dict(at=now(),error=error(ex)))
            continue
def supervise():
    plan=register()
    if not (O/'plan-r2.json').exists():save(O/'plan-r2.json',plan)
    check(plan==read(O/'plan-r2.json'),'drift')
    retries={};after={}
    while True:
        d=describe(plan)
        stage=read(DIR/'handoff-state.json')['phase']
        eligible=[k for k in d['ready'] if retries.get(k,0)<5 and after.get(k,0)<time.time()]
        def mark(phase):
            save(O/'status.json',dict(d,at=now(),phase=phase,deadline=None,retries=retries,predecessor=stage,revision=2, review=[k for k in d['ready'] if retries.get(k,0)>=5]))
        if not d['pending'] and not any(retries.get(k,0)<5 for k in d['ready']):
            mark('needs_review' if d['ready'] or d['issues'] else 'closed_with_blocked' if d['blocked'] else 'complete');return
        if stage!='metadata_digest_verified' or not eligible:
            mark('waiting');time.sleep(60);continue
        # Science wins W61 priority. Keep waiting without a slot if clearance is low.
        if any(read(f)['state']=='waiting' for f in POOL.glob('P03-dev-*.json')):
            mark('yield_to_science');time.sleep(30);continue
        wave=eligible[:4]
        mark('dispatch')
        save(O/'wave-r2.json',wave)
        cmd=[sys.executable,'-B','scripts/w61/lease.py','--runtime',str(Path.cwd()),'--job','P03-dev-meta-wave-'+str(time.time_ns()),
             '--slots','1','--cores','1','--ram-gib','2','--gpu-mib','0','--scratch-gib','3','--',
             'nice','-n','15','ionice','-c','3',sys.executable,'-B','-u',str(DIR/'research_publish_r2.py'),'--worker']
        code=sp.call(cmd)
        for k in wave:
            if not (O/(k+'.verified.json')).exists():
                retries[k]=1+retries.get(k,0);after[k]=time.time()+60*2**retries[k]
        print(now(),'wave',code,wave,flush=True)
if __name__=='__main__':
    check(os.getenv('CODEX_HOOK')=='0','wrong environment')
    if '--worker' in sys.argv:worker()
    else:
        with (O/'writer.lock').open('a') as lk:
            fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB);supervise()
