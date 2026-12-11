"""Single D57 writer for closed products and Beijing-time events. Never changes a runtime index."""
import json,fcntl,tempfile,subprocess as sp,time,os,tarfile
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
from p01 import journal
from p01.delivery import SECRET
from w63 import delivery
from .resident import DATA,ROOT,head,read,put,digest,FLAGS
from .storage import GH,REPO,KEYS,now,check
from .ladder import sha

BOOK='docs/S1_DAILY_WORKLOG.md'
ACK=DATA/'publication'
OUT='results/terrain_memory/p02'
REF='refs/heads/main'

def public(x):
    if isinstance(x,dict):return {k:public(v) for k,v in x.items() if k not in ('pid','child','owner_pid','worker_pid')}
    if isinstance(x,list):return [public(v) for v in x]
    if type(x)==str:
        if SECRET.search(x.encode()):raise ValueError('sensitive text')
        if x.startswith('/'):return Path(x).name
    return x

def dump(x):return (json.dumps(public(x),allow_nan=False,ensure_ascii=False,sort_keys=True)+'\n').encode()

def gh(*args):
    p=sp.run([GH,*args],cwd=ROOT,capture_output=True)
    if p.returncode:
        if 'api' in args and b'HTTP 404' in p.stderr:return None
        raise RuntimeError('GitHub request unconfirmed')
    return p.stdout

def api(part):
    data=gh('api','repos/'+REPO+'/'+part)
    return json.loads(data) if data else None

def check_asset(a,name,size,h):
    check(a['state']=='uploaded' and a['name']==name and a['size']==size and a['digest']=='sha256:'+h,'asset mismatch')
    return {k:a[k] for k in KEYS}

def upload(path,src):
    tag='p02x-'+src[:12]; endpoint='releases/tags/'+tag
    live=api(endpoint)
    if live is None:
        check(api('commits/'+src)['sha']==src,'unpublished source')
        gh('release','create',tag,'--repo',REPO,'--target',src,'--latest=false',
           '--title','P02 development '+src[:12],'--notes','Original simulation data and member manifests.')
        live=api(endpoint)
    check(live['tag_name']==tag and api('commits/'+tag)['sha']==src,'tag drift')
    size=path.stat().st_size;h=sha(path)
    names={r['name']:r for r in live['assets']}
    if path.name not in names:
        gh('release','upload',tag,str(path),'--repo',REPO)
        names={r['name']:r for r in api(endpoint)['assets']}
    row=names[path.name]
    a=api('releases/assets/'+str(row['id']))
    check(a['id']==row['id'],'changed asset')
    return check_asset(a,path.name,size,h)

def files_for(k,x):
    paths=[]
    if k=='L3_extraction':paths.append((DATA/'rr5k.npz','derived/rr5k.npz'))
    folder=DATA/'artifacts'/k
    if folder.exists():
        paths.extend((p,'artifacts/'+str(p.relative_to(folder))) for p in folder.rglob('*') if p.is_file())
    allowed=ROOT/'work'
    if k=='L5T_capture4':
        from .tail6 import PREVIOUS,CHILD
        allowed=PREVIOUS
        files=list(CHILD.rglob('*'))+list((PREVIOUS/'prefix').rglob('*'))+[PREVIOUS/'prefix.json',CHILD.with_suffix('.issued')]
        paths.extend((f,'captured/'+str(f.relative_to(PREVIOUS))) for f in files if f.is_file())
        # The separately generated binding belongs to this graph.
        marker=folder/'binding.json'
        check(marker.is_file() and not SECRET.search(marker.read_bytes()),'capture binding')
        paths=[(f,n) for f,n in paths if f!=marker]
        yield marker,'binding.json'
    if k=='L6_rigid_baseline':
        run=DATA/'training/baseline'
        for p in run.iterdir():
            if p.is_file():paths.append((p,'training/'+p.name))
    if k.startswith('L7_') and x.get('job','').startswith('p02x-'):
        if k.startswith('L7_closed_brake'):
            from .follow import FIRST
            allowed=FIRST/'work'
        delivery.WORK=allowed/'w63'
        paths+=delivery.originals(x['job'])
    for p,n in sorted(paths,key=lambda x:x[1]):
        if p.suffix not in ('.npz','.json','.jsonl','.bin','.mjb','.xml','.csv','.mp4','.pt','.issued','.failed'):continue
        check(p.resolve()==p and p.is_relative_to(allowed) and not SECRET.search(n.encode()),'unbound member')
        if p.suffix in ('.json','.jsonl','.csv','.xml','.issued','.failed'):
            with p.open('rb') as f:
                for line in f:check(not SECRET.search(line),'sensitive original')
        yield p,n

def artifacts(k,x,src):
    acks=[]
    for i,part in enumerate(delivery.volumes(files_for(k,x)),1):
        name=f'{k}-{src[:12]}-p{i:04d}.tar';proof=ACK/(name+'.json')
        if proof.exists():
            acks.append(read(proof));continue
        with tempfile.TemporaryDirectory(dir=ACK) as d:
            path=Path(d)/name;delivery.tarball(path,part,src,k)
            with tarfile.open(path) as t:
                doc=json.load(t.extractfile('W63-members.json'))
                check(doc['source_commit']==src and doc['job']==k,'provenance')
                for (p,arc,off,n,total),a in zip(part,doc['members'],strict=True):
                    check(a['source']==arc and a['offset']==off and a['bytes']==n and a['original_bytes']==total,'extent')
                    with t.extractfile(a['member']) as got,p.open('rb') as inp:
                        inp.seek(off);size=0
                        while b:=got.read(1<<20):
                            check(b==inp.read(len(b)),'archive contents');size+=len(b)
                        check(size==n,'short member')
            ack=upload(path,src)
            put(proof,ack);acks.append(ack)
    return acks

def push(files,section,key,src,*,sources=(),events=()):
    with tempfile.TemporaryDirectory(dir=ACK) as d:
        env=dict(os.environ,GIT_INDEX_FILE=str(Path(d)/'index'),GIT_TERMINAL_PROMPT='0',GIT_NO_REPLACE_OBJECTS='1',
            GIT_AUTHOR_NAME='P02 D57',GIT_COMMITTER_NAME='P02 D57',GIT_AUTHOR_EMAIL='p02@users.noreply.github.com',
            GIT_COMMITTER_EMAIL='p02@users.noreply.github.com')
        run=lambda *args,data=None:journal.git(ROOT,env,*args,data=data)
        fetch,url=journal.origin(run)
        remote=lambda:run('ls-remote','--exit-code',fetch,REF).split()[0].decode()
        base=remote()
        run('fetch','--no-tags','--no-write-fetch-head','--refmap=',fetch,base)
        run('merge-base','--is-ancestor',src,base)
        for sha1 in set(sources):
            run('merge-base','--is-ancestor',sha1,base)
        book=run('show',base+':'+BOOK)
        # Detect independently acknowledged records before appending a batch.
        # A lost push response may leave a mixture of old and new events.
        if events:
            section=''
            for token,text,payload in events:
                single=('<!-- P02 '+token+' -->').encode()
                if single in book:
                    for path,blob in payload.items():
                        check(run('show',base+':'+path)==blob,'ambiguous remote event')
                else:
                    section+=single.decode()+'\n'+text+'\n'
            if not section:return base
        marker=('<!-- P02 '+key+' -->').encode()
        if marker in book:
            for p,b in files.items():check(run('show',base+':'+p)==b,'ambiguous prior push')
            return base
        run('read-tree',base)
        updates=dict(files)
        for p,b in files.items():
            if run('ls-tree',base,'--',p):check(run('show',base+':'+p)==b,'conflicting receipt')
        updates[BOOK]=book+b'\n'+marker+b'\n'+section.encode()+b'\n'
        for p,b in updates.items():
            blob=run('hash-object','-w','--stdin',data=b).strip().decode()
            run('update-index','--add','--cacheinfo','100644',blob,p)
        tree=run('write-tree').strip().decode()
        changed=set(run('diff-tree','--no-renames','--name-only','-r',base,tree).decode().splitlines())
        check(BOOK in changed and changed<=updates.keys(),'unexpected journal diff')
        commit=run('commit-tree',tree,'-p',base,'-m','P02 D57 measured events '+key[:12]).strip().decode()
        run('push','--atomic','--no-follow-tags',url,commit+':'+REF)
        check(remote()==commit,'unconfirmed push')
        return commit

def key_for(k,r):
    return digest([k,r['state'],r.get('sha256'),r.get('attempt')])

def milestones():
    path=DATA/'training/baseline/progress.jsonl'
    if not path.is_file():return {}
    out={}
    with path.open() as f:
        for line in f:
            if not line.endswith('\n'):continue
            x=json.loads(line)
            if x['update']%64 or not x.get('checkpoint'):continue
            k=f"PPO_{x['update']:06d}"
            out[k]=dict(state='done',attempt=1,sha256=digest(x),snapshot=x)
    return out

def ready(rows,stamp):
    for k,r in rows.items():
        if r['state'] not in ('done','issue'):continue
        key=key_for(k,r)
        if (ACK/(key+'.json')).exists():continue
        error=ACK/(key+'.error')
        if error.exists():
            e=read(error)
            if e['attempt']>=6 or e['after']>stamp:continue
        return True
    return False

def retirement_files(k,r,src):
    f=DATA/'storage/retirement.jsonl'
    if not f.is_file() or not r.get('unlinked'):return {}
    rows=[]
    for line in f.open():
        x=json.loads(line)
        if x['event']=='unlinked' and x['plan_sha256']==r['plan_sha256']:
            x['path']=x['path'].split('/work/w63/jobs/')[-1];rows.append(x)
    check(len(rows)==r['unlinked'],'retirement count')
    return {f'{OUT}/storage/{src[:12]}-{k}.json':dump(rows)}

def event(k,r,graph,key):
    src=graph['sha'];row=public(r);x={};files={}
    if r['state']=='done':
        p=DATA/(k+'.json');check(sha(p)==r['sha256'],'changed receipt')
        x=read(p);row['result']=public(x)
        if k=='L8_inventory':
            row['result']={a:x[a] for a in ('receipt_volumes','receipt_bytes','ok')}
        if k in ('L8_apply','L8_signals_apply'):files.update(retirement_files(k,x,src))
        row['assets']=artifacts(k,x,x['source'] if k.startswith('L7_closed_brake') else src)
    row.update(source=src,graph=graph['hash'],task=k,command=graph['tasks'][k]['mod'],**FLAGS)
    path=f'{OUT}/{src[:12]}/{k}-{key[:12]}.json';files[path]=dump(row)
    stamp=datetime.fromtimestamp(r.get('finished_unix',time.time()),ZoneInfo('Asia/Shanghai')).strftime('%F %T')
    details='，'.join(f'{v}={x[v]}' for v in ('passed','physics_steps','substeps','n','issued','closed','hits','reason',
        'stage_status','completed_round_trips','feedback_steps_s','verified','unlinked','removed_allocated_bytes') if v in x)
    cmd=graph['tasks'][k];args=' '.join(Path(a).name if a.startswith('/') else a for a in cmd['args'])
    title='回执异常，保留原任务，停止本支晋级' if r['state']=='issue' else '已结算'
    text=(f'\n### {stamp} 北京时间 · P02 {k}\n\n源码 {src[:12]}，执行 p02x.{cmd["mod"]} {args}，{title}。'
          +(details+'。' if details else '')+f'租约 {r.get("slots",[])}，累计 {r.get("elapsed_s",0):.2f} 秒（含排队）。[原件与判据](../{path})。\n')
    return files,text,key,src

def publish_one(k,r,graph,key):
    return push(*event(k,r,graph,key))

def main():
    if os.getenv('P02_SERIES')=='coupling5':
        from .release5 import inherited
        if inherited():
            os.environ.update(GIT_CONFIG_COUNT='1',GIT_CONFIG_KEY_0='http.proxy',
                              GIT_CONFIG_VALUE_0='http://127.0.0.1:17985')
    ACK.mkdir(exist_ok=True)
    lock=DATA/'writer'
    if os.getenv('P02_SERIES') in ('follow','controls','bed','placement','recount','evaluation','contact','vector','bounded','crossing','search','early','clock','slab','balance','phase5','domain5','support5','contact5','coupling5','path5'):
        from .follow import V1
        lock=V1/'writer'
    with lock.open('a') as lk:
        fcntl.flock(lk,fcntl.LOCK_EX)
        graph=read(DATA/'graph.json');check(graph['sha']==head(),'frozen source')
        all_rows={**read(DATA/'state.json')['tasks'],**milestones()}
        for k,r in sorted(all_rows.items(),key=lambda item:(
                0 if item[0].startswith('L8_') else 1,item[1].get('finished_unix',0))):
            if not ready({k:r},time.time()):continue
            key=key_for(k,r);ep=ACK/(key+'.error')
            attempt=read(ep)['attempt']+1 if ep.exists() else 1
            try:
                if 'snapshot' in r:
                    x=r['snapshot'];ck=x['checkpoint'];file=DATA/'training/baseline'/ck['name']
                    check(sha(file)==ck['sha256'] and x['source']==head(),'checkpoint identity')
                    f=f"{OUT}/{head()[:12]}/training/{k}.json"
                    text=(f"\n### {x['at']}　刚地 PPO 第 {x['update']} 次更新\n\n"
                          f"累计 {x['policy_decisions']:,} 次决策，完整回合 {x['total_full']:,}，"
                          f"跌倒 {x['total_falls']:,}，关节越界 {x['total_joint_limit_events']:,}。"
                          f"最近一批速度平均绝对误差 {x['speed_mae']:.4f} m/s。[参数与资源记录](../{f})。")
                    commit=push({f:dump(x)},text,key,head())
                else:
                    commit=publish_one(k,r,graph,key)
                put(ACK/(key+'.json'),dict(commit=commit,verified=now(),task=k,attempt=attempt))
            except Exception as e:
                tb=e.__traceback__
                while tb.tb_next:tb=tb.tb_next
                put(ep,dict(task=k,attempt=attempt,after=time.time()+15*2**(attempt-1),error=type(e).__name__,stage=tb.tb_lineno))
                print('publication pending',k,attempt,type(e).__name__,flush=True)
if __name__=='__main__':main()
