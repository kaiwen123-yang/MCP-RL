"""Finish only previously issued B2 jobs. Run in the publisher, never edit the runtime."""
import concurrent.futures as futures
import datetime, hashlib, json, os, subprocess as sp, sys, time, fcntl
from pathlib import Path as P
from zoneinfo import ZoneInfo
ROOT=P(__file__).resolve().parents[3]
RT=ROOT.parent/'MCP-RL-w63-next-runtime'
WORK=RT/'work/w63'
JOBS=WORK/'jobs'
DEST=P('results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w63/reorientation-next')
REPO='kaiwen123-yang/MCP-RL'
TAG='s1-w63-next-b2-20261210'
HEAD='9db1ea32923c390385465524b73e2a00ace13ee8'
POOL=ROOT.parent/'MCP-RL-w61-joint/work/w61/pool/jobs'
STATE=WORK/'next-publish'
STATE.mkdir(exist_ok=True)
def now():return datetime.datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')
def read(p):return json.loads(p.read_bytes())
def write(p,x):
    t=p.with_name(p.name+'.tmp')
    t.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    t.replace(p)
def git(*args):return sp.check_output(['git',*args],cwd=ROOT,text=True).strip()
def gh(*args):return sp.check_output(['gh',*args],cwd=ROOT,text=True).strip()
def release():
    cfg=STATE/'release.json'
    if not cfg.exists():
        rows=json.loads(gh('api','repos/'+REPO+'/releases?per_page=12','--jq','[.[]|{id,tag_name}]'))
        if not any(x['tag_name']==TAG for x in rows):
            gh('release','create',TAG,'-R',REPO,'--target',HEAD,'--latest=false','--title','S1 W63 next · B2 original E30 evidence',
                '--notes','Bias correction from prior telemetry. Per-volume W63-members.json lists source paths, offsets and lengths. Each branch retains its original physical termination and receipt. No training.')
        row=json.loads(gh('api','repos/'+REPO+'/releases/tags/'+TAG,'--jq','{id,tag_name}'))
        assert row['tag_name']==TAG;write(cfg,row)
    return read(cfg)
def deposit(job,kind):
    from w63 import delivery
    assert delivery.WORK.resolve()==WORK
    delivery.release=release
    original=delivery.originals
    def select(name):
        for p,n in original(name):
            if p.suffix.lower() not in {'.json','.jsonl','.npz','.mp4','.xml','.log','.bin','.mjb','.csv'}:continue
            if p.is_symlink() or not p.resolve().is_relative_to(WORK):continue
            if p.suffix in ('.json','.jsonl','.log','.xml'):
                with p.open('rb') as f:
                    for line in f:
                        if any(t in line.lower() for t in (b'authorization: bearer',b'github_pat_',b'-----begin private',b'ghp_',b'access_token=')):
                            raise ValueError('private content')
            yield p,n
    delivery.originals=select
    try:
        delivery.publish(dict(id=job,state=kind,source_commit=HEAD))
    finally:delivery.originals=original
    v=read(WORK/'published'/job/'complete.json')
    assert v['assets']
    for a in v['assets']:
        live=json.loads(gh('api','repos/'+REPO+'/releases/assets/'+str(a['id'])))
        assert live['state']=='uploaded' and all(a[k]==live[k] for k in ['id','digest','name','size','browser_download_url'])
    return v['assets']
def record(row,event):
    name=row['job'];path=DEST/('b2-'+name.removeprefix('next-b2-bias-')+'.json')
    git('fetch','--no-tags','origin','main')
    git('merge','--ff-only','origin/main')
    write(ROOT/path,row)
    p=ROOT/'docs/S1_DAILY_WORKLOG.md';s=p.read_text()
    date=now()[:10];key=date.replace('-','')+'/'+name+'/'+event
    if key not in s:
        n=row.get('physics_steps');stop=row.get('reason') or row.get('stage_status','technical_interruption')
        sentence=f"原始回执状态 {stop}，物理秒 {row.get('physical_s')}，实际子步 {n}，训练更新 0。"
        if event=='delivery':
            sentence+=f"已核 GitHub 资产 {len(row['assets'])} 件，合计 {sum(a['size'] for a in row['assets'])} B。影片时钟 {row.get('video_clock')}。"
        para=f"### {date} 北京时间 · B2 {name}\n\n事件 ID `{key}`。{now()[11:19]}，冻结执行 `{HEAD[:12]}`。{sentence} [原件与回执](../{path.as_posix()})。\n\n"
        p.write_text(s.replace('\n\n','\n\n'+para,1))
    git('add','--',str(path),'docs/S1_DAILY_WORKLOG.md')
    if git('diff','--cached','--name-only'):
        git('commit','-m',f'S1 W63: B2 {name} {event}')
    git('push','origin','HEAD:main')
    git('fetch','--no-tags','origin','main')
    assert git('rev-parse','HEAD:'+str(path))==git('rev-parse','origin/main:'+str(path))
    print(now(),'published',event,name,git('rev-parse','HEAD'),flush=True)
def movie(job):
    f=JOBS/('video-'+job)/'receipt.json'
    if f.is_file():return read(f)
    d=read(JOBS/job/'receipt.json');raw=P(d['raw'])
    if not (raw/'model.mjb').is_file() or not (raw/'trajectory.npz').is_file():return None
    with (STATE/(job+'.render.log')).open('ab') as log:
        sp.run([sys.executable,'scripts/w61/lease.py','--runtime',str(RT),'--job','w63-next-video-'+job,
            '--slots','1','--cores','1.3','--ram-gib','3','--gpu-mib','1600','--scratch-gib','1',
            '--',sys.executable,'-B','-u','-m','w63.media',job],cwd=RT,stdout=log,stderr=sp.STDOUT,check=True)
    return read(f)
def close_one(job):
    folder=JOBS/job;row=read(folder/'worker-exit.json')
    row.update(source_commit=HEAD,deadline=None,wall_deadline_enabled=False,kill_on_conversation_end=False,
        issued=read(folder/'dispatch.json'),training_updates=0)
    p=folder/'receipt.json'
    if p.exists():
        r=read(p)
        assert r['source_commit']==HEAD
        row.update({k:r[k] for k in ('stage_status','reason','case_key','contract_sha256','native_sha256','build','r2_gate_sha256')})
    else:row['stage_status']='technical_interruption'
    return row
def main():
    assert read(WORK/'pair-issued.json')['source']==HEAD
    sys.path[:0]=[str(RT/'scripts'),str(RT/'src')]
    os.environ['PYTHONPATH']=str(RT/'scripts')+':'+str(RT/'src')+':'+str(RT/'work/upstreams/mujoco_mpc/python')
    registered={x['id'] for x in read(RT/DEST/'r6-registration.json')['B2']['conditional']}
    print(now(),'active',sorted(registered),flush=True)
    with futures.ThreadPoolExecutor(2) as ex:
        images={};rows={};synced=set()
        while True:
            finished=read(POOL/'w63-next-v2-b2-delay-bias-pair.json')['state']=='ended'
            for job in sorted(registered):
                if not (JOBS/job/'worker-exit.json').is_file() or job in rows:continue
                row=close_one(job);rows[job]=row
                images[job]=ex.submit(movie,job) if row['receipt'] else None
                if not (STATE/(job+'.result')).exists():
                    record(row,'result');write(STATE/(job+'.result'),row)
            for job,row in rows.items():
                if job in synced:continue
                if (STATE/(job+'.delivered')).exists():synced.add(job);continue
                if images[job] and not images[job].done():continue
                try:
                    video=None
                    if images[job]:
                        try:video=images[job].result()
                        except sp.CalledProcessError:row['render_status']='technical_interruption'
                    row['assets']=deposit(job,'closed' if row['receipt'] else 'technical_interruption')
                    if video and video['movies']:
                        row['assets']+=deposit('video-'+job,'closed')
                        row['video_clock']=[{k:v[k] for k in ('frame_count','first_pts_s','last_pts_s','first_real_s','last_real_s','sha256')} for v in video['movies']]
                    record(row,'delivery');write(STATE/(job+'.delivered'),row)
                except (RuntimeError,OSError,sp.CalledProcessError,ValueError,AssertionError) as e:
                    write(STATE/(job+'.error'),dict(at=now(),reason=type(e).__name__,detail=str(e).split('?')[0][:300]))
                    print(now(),job,'pending delivery',type(e).__name__,flush=True)
                synced.add(job)
            if finished and synced==set(rows):break
            time.sleep(12)
    print(now(),'finished',sorted(synced),flush=True)
if __name__=='__main__':
    with (STATE/'publisher.lock').open('a') as fp:
        fcntl.flock(fp,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
