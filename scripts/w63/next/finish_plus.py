"""Post-process only the two issued delay-bias E60 identities, without touching any solver."""
import sys,os,time,subprocess as sp,fcntl,concurrent.futures
import harvest as h
from harvest import ROOT,RT,WORK,JOBS,DEST,STATE,read,write,now,HEAD,POOL

def snapshot(row,event):
    job=row['job'];out=DEST/(job.removeprefix('next-')+'.json')
    h.git('fetch','--no-tags','origin','main');h.git('merge','--ff-only','origin/main')
    write(ROOT/out,row)
    stamp=now();key=stamp[:10].replace('-','')+'/'+job+'/'+event
    p=ROOT/'docs/S1_DAILY_WORKLOG.md';s=p.read_text()
    if key not in s:
        info=f"同版 {HEAD[:12]}，前驱 {row['issued']['predecessor']}。阶段 {row.get('stage_status')}，终止项 {row.get('reason')}，物理秒 {row.get('physical_s')}，子步 {row.get('physics_steps')}。新增训练 0。"
        if event=='delivery':
            info+=f"核实 {len(row['assets'])} 件 GitHub 原件，{sum(x['size'] for x in row['assets'])} B。影片起止与帧数见回执。"
        paragraph=f"### {stamp[:10]} 北京时间 · B+ {job}\n\n事件 ID `{key}`。{stamp[11:19]}，{info} [逐项回执](../{out.as_posix()})。\n\n"
        p.write_text(s.replace('\n\n','\n\n'+paragraph,1))
    h.git('add','--',str(out),'docs/S1_DAILY_WORKLOG.md')
    if h.git('diff','--cached','--name-only'):h.git('commit','-m',f'S1 W63: {job} {event}')
    h.git('push','origin','HEAD:main');h.git('fetch','--no-tags','origin','main')
    assert h.git('rev-parse','HEAD:'+str(out))==h.git('rev-parse','origin/main:'+str(out))
    print(now(),event,job,h.git('rev-parse','HEAD'),flush=True)

def main():
    sys.path[:0]=[str(RT/'scripts'),str(RT/'src')]
    os.environ['PYTHONPATH']=os.pathsep.join([str(RT/'scripts'),str(RT/'src'),str(RT/'work/upstreams/mujoco_mpc/python')])
    assert read(WORK/'bplus-issued.json')['source']==HEAD
    expected=['next-bplus-bias-delay-bias-'+s+'-e60' for s in 'ab']
    print(now(),'tracking',expected,flush=True)
    rows={};videos={};done=set()
    with concurrent.futures.ThreadPoolExecutor(2) as ex:
        while True:
            ended=read(POOL/'w63-next-v2-bplus-delay-bias-pair.json')['state']=='ended'
            for n in expected:
                if n in rows or not (JOBS/n/'worker-exit.json').exists():continue
                rows[n]=h.close_one(n)
                videos[n]=ex.submit(h.movie,n) if rows[n]['receipt'] else None
                if not (STATE/(n+'.result')).exists():
                    snapshot(rows[n],'result');write(STATE/(n+'.result'),rows[n])
            for n,r in rows.items():
                if n in done:continue
                if (STATE/(n+'.delivered')).exists():done.add(n);continue
                if videos[n] and not videos[n].done():continue
                try:
                    media=None
                    if videos[n]:
                        try:media=videos[n].result()
                        except sp.CalledProcessError:r['render_status']='technical_interruption'
                    r['assets']=h.deposit(n,'closed' if r['receipt'] else 'technical_interruption')
                    if media and media['movies']:
                        r['assets']+=h.deposit('video-'+n,'closed')
                        r['video_clock']=[{k:v[k] for k in ('frame_count','first_pts_s','last_pts_s','first_real_s','last_real_s','sha256')} for v in media['movies']]
                    snapshot(r,'delivery');write(STATE/(n+'.delivered'),r)
                except (RuntimeError,OSError,sp.CalledProcessError,ValueError,AssertionError) as exc:
                    write(STATE/(n+'.error'),dict(at=now(),reason=type(exc).__name__,detail=str(exc).split('?')[0][:250]))
                    print(now(),n,'pending publication',type(exc).__name__,flush=True)
                done.add(n)
            if ended and len(done)==len(rows):break
            time.sleep(12)
    print(now(),'closed',sorted(done),flush=True)
if __name__=='__main__':
    with (STATE/'publisher-bplus.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
