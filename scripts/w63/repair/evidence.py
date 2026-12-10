"""Collect each immutable pair without a new physics attempt. Publish from D57."""
import sys,os,json,subprocess as sp
from pathlib import Path as P
from w63.next.registry import ROOT,read,write,now,sha,OUT
from w63.next.reconcile import REPO,api,prove,upload
from w63.repair.arrival import NEW,RUNTIME,PRIOR
from w63.repair.register import ADMISSION
import numpy as np
TMP=ROOT/'work/repair'
TAG='s1-w63-reach-wait-20261210'
RUN_SHA='10f0b28c1144008154b5f36e9c8786f4a17181f7'
LABEL=['quick_reload','protect','wait']

def metrics(folder,mode):
    r=read(folder/f'pair-{mode}.json')
    split=read(folder/'split.json')
    rows=[]
    for b in r['branches']:
        row=dict(b);h=b['history'];p=folder/f'{h}-{mode}'
        if b['exit_status']=='physical_result':
            assert b['result_sha256']==sha(p/'result.json') and b['split_sha256']==sha(folder/'split.json')
            z=read(p/'result.json');assert z['code']==RUN_SHA
            total=0.;times=[];slip=0.;stance=0.
            for piece in [folder/'common',p]:
                for f in sorted(piece.glob('actuation-*.npz')):
                    with np.load(f) as a:signal=a['signal'].astype(float)
                    times.append(np.rint(signal[:,0]*5000).astype('int64'))
                    total+=.0002*float(np.abs(signal[:,1:13]*signal[:,13:25]).sum())
                    mask=signal[:,27:37:3]>=1
                    stance+=float(mask.sum())*.0002
                    slip+=float((np.linalg.norm(signal[:,37:49].reshape(-1,4,3)[:,:,:2],axis=2)*mask).sum())*.0002
            if times:
                t=np.concatenate(times);assert np.all(np.diff(t)==1) and t[0]==round(split['registered_fork_s']*5000)+1
                assert abs(total-b['observed_partial_or_full_J'])<.0005
                if b['route_complete']:assert len(t)==120000
                row.update(ticks_with_common=len(t),reintegrated_abs_J=total,loaded_foot_s=stance,center_speed_mps=slip/stance if stance else None)
            events=z['events'];row['commitments']=[e for e in events if e['event']=='support_commit'][:4]
            row['control_error']=z['error'][-450:] if z.get('error') else None
            row['trigger']=b['wbc']['first_modified_s']
            if mode==2:
                base=PRIOR/folder.name.replace('-reach-','-timed-')
                old=next(v for v in read(base/'receipt.json')['branches'] if v['history']==h)
                row.update(quick_comparator=base.name,delta_vs_quick_J=b['work_J']-old['work_J'] if b['route_complete'] and old['route_complete'] else None)
            elif mode==1:
                old=next(v for v in read(folder/'pair-0.json')['branches'] if v['history']==h)
                row.update(quick_comparator=folder.name+'/quick',delta_vs_quick_J=b['work_J']-old['work_J'] if b['route_complete'] and old['route_complete'] else None)
        rows.append(row)
    return dict(job=r['job'],option=LABEL[mode],qualified=r['qualified'],pair_sha256=sha(folder/f'pair-{mode}.json'),
        matched=all(x.get('matched_public') for x in rows),completed_routes=sum(x.get('route_complete',False) for x in rows),
        local_hits=sum(x.get('local_pass',False) for x in rows),steps=[x.get('query_steps') for x in rows],branches=rows)

def render(job):
    # This process imports the frozen simulator tree through PYTHONPATH.
    from w63.media import sequence,field,collapse,plan_events,input_set
    from w62.motion.world import save
    import mujoco
    p=NEW/job;out=NEW/('video-'+job);out.mkdir(exist_ok=True)
    movies=[];missing=[]
    for b in read(p/'receipt.json')['branches']:
        label=b['history']+'-'+str(b['mode']);folder=p/label;rp=folder/'result.json'
        if not rp.is_file() or not (folder/'trajectory.npz').is_file():
            missing.append(label);continue
        r=read(rp);_,pub,xml,paths=input_set(p,rp);paths.insert(1,p/'common')
        frames=collapse([field(f) for f in paths]);t=frames['t'].astype(float)
        assert np.all(np.diff(np.rint(t/.002))==1)
        hist=r['history']['events']+[dict(t=read(p/'split.json')['fork_s'],event='fork_'+label)]
        rec=sequence(mujoco.MjModel.from_xml_path(str(xml)),frames,out/(label+'.mp4'),
            pub['observed_footprint'],r['registered_target'],r['events'],hist,plan_events(paths),[],r['reason'],job+' / '+label)
        rec.update(history=b['history'],mode=b['mode'],source_sha256=sha(rp),post_step_end_s=r['query_end_s'],
                   trace_hashes=[sha(x/'trajectory.npz') for x in paths])
        movies.append(rec)
    save(out/'receipt.json',dict(id=out.name,parent=job,parent_sha256=sha(p/'receipt.json'),movies=movies,missing=missing,
         physics_steps=0,deadline=None,wall_deadline_enabled=False,kill_on_conversation_end=False))

def upload_job(job):
    r=read(NEW/job/'receipt.json');assert r['source_commit']==RUN_SHA
    video=NEW/('video-'+job)/'receipt.json'
    if not video.exists() and r['branches']:
        env=dict(os.environ,PYTHONPATH=os.pathsep.join([str(RUNTIME/'scripts'),str(RUNTIME/'src'),str(ROOT/'scripts'),str(RUNTIME/'work/upstreams/mujoco_mpc/python')]))
        with (TMP/(job+'.render.log')).open('ab') as log:
            sp.run([sys.executable,'-B','scripts/w61/lease.py','--runtime',str(RUNTIME),'--job','w63-render-'+job,
                '--slots','1','--cores','1.5','--ram-gib','4','--gpu-mib','1800','--scratch-gib','1','--',
                sys.executable,'-B','-u',str(P(__file__).resolve()),'render',job],cwd=RUNTIME,env=env,stdout=log,stderr=sp.STDOUT,check=True)
    proof=[]
    if video.exists():
        data=read(video);assert data['parent_sha256']==sha(NEW/job/'receipt.json')
        for m in data['movies']:
            f=P(m['path']);assert sha(f)==m['sha256']
            with np.load(m['pts_file']) as z:
                t=z['physical_s'];pts=z['ffprobe_pts_s'];assert len(t)==len(pts)==m['frame_count']
                marks=[int(np.argmin(abs(t-x))) for x in (6.14,7.8,20.93,21.688,t[-1])]
                proof.append(dict(label=f.stem,sha256=m['sha256'],frames=len(t),clock=[(i,float(pts[i]),float(t[i])) for i in marks]))
    # Reuse non-overwriting delivery protocol including reconciliation after dropped POST responses.
    tags=json.loads(sp.check_output(['gh','api','repos/'+REPO+'/releases?per_page=25','--jq','[.[].tag_name]'],text=True))
    if TAG not in tags:
        sp.run(['gh','release','create',TAG,'--repo',REPO,'--target',RUN_SHA,'--latest=false','--title','S1 W63 · B1 reach and delayed contact',
            '--notes','Original paired W63 B1 simulation records. W63-members.json gives source, section offsets and full lengths. Local contact, complete route and hard-row outcomes are scored separately.'],check=True)
    live=api('releases/tags/'+TAG);assert live['tag_name']==TAG
    assets=upload(RUNTIME,job,RUN_SHA,live)
    if proof:assets+=upload(RUNTIME,'video-'+job,RUN_SHA,live)
    verify=api('releases/tags/'+TAG);prove(assets,verify)
    out=dict(job=job,release=verify['html_url'],assets=assets,verified=now(),source_commit=RUN_SHA,video=proof,
        bytes=sum(x['size'] for x in assets),receipt_sha256=sha(NEW/job/'receipt.json'))
    write(TMP/(job+'.remote.json'),out)
    print(now(),job,len(assets),out['bytes'],flush=True)
if __name__=='__main__':
    if sys.argv[1]=='render':render(sys.argv[2])
    elif sys.argv[1]=='upload':upload_job(sys.argv[2])
