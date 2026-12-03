"""GPU-render complete recorded W63 physical trajectories after their physics job releases its lease."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import os

import mujoco
import numpy as np
from PIL import Image,ImageDraw,ImageFont

from w62.motion.world import read,save
from w63.ab_target import HALF
from w63.schedule import WORK

STORE=WORK/'jobs'
FPS=30
PANEL=(640,384)
FONT='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
FAMILIES=('w63-b-','p2-ac-','c-three-actions-','c-response-','c-prefix-','E-train-','E-curve-','E-greedy-','E-stochastic-',
          'E-qualify-','E-reward-development-','F-pair-','F-final-','F-autonomous-','d-','d2-')


def jobs(root):
    candidates={}
    for manifest in sorted((WORK/'manifests').glob('*.json')):
        for row in read(manifest)['jobs']:
            job=row['id']
            if job.startswith(FAMILIES) and 'numerics' not in job and 'matrix' not in job:
                candidates[job]=row
    repl=WORK/'gap-disposition.json'
    if repl.exists():
        for job in read(repl)['replace_before_physics']:candidates.pop(job,None)
    ready=[]
    known='w63-b-task-m630801-s63091-A'
    if (STORE/known/'support/registration.json').is_file():
        ready.append(dict(id='video-first-registered-source',lane='video',slots=1,cores=1.3,ram_gib=2.,
                     gpu_mib=1250,scratch_gib=.05,deps=[],argv=[sys.executable,'-m','w63.media','--support',known]))
    return ready+[dict(id='video-'+job,lane='video',slots=1,cores=1.3,ram_gib=3,gpu_mib=1250,
                 scratch_gib=.45 if not job.startswith(('E-train-','E-qualify-','d-')) else 2.2,
                 deps=[job],argv=[sys.executable,'-m','w63.media',job]) for job in candidates]


def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def field(path):
    with np.load(path/'trajectory.npz') as z:
        row=z['control']
    return dict(t=row[:,0],qpos=row[:,1:20],qvel=row[:,20:38],
                feet=row[:,62:74].reshape(-1,4,3),grf=row[:,74:86].reshape(-1,4,3),
                contact=row[:,98:102].astype(bool))


def native(path):
    with np.load(path/'trajectory.npz') as z:
        d={k:z[k] for k in ('time','qpos','qvel','feet','actual_grf','contact','mocap_pos','mocap_quat')}
    d['t']=d.pop('time');d['grf']=d.pop('actual_grf');d['feet']=d['feet'].reshape(-1,4,3)
    tt=[];goals=[];active=[]
    for f in sorted((path/'w55-f').glob('control-*.npz')):
        with np.load(f) as log:
            if {'feet_position_reference','planned_contact','time'}<=set(log.files):
                tt.append(np.ravel(log['time']));goals.append(log['feet_position_reference'])
                active.append(~log['planned_contact'].astype(bool))
    if tt:
        clocks=np.concatenate(tt);ix=np.searchsorted(clocks,d['t'],side='right')-1
        d['ref']=np.concatenate(goals)[np.maximum(0,ix)].reshape(-1,4,3)
        d['swing']=np.concatenate(active)[np.maximum(0,ix)].reshape(-1,4)&(ix>=0)[:,None]
    return d


def collapse(parts):
    keys=parts[0].keys()
    return {k:np.concatenate([a[k] for a in parts]) for k in keys}


def input_set(root,result):
    prefix=None
    for parent in [result.parent,*result.parent.parents]:
        if not parent.is_relative_to(root):break
        if (parent/'support/trajectory.npz').is_file():
            prefix=parent/'support'
            break
    if prefix is None:
        raise ValueError('Cannot identify common support for '+str(result))
    parent=read(prefix/'registration.json');s=parent['initialization']
    xml=Path('/root/autodl-tmp/MCP-RL-w59/outputs/terrain_memory/simulation/tm-s1-go2-local-readiness-r12')/s['reference']/'model/G1-project-go2.xml'
    paths=[prefix]
    if (result.parent/'trajectory.npz').exists():paths.append(result.parent)
    return prefix,parent,xml,paths


def plan_events(paths):
    swings=[]
    for p in paths:
        f=p/'b0-swings.json'
        if f.exists():swings.extend(read(f))
    # Query dumps include previously committed support swings, too.
    return sorted({(e['time_s'],e['leg']):e for e in swings}.values(),key=lambda e:e['time_s'])


def mp4_clock(path):
    data=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0',
         '-show_frames','-show_entries','frame=best_effort_timestamp_time:stream=codec_name,nb_frames,time_base,duration,width,height,avg_frame_rate',
         '-of','json',str(path)]))
    return data['streams'][0],np.array([float(f['best_effort_timestamp_time']) for f in data['frames']])


def add_box(scene,pos,size,color):
    geom=scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(geom,mujoco.mjtGeom.mjGEOM_BOX,np.asarray(size,float),np.asarray(pos,float),
                        np.eye(3).ravel(),np.asarray(color,np.float32))
    scene.ngeom+=1


def frame_marks(scene,time,xyz,contact,source,target,swings,source_time,target_time):
    add_box(scene,(1.5,0,.0001),(.70,.60,.0001),(.18,.40,.68,.20))
    if source is not None and time>=source_time-1e-8:
        for a,b,c,d in source['rectangles']:
            add_box(scene,((a+c)/2,(b+d)/2,.001),((c-a)/2,(d-b)/2,.0003),(.93,.49,.05,.83))
    if target is not None and time>=target_time-1e-8:
        for i,(a,b,c,d) in enumerate(target['rectangles']):
            # The centroid is a reference marker; the exact orange union remains visible below.
            if len(target['rectangles'])==1:
                add_box(scene,((a+c)/2,(b+d)/2,.002),((c-a)/2,(d-b)/2,.0002),(.68,.15,.87,.65))
        tx,ty=target['xy']
        add_box(scene,(tx,ty,.002),(.002,.012,.0004),(.73,.18,.89,.92))
        add_box(scene,(tx,ty,.002),(.012,.002,.0004),(.73,.18,.89,.92))
    for leg in range(4):
        if contact[leg]:
            x,y=xyz[leg,:2];h=HALF
            for xx,yy,dx,dy in [(x-h,y,.0008,h),(x+h,y,.0008,h),(x,y-h,h,.0008),(x,y+h,h,.0008)]:
                add_box(scene,(xx,yy,.0028),(dx,dy,.0004),(.11,.83,.65,.94))
        plan=swings.get(leg)
        if plan and plan['time_s']<=time<=plan['planned_touchdown_s']+.04:
            x,y=plan['landing'][:2]
            add_box(scene,(x,y,.004),(.002,.013,.0006),(.17,.67,1.,1.))
            add_box(scene,(x,y,.004),(.013,.002,.0006),(.17,.67,1.,1.))


def sequence(model,arr,output,source,target,options,history,swings,decisions,reason,caption):
    output.parent.mkdir(parents=True,exist_ok=True)
    height=PANEL[1];width=PANEL[0];header=96
    # An even number of rows supports hardware H.264 encoding in 4:2:0.
    ff=subprocess.Popen(['/usr/bin/ffmpeg','-y','-hide_banner','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24',
           '-s',f'{2*width}x{height+header}','-r',str(FPS),'-i','-','-an','-filter_threads','1','-threads','1',
           '-c:v','h264_nvenc','-preset','p4','-rc','vbr','-cq','19','-b:v','0','-pix_fmt','yuv420p',
           '-movflags','+faststart',str(output)],stdin=subprocess.PIPE)
    q=arr['qpos'];time=arr['t'].astype(float);begin,end=float(time[0]),float(time[-1])
    times=np.minimum(begin+np.arange(int(np.ceil((end-begin)*FPS))+1)/FPS,end)
    sample=np.searchsorted(time,times,side='right')-1
    model.vis.global_.offwidth=width;model.vis.global_.offheight=height
    d=mujoco.MjData(model);renderer=mujoco.Renderer(model,height=height,width=width)
    centre=(q[:,:2].max(axis=0)+q[:,:2].min(axis=0))/2
    global_cam=mujoco.MjvCamera();global_cam.lookat[:]=[*centre,.15]
    global_cam.distance=max(2.25,1.65+1.15*np.ptp(q[:,0]));global_cam.elevation=-46;global_cam.azimuth=100
    follow=mujoco.MjvCamera();follow.distance=1.20;follow.elevation=-33;follow.azimuth=128
    font=ImageFont.truetype(FONT,17);small=ImageFont.truetype(FONT,14)
    opts=sorted(options,key=lambda e:e['t'])
    events=sorted(history,key=lambda e:e['t'])
    dec=sorted(decisions,key=lambda e:e['t'])
    it=ie=iw=ic=0;last_option=last_commit=last_event=last_c=None;active_swings={}
    reg=source['t_reg'] if source is not None else np.inf
    trig=target.get('t_reg',begin) if target is not None else np.inf
    try:
        for frame,i in enumerate(sample):
            t=float(time[i])
            while it<len(opts) and opts[it]['t']<=t+1e-8:
                if opts[it]['event']=='option_issued':last_option=opts[it]
                if opts[it]['event']=='support_commit':last_commit=opts[it]
                it+=1
            while ie<len(events) and events[ie]['t']<=t+1e-8:
                last_event=events[ie];ie+=1
            while iw<len(swings) and swings[iw]['time_s']<=t+1e-8:
                active_swings[swings[iw]['leg']]=swings[iw];iw+=1
            while ic<len(dec) and dec[ic]['t']<=t+1e-8:
                last_c=dec[ic];ic+=1
            d.time=t;d.qpos[:]=q[i];d.qvel[:]=arr['qvel'][i]
            if 'mocap_pos' in arr:
                d.mocap_pos[:]=arr['mocap_pos'][i];d.mocap_quat[:]=arr['mocap_quat'][i]
            elif model.nmocap:
                # The recording does not include goal mocap. Keep that display geometry off camera.
                d.mocap_pos[:]=[0.,0.,-10.]
            mujoco.mj_forward(model,d);follow.lookat[:]=[d.qpos[0],d.qpos[1],.14]
            canvas=Image.new('RGB',(2*width,height+header),(15,22,31))
            for column,camera in enumerate([global_cam,follow]):
                renderer.update_scene(d,camera=camera)
                if 'ref' in arr:
                    for leg in np.flatnonzero(arr['swing'][i]):
                        x,y=arr['ref'][i,leg,:2]
                        add_box(renderer.scene,(x,y,.004),(.013,.002,.0006),(.17,.67,1.,1.))
                        add_box(renderer.scene,(x,y,.004),(.002,.013,.0006),(.17,.67,1.,1.))
                frame_marks(renderer.scene,t,arr['feet'][i],arr['contact'][i],source,target,active_swings,reg,trig)
                canvas.paste(Image.fromarray(renderer.render()),(column*width,header))
            g=ImageDraw.Draw(canvas)
            g.text((12,4),caption[:117],font=font,fill=(240,244,248))
            a=last_option['option'] if last_option else '-';b=last_commit['option'] if last_commit else '-'
            ck='-' if last_c is None else str(last_c.get('selected',last_c.get('option','-')))
            fz=arr['grf'][i,:,2]
            g.text((12,30),f'Physics {t:.3f} s    PTS {frame/FPS:.3f} s    option issued {a}    committed {b}    planner {ck}    Fz [N] '+', '.join(f'{x:.1f}' for x in fz),font=small,fill=(216,226,238))
            stage=last_event['event'] if last_event else 'acquiring source'
            if frame==len(sample)-1:stage+=' | '+str(reason)
            g.text((12,53),stage[:114],font=small,fill=(252,201,112))
            g.text((12,75),'GLOBAL      orange: registered source     purple: target     cyan: measured sole     blue: planned landing',font=small,fill='white')
            g.text((width+13,75),'FOLLOW',font=small,fill='white')
            ff.stdin.write(canvas.tobytes())
    finally:
        ff.stdin.close();code=ff.wait();renderer.close()
    if code:raise RuntimeError(f'NVENC failed {code}: {output}')
    stream,pts=mp4_clock(output)
    if len(pts)!=len(sample) or len(pts)>1 and np.max(np.abs(np.diff(pts)-1/FPS))>2e-6:
        raise ValueError('Decoded frame timestamps do not match this recorded sequence')
    side=output.with_suffix('.pts.npz')
    np.savez_compressed(side,ffprobe_pts_s=pts,physical_s=time[sample],trajectory_row=sample)
    labels=[]
    for group,rows in [('material',events),('option',opts),('planner',dec)]:
        for event in rows:
            k=int(np.searchsorted(time[sample],event['t']-1e-8))
            labels.append(dict(group=group,event=event.get('event','planner_choice'),physical_s=event['t'],
                       frame=k if k<len(pts) else None,video_pts_s=float(pts[k]) if k<len(pts) else None))
    return dict(path=str(output),sha256=sha(output),size=output.stat().st_size,frame_count=len(pts),
         first_real_s=begin,last_real_s=end,first_pts_s=float(pts[0]),last_pts_s=float(pts[-1]),stream=stream,
         source_time_s=None if source is None else source['t_reg'],event_pts=labels,pts_file=str(side),
         max_state_time_lag_ms=float(np.max(times-time[sample])*1000),encoder='h264_nvenc',rasterizer='MuJoCo EGL',
         cameras=['global','body-follow'],new_physics_steps=0)


def query_movie(base,rpath,dest):
    r=read(rpath);prefix,pub,xml,paths=input_set(base,rpath)
    arr=collapse([field(p) for p in paths])
    x=pub['observed_footprint'];target=r.get('registered_target')
    if r.get('target_type')=='fixed' and target is None:
        target=dict(rectangles=[[1.2,-.14,1.22,-.12]],xy=[1.21,-.13],t_reg=0.)
    decisions=[]
    for f in ['c-decisions.json','policy-decisions.json']:
        if (rpath.parent/f).exists():decisions.extend(read(rpath.parent/f))
    rec=sequence(mujoco.MjModel.from_xml_path(str(xml)),arr,dest,x,target,
        r.get('events',[]),r.get('history',{}).get('events',[]),plan_events(paths),decisions,r['reason'],
        base.name+' | '+str(rpath.parent.relative_to(base)))
    rec.update(source_receipt=str(rpath),source_sha256=sha(rpath),prefix=str(prefix),parent_sha256=sha(prefix/'registration.json'),
               source_xml=str(xml),xml_sha256=sha(xml),recorded_traces=[dict(path=str(p/'trajectory.npz'),sha256=sha(p/'trajectory.npz')) for p in paths],
               post_integration_terminal_s=r['query_end_s'])
    return rec


def native_movie(record,dest):
    path=Path(record['raw']);mfile=path/'model.mjb';arr=native(path)
    m=mujoco.MjModel.from_binary_path(str(mfile))
    opts=read(path/'w63-frozen-options.json') if (path/'w63-frozen-options.json').is_file() else {}
    rec=sequence(m,arr,dest,opts.get('target'),opts.get('target'),opts.get('issued_and_committed',[]),
        opts.get('material_events',[]),plan_events([path]),[],record.get('reason'),path.name)
    rec.update(source_model=str(mfile),model_sha256=sha(mfile),recorded_trace=str(path/'trajectory.npz'),
               trace_sha256=sha(path/'trajectory.npz'),original_route=True)
    return rec


def run(parent):
    base=STORE/parent;out=STORE/('video-'+parent)
    receipt=read(base/'receipt.json');items=[];unavailable=[]
    if receipt.get('status')=='exact_frozen_comparator_reuse':
        unavailable.append(dict(reason='prior frozen comparator referenced under original identity',original=receipt.get('original')))
    elif receipt.get('raw') and (Path(receipt['raw'])/'model.mjb').is_file() and (Path(receipt['raw'])/'trajectory.npz').is_file():
        items.append(native_movie(receipt,out/'full-native.mp4'))
    else:
        for p in sorted(base.rglob('result.json')):
            if 'candidate-model' in p.parts:continue
            record=read(p)
            if 'query_steps' not in record:continue
            if not (p.parent/'trajectory.npz').exists() and record['query_steps']:
                unavailable.append(dict(path=str(p),reason='no sealed trajectory'))
                continue
            key=p.parent.relative_to(base)
            name='--'.join(key.parts)+'.mp4'
            items.append(query_movie(base,p,out/name))
    save(out/'receipt.json',dict(id=out.name,parent=parent,parent_sha256=sha(base/'receipt.json'),movies=items,
         missing=unavailable,eligible_movies=len(items),physics_steps=0,used=0,deadline=None,
         wall_deadline_enabled=False,kill_on_conversation_end=False))


def source_movie(parent):
    base=STORE/parent
    support=base/'support'
    reg=read(support/'registration.json')
    ident=reg['initialization']
    xml=Path('/root/autodl-tmp/MCP-RL-w59/outputs/terrain_memory/simulation/tm-s1-go2-local-readiness-r12')/ident['reference']/'model/G1-project-go2.xml'
    data=field(support)
    # support-end contains the actual post-integration qpos/qvel at the first causal event.
    # The last control trace is two ms earlier. Evaluate kinematics at the exact recorded
    # terminal state and use each foot's final measured normal load from the completed 5 kHz block.
    with np.load(support/'support-end.npz') as final:
        q=final['qpos'];v=final['qvel']
    with np.load(sorted(support.glob('actuation-*.npz'))[-1]) as last: actual=last['signal'][-1,25:37].reshape(4,3)
    with np.load(sorted(support.glob('material-*.npz'))[-1]) as last: feet=last['foot'][-1,6:18].reshape(4,3)
    tail=dict(t=np.array([reg['native_fork_point_s']]),qpos=q[None,:],qvel=v[None,:],feet=feet[None,:,:],
              contact=(actual[:,2]>1.)[None,:],grf=actual[None,:,:])
    data=collapse([data,tail])
    out=STORE/'video-first-registered-source';target=reg['observed_footprint']
    movie=sequence(mujoco.MjModel.from_xml_path(str(xml)),data,out/'source-acquisition.mp4',
             target,target,[],reg['audit']['events'],plan_events([support]),[],reg['prefix_end'],parent+' | complete support')
    save(out/'receipt.json',dict(id=out.name,parent=parent,prefix=reg['parent_support_sha256'],
            source_receipt_sha256=sha(support/'registration.json'),xml_sha256=sha(xml),movies=[movie],
            original_kind='complete W63 support; not a 24s query',physics_steps=0,used=0,deadline=None,
            wall_deadline_enabled=False,kill_on_conversation_end=False))


if __name__=='__main__':
    os.environ['MUJOCO_GL']='egl'
    if sys.argv[1]=='--support':source_movie(sys.argv[2])
    else:run(sys.argv[1])

