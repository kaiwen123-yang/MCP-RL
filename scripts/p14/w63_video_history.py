"""Check all 16 W63 P2 four-way groups against their original movie, time table and applied trajectory."""
from .common import check,BASE,read,sha
from .motion_export import write
from pathlib import Path
from collections import Counter
import numpy as np
import argparse,subprocess,hashlib

FIELD='t,qpos19,qvel18,applied_ctrl12,total_torque12,foot_xyz12,grf12,planned_grf12,contact4,planned_contact4,material_mask4,ctl_wall_s'


def check_trace(f,digest):
    check(sha(f)==digest,'trace hash '+str(f))
    with np.load(f)as z:
        check(str(z['fields'])==FIELD,'trace schema')
        val=z['control']
    check(val.shape[1]==111 and np.isfinite(val[:,:110]).all()and np.all(np.diff(val[:,0])>0),'state')
    return val


def video_times(p,meta,physical_time,sidecar=None):
    check(sha(p)==meta['sha256']and p.stat().st_size==meta['size'],'movie')
    # Re-ordered packets in the compressed stream have monotone presentation timestamps after sorting.
    z=subprocess.check_output(['ffprobe','-v','error','-threads','1','-select_streams','v:0','-show_entries',
                               'packet=pts_time','-of','csv=p=0',str(p)])
    fps=np.sort(np.asarray([float(q.split(b',')[0])for q in z.splitlines()if q.strip()]))
    f=p.with_suffix('.pts.npz') if sidecar is None else sidecar
    with np.load(f)as data:
        pts=data['ffprobe_pts_s'];row=data['trajectory_row'];t=data['physical_s']
    check(len(fps)==len(pts)==len(row)==meta['frame_count']==len(t),'frames')
    check(np.max(abs(fps-pts))<1.e-6 and np.all(np.diff(t)>=0) and np.all(np.diff(pts)>0),'time table')
    check(row.min()>=0 and row.max()<len(physical_time)and np.array_equal(physical_time[row],t),'physics frame association')
    check(abs(t[-1]-meta['last_real_s'])<1.e-6,'termination')
    mapped=meta['event_pts']
    off=[];events=Counter();outside=[]
    for q in mapped:
        j=q['frame']
        if j is None:
            check(q['video_pts_s']is None and q['physical_s']>t[-1],'unmapped before terminal')
            outside.append([q['event'],q['physical_s'],q['physical_s']-t[-1]])
            continue
        check(0<=j<len(t)and abs(pts[j]-q['video_pts_s'])<1.e-6,'event sheet')
        off.append((t[j]-q['physical_s'])*1.e3)
        events[q['event']]+=1
    return dict(bytes=p.stat().st_size,video_hash=meta['sha256'],pts_hash=sha(f),frames=len(fps),
        first_physical_s=float(t[0]),last_physical_s=float(t[-1]),last_pts_s=float(pts[-1]),
        max_pts_vs_state_ms=float(1.e3*np.max(np.abs(t-pts))),events=dict(events),
        mapped_events=len(off),unmapped=len(outside),unmapped_events=outside,event_max_abs_ms=float(np.max(np.abs(off))) if off else None)


def read_parent(folder,overlay=None):
    video=folder.with_name('video-'+folder.name)
    record=read(video/'receipt.json')
    source=read(folder/'receipt.json')
    check(record['parent']==source['id']==folder.name and sha(folder/'receipt.json')==record['parent_sha256'],'parent')
    films={Path(v['path']).stem:v for v in record['movies']}
    check(len(films)==len(record['movies'])==len(source['queries'])==4,'factorial')
    bundle=read(folder.parents[1]/'published'/video.name/'complete.json')
    refs=[v['id']for v in bundle['assets']]
    controls={};listings=[]
    for row in source['queries']:
        arm=row['arm'];sub=folder/arm;movie=films[arm]
        check(sha(sub/'result.json')==movie['source_sha256'],'outcome hash')
        achieved=read(sub/'result.json')
        for key in ('success','reason'):check(row[key]==achieved[key],'outcome '+key)
        check(row['material']==achieved['material_forecast_method'] and row['planner']==achieved['planner'],'arm labels')
        check(achieved['source_prefix_sha256']==source['source']and len(movie['recorded_traces'])==2,'source')
        a,b=movie['recorded_traces']
        initial=check_trace(folder/'support'/'trajectory.npz',a['sha256'])
        y=check_trace(sub/'trajectory.npz',b['sha256'])
        controls[arm]=y
        check(len(y)==achieved['completed_control_ticks'],'completed ticks')
        times=np.r_[initial[:,0],y[:,0]]
        filename=video/(arm+'.mp4')
        if overlay is not None:filename=overlay/'MCP-RL-w63'/'work'/'w63'/'jobs'/video.name/filename.name
        result=video_times(filename,movie,times,video/(arm+'.pts.npz'))
        peak=int(np.argmax(y[:,1]));end=len(y)-1
        out=dict(parent=folder.name,material=source['material'],seed=source['seed'],case=source['case'],arm=arm,
           estimator=row['material'],selection=row['planner'],source_state=source['source'],
           summary_sha256=movie['source_sha256'],trajectory_sha256=b['sha256'],support_sha256=a['sha256'],
           media_receipt=sha(video/'receipt.json'),release_asset_ids=refs,**result)
        for k in ['query_start_s','query_end_s','query_steps','target_type','completed_query_window','success','reason',
          'physical_termination','mechanism','route_returned','terminal_stability_100ms','progress_m','home_error_m',
          'absolute_work_J','slip_m','exposure','completed_control_ticks','planner_material_queries',
          'c_prediction_steps','c_predictor_qp_projections','c_real_qp_projections']:
            out[k]=achieved[k]
        out.update(start_x_m=float(y[0,1]),peak_x_m=float(y[peak,1]),time_peak_s=float(y[peak,0]),
                  end_x_m=float(y[end,1]),min_z_m=float(y[:,3].min()),end_xy_m=[float(q)for q in y[end,1:3]],
                  command_sha256=hashlib.sha256(y[:,38:50].tobytes()).hexdigest(),
                  movement_sha256=hashlib.sha256(y[:,:110].tobytes()).hexdigest())
        listings.append(out)
    pairs=[]
    for branch,baseline in [('A1C0','A0C0'),('A1C1','A0C1'),('A0C1','A0C0'),('A1C1','A1C0')]:
        left=controls[branch];right=controls[baseline];n=min(len(left),len(right))
        def first(sl):
            ids=np.flatnonzero(np.any(left[:n,sl]!=right[:n,sl],axis=1))
            return int(ids[0]) if len(ids) else None
        check(np.array_equal(left[0,:38],right[0,:38]),'query origin')
        i=first(slice(38,50))
        pairs.append(dict(parent=folder.name,branch=branch,reference=baseline,common_ticks=n,
              equal_length=len(left)==len(right),same_command=np.array_equal(left[:,38:50],right[:,38:50]),
              same_state=np.array_equal(left[:,:38],right[:,:38]),first_command_tick=i,
              first_command_s=None if i is None else float(left[i,0]),first_state_tick=first(slice(1,38))))
    return listings,pairs


def run(root,overlay=None,parent=None):
    records=[];comparisons=[]
    for path in sorted((root/'jobs').glob('p2-ac-*')):
        if parent and path.name!=parent:continue
        r,c=read_parent(path,overlay);records.extend(r);comparisons.extend(c)
        print(path.name,sum(x['success']for x in r),flush=True)
    if parent:
        check(len(records)==4,'single parent')
        print('isolated verification only',len(records),'clips',sum(a['frames']for a in records),'frames')
        return
    check(len(records)==64 and len({s['source_state']for s in records})==16,'W63 count')
    write('history/w63-p2-paths.csv',records)
    write('history/w63-p2-pairs.csv',comparisons)
    print(len(records),sum(x['frames']for x in records),sum(x['mapped_events']for x in records))
    print(Counter((x['arm'],x['reason'])for x in records))
    print(Counter((x['branch'],x['reference'],x['same_command'],x['same_state'])for x in comparisons))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--w63',type=Path,default=BASE/'MCP-RL-w63/work/w63')
    parser.add_argument('--movies',type=Path,help='A separate restore directory with the original folder hierarchy')
    parser.add_argument('--parent',help='Check only this one physical parent, without writing result files')
    args=parser.parse_args();run(args.w63,args.movies,args.parent)
