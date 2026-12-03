"""Read actual actuator/foot streams and direct material-column forces from the restricted forks."""
from pathlib import Path
import sys

import numpy as np

from w62.material.revisit_data import soft_mask
from w62.motion.world import save
from w63.ab_native import overlap
from w63.ab_target import SOLE,TARGET
from w63.reorient_oracle import CONFIG,STORE,read
from w63.reorient_oracle_segments import common_stream,power_ticks,route_segments


def jobs(root):
    out=[]
    for p in read(CONFIG)['parents']:
        name='rv3-ports-'+p['job'].removeprefix('rv3-value-')
        out.append(dict(id=name,slots=1,scratch_gib=.02,lane='material-response-readout',deps=[],
                        after_terminal=[p['job']],argv=[sys.executable,'-u','-m','w63.reorient_oracle_effects',name,p['job']]))
    return out


def trace(folder,point):
    times=[];xyz=[];force=[];tau=[];work=[];cell_s=[];cell_n=[];cell_sink=[]
    keys=set(map(tuple,point['treated_cell_keys']))
    sel=point['pre_action_public']['target']['rectangles']
    with np.load(folder/'trajectory.npz') as z:
        c=z['control']
    for m,a in zip(sorted(folder.glob('material-*.npz')),sorted(folder.glob('actuation-*.npz')),strict=True):
        with np.load(m) as z:
            f=z['foot'];cells=z['cells']
        with np.load(a) as z:port=z['signal']
        ticks=np.rint(port[:,0].astype(float)/.0002).astype(np.int64)
        if not np.array_equal(ticks,np.rint(f[:,1].astype(float)/.0002).astype(np.int64)):
            raise ValueError('5kHz force and material step clocks differ')
        times.append(ticks)
        xyz.append(f[:,6:18].reshape(-1,4,3))
        force.append(port[:,25:37].reshape(-1,4,3))
        tau.append(port[:,13:25]);work.append(power_ticks(port))
        if len(cells):
            # Stored per-cell rows at every tenth 0.2 ms step, after integration. Force is
            # the actual finite-area normal reaction of each cell under the target foot.
            pick=np.zeros(len(cells),bool)
            for k in keys:pick|=(cells[:,1]==k[0])&(cells[:,2]==k[1])
            rr=pick & (cells[:,9]>0) & (cells[:,10]==TARGET)
            cell_s.append(cells[rr,0]);cell_n.append(cells[rr,12]);cell_sink.append(-.05*cells[rr,3])
    ticks=np.concatenate(times);pos=np.concatenate(xyz);grf=np.concatenate(force);applied=np.concatenate(tau)
    if np.any(np.diff(ticks)!=1):raise ValueError('Non-contiguous native force record')
    area=overlap(pos[:,TARGET,:2],sel)
    loaded=(grf[:,TARGET,2]>=1.) & soft_mask(pos[:,TARGET,:2]) & (area>0)
    eligible=loaded & (area>=.2*SOLE)
    t=np.concatenate(cell_s) if cell_s else np.array([])
    fn=np.concatenate(cell_n) if cell_n else np.array([])
    dep=np.concatenate(cell_sink) if cell_sink else np.array([])
    if len(t):
        times500,inv=np.unique(np.rint(t.astype(float)/.002).astype(np.int64),return_inverse=True)
        totals=np.bincount(inv,weights=fn)
    else:times500=np.array([]);totals=np.array([])
    prefix_start=point['fork_s']
    summary=dict(end_tick=int(ticks[-1]),start_tick=int(ticks[0]),native_steps=len(ticks),
            observed_RR_load_on_true_target_s=float(loaded.sum()*.0002),
            observed_RR_20pct_loaded_s=float(eligible.sum()*.0002),
            RR_registered_footprint_loaded_area_time_m2s=float(area[loaded].sum()*.0002),
            RR_whole_foot_Fz_peak_during_target_load_N=float(grf[loaded,TARGET,2].max()) if loaded.any() else None,
            first_RR_registered_load_post_s=float(ticks[loaded][0]*.0002) if loaded.any() else None,
            treated_cells_RR_sampled_contact_s=float(len(times500)*.002),
            treated_cells_RR_500Hz_normal_impulse_Ns=float(totals.sum()*.002),
            treated_cells_RR_500Hz_peak_normal_N=float(totals.max()) if len(totals) else None,
            treated_cells_RR_500Hz_peak_indentation_m=float(dep.max()) if len(dep) else None)
    return dict(native_ticks=ticks,fz=grf[:,:,2],tau=applied,pos=pos,ctrl_tick=np.rint(c[:,0].astype(float)/.002).astype(np.int64),
                ctrl=c[:,38:50],body_xy=c[:,1:3].astype(float),body_twist=c[:,20:26].astype(float),increments=np.concatenate(work),target_load=loaded,summary=summary)


def compare(a,b,split_s):
    def group(clock,fields,step):
        stop=min(a[clock][-1],b[clock][-1])
        start=max(a[clock][0],b[clock][0])
        left=(a[clock]>=start)&(a[clock]<=stop);right=(b[clock]>=start)&(b[clock]<=stop)
        if not np.array_equal(a[clock][left],b[clock][right]):raise ValueError('Unequal matched clocks')
        early=a[clock][left]*step<=split_s+.350+step/10
        ret={}
        for field,label in fields:
            delta=np.abs(a[field][left]-b[field][right])
            ret[label]=dict(common_max=float(delta.max()),first_350ms_max=float(delta[early].max()) if early.any() else None)
        return ret
    return dict(**group('native_ticks',[('fz','whole_foot_Fz_difference_N'),('tau','applied_torque_difference_Nm'),
                ('pos','prestep_sole_coordinate_difference_m')],.0002),
                **group('ctrl_tick',[('ctrl','issued_position_command_difference_rad')],.002))


def main(name,job):
    dest=STORE/name;source=STORE/job;original=source/'receipt.json'
    out=dict(id=name,parent=job,physics_steps=0,formal_used=0,deadline=None,wall_deadline_enabled=False,kill_on_conversation_end=False)
    if not original.is_file() or not (source/'split.json').is_file():
        save(dest/'receipt.json',dict(out,status='no_complete_paired_parent',branches=[]));return
    parent=read(original);point=read(source/'split.json')
    available={};summary={}
    common=common_stream(source/'common')
    for row in parent['branches']:
        if not row['started'] or not row['query_steps']:continue
        key=f"{row['history']}-{row['mode']}"
        available[key]=trace(source/key,point);summary[key]=available[key]['summary']
        summary[key]['route_segments']=route_segments(point,row,common,available[key],source/'common',source/key)
    history={};authority={}
    for m in range(4):
        loaded=f'loaded-{m}';fresh=f'fresh-{m}'
        if loaded in available and fresh in available:
            history[str(m)]=compare(available[loaded],available[fresh],point['fork_s'])
    for h in ('loaded','fresh'):
        for m in range(4):
            for n in range(m+1,4):
                k=f'{h}-{m}';j=f'{h}-{n}'
                if k in available and j in available:
                    authority[f'{k}__{j}']=compare(available[k],available[j],point['fork_s'])
    save(dest/'receipt.json',dict(out,status='matched_native_records',registered_assignments=8,
                real_physical_branches=len(available),per_branch=summary,same_option_loaded_vs_fresh=history,
                same_material_different_options=authority,comparison='Matched absolute native time; any common-duration values end at the first stopping time. Failure costs are not used as energy savings.'))


if __name__=='__main__':main(*sys.argv[1:])
