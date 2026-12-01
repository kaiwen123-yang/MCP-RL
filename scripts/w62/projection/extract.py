"""Read authenticated F16 forks at causal handovers and subsequent physical clocks."""
import hashlib
import os
import time

import mujoco
import numpy as np
from common import BASE,CFG,FROOT,RID,WORK,read,write

NATIVE=('time','qacc','force','mpc_force','mapped_u','tau_total','tau_mean','q_joint','v_joint','feet_Jdotv',
        'mode','J_contact_force','J_rolling','feet_acceleration_reference','body_acceleration_residual',
        'angular_acceleration_residual','redistributed_force_target','torque_lower','torque_upper',
        'inverse_dynamics_h','active_wbc_contact','preload_normal_lower','w62_caps_N','contact_force_point',
        'load_bearing_contact','w62_allocation_G','required_wrench','w59_measured_grf','predicted_hold_torque')
MODELS={}
def model(case):
    if case not in MODELS:
        xml=BASE/'outputs/terrain_memory/simulation'/RID/f'w59-b3-{case.lower()}-original-e30-a01/model/G1-project-go2.xml'
        m=mujoco.MjModel.from_xml_path(str(xml));d=mujoco.MjData(m)
        mujoco.mj_resetDataKeyframe(m,d,m.key('home').id);mujoco.mj_forward(m,d)
        feet=[m.geom(s).id for s in ('FL','FR','RL','RR')]
        base=m.body('trunk').id;home=(d.geom_xpos[feet]-d.xpos[base])@d.xmat[base].reshape(3,3)
        MODELS[case]=(m,d,feet,base,home.copy(),d.qpos[7:].copy())
    return MODELS[case]

def kinematics(case,qpos,qvel):
    m,d,feet,base,nom,home=model(case)
    d.qpos[:]=qpos;d.qvel[:]=qvel;mujoco.mj_forward(m,d)
    M=np.zeros((18,18));mujoco.mj_fullM(m,M,d.qM)
    j=np.zeros((4,3,18));com=np.zeros((3,18));jr=com.copy()
    for i,g in enumerate(feet):mujoco.mj_jacGeom(m,d,j[i],None,int(g))
    mujoco.mj_jacSubtreeCom(m,d,com,base);mujoco.mj_jacBody(m,d,None,jr,base)
    rot=d.xmat[base].reshape(3,3).copy()
    return dict(M=M,Jcenter=j,Jcom=com,Jr=jr,rotation=rot,feet=d.geom_xpos[feet].copy(),
        base=d.xpos[base].copy(),nominal_feet=d.xpos[base]+nom@rot.T,com_velocity=com@d.qvel,
        radii=m.geom_size[feet,0].copy(),joint_range=m.jnt_range[m.actuator_trnid[:,0]].copy(),
        actuator_range=m.actuator_forcerange.copy(),home=home)

def branch_events(path):
    events=read(path/'observed-history-decisions.json')
    b0=read(path/'b0-decisions.json')
    named={round(x['time_s']/.002):x for x in b0}
    for e in events:
        tick=round(e['time_s']/.002)
        e['pair_ref']=np.asarray(named[tick]['pair'],int)
    return events

def first_distinct(a,b):
    for i,(x,y) in enumerate(zip(a,b)):
        if abs(x['time_s']-y['time_s'])>1e-8:return None
        if x['mode']!=y['mode'] or not np.array_equal(x['action'],y['action']):return i
    return None

def load_fixed_rows(path,indices):
    start=round(read(path/'result.json')['query_start_s']/.002)
    rowdict={}
    for f in sorted((path/'w55-f').glob('control-*.npz')):
        with np.load(f) as z:
            tm=z['time'];base=round(tm[0]/.002)
            ix=[i for i in indices if base<=i<base+len(tm)]
            if not ix:continue
            data={k:z[k][np.asarray(ix)-base] for k in NATIVE}
        for i,n in enumerate(ix):rowdict[n]={k:v[i] for k,v in data.items()}
    return rowdict,start

def causal_memory(trace,idx,nominal,load):
    # Measured finite-area indentation at completed ticks. This local recovery descriptor
    # intentionally does not read simulator strain/stress or an unexecuted contact.
    half=np.sqrt(.001)/2.;step=.02
    # Around this predicted endpoint all admissible 22x15mm shifts and the finite sole fit in 9x9 cells.
    centers=np.floor(nominal[:,:2]/step).astype(int)
    ix,iy=np.meshgrid(np.arange(-4,5),np.arange(-4,5),indexing='ij')
    cells=centers[:,None,:]+np.stack((ix.ravel(),iy.ravel()),axis=-1)[None]
    recent=trace[:idx+1:4]  # completed causal physical measurements at 8 ms spacing
    xy=recent[:,62:74].reshape(-1,4,3)
    previous_force=recent[:,74:86].reshape(-1,4,3)[:,:,2]
    soft=recent[:,106:110].astype(bool)
    hist=np.zeros((4,81,3))
    # latest last bearing contact, owner and age; all visibility comparisons see identical true X caps.
    for leg in range(4):
        low=cells[leg]*step;center=xy[:,:,:2]
        for foot in range(4):
            mask=soft[:,foot] & (previous_force[:,foot]>1.)
            ids=np.flatnonzero(mask)
            if not len(ids):continue
            pos=center[ids,foot]
            left=np.maximum(pos[:,None]-half,low[None])
            right=np.minimum(pos[:,None]+half,low[None]+step)
            intersects=np.all(right>left,axis=-1)
            seen=intersects.any(axis=0)
            where=len(ids)-1-np.argmax(intersects[::-1],axis=0)
            stamps=recent[ids[where],0]
            choose=seen & (stamps>hist[leg,:,1])
            h=hist[leg,choose];ii=ids[where[choose]]
            h[:,0]=np.maximum(0.,load[foot]-xy[ii,foot,2]);h[:,1]=recent[ii,0];h[:,2]=foot+1
            hist[leg,choose]=h
    return centers,hist

def process(path):
    out=read(path);folder=path.parent
    if out['phase'] not in ('train','development') or len(out.get('query_names',[]))!=2:return None
    names=out['query_names'];labels=[read(folder/n/'candidate.json') for n in names]
    paths=[folder/n for n in names]
    if not all((x/'trajectory.npz').is_file() for x in paths):
        return dict(key=str(folder.relative_to(FROOT)),unavailable='recorded branch poses missing')
    events=[branch_events(p) for p in paths]
    # Development's fixed B0 branch has no proposal log. Read its real legal decisions directly.
    for i,p in enumerate(paths):
        if not events[i]:
            st=read(p/'result.json')['query_start_s']
            rows=[e for e in read(p/'b0-decisions.json') if e['time_s']>=st-1e-8]
            events[i]=[dict(e,pair_ref=np.array(e['pair']),planner_enabled=False) for e in rows]
    first=first_distinct(*events)
    series=[]
    for p in paths:
        with np.load(p/'trajectory.npz') as z:series.append(z['control'])
    with np.load(folder/'support/trajectory.npz') as z:support=z['control']
    origin_start=round(float(series[0][0,0])/.002)
    common=False
    if first is not None:
        tick=round(events[0][first]['time_s']/.002)
        k=tick-origin_start
        a,b=series
        if 0<=k<min(len(a),len(b)):
            same_prefix=np.array_equal(a[:k,:-1],b[:k,:-1])
            same_now=np.array_equal(a[k,:38],b[k,:38])
            common=bool(same_prefix and same_now and labels[0]['support_array_digest']==labels[1]['support_array_digest'])
    key=str(folder.relative_to(FROOT))
    case=read(paths[0]/'result.json')['case']
    save_to=WORK/'packets'/key.replace('/','--')
    save_to.parent.mkdir(parents=True,exist_ok=True)
    packets=[];meta=[]
    for branch,(p,ev,tr,cand) in enumerate(zip(paths,events,series,labels)):
        if not ev:continue
        chosen=sorted(set(np.rint(np.linspace(0,len(ev)-1,min(8,len(ev)))).astype(int))|({first} if first is not None else set()))
        # Histories with identical observed actions yield zero physical rank information: retain
        # the denominator and one representative trace per specimen in the consumer.
        indices={round(ev[i]['time_s']/.002)+off for i in chosen for off in (-1,50,175)}
        rows,start=load_fixed_rows(p,indices)
        concat=np.vstack((support,tr))
        base_tick=round(float(concat[0,0])/.002)
        for ei in chosen:
            event=ev[ei];tick=round(event['time_s']/.002);local=tick-start
            for off in (-1,50,175):
                n=tick+off
                if n not in rows or n-start<0 or n-start>=len(tr):continue
                rr=rows[n].copy();ti=n-start;z=tr[ti]
                geom=kinematics(case,z[1:20],z[20:38]);nom=geom['nominal_feet'].copy()
                nom[:,:2]+=.35*geom['com_velocity'][:2]
                grid,hist=causal_memory(concat,n-base_tick,nom,geom['radii'])
                # For a predecision comparison data through tick -1 are common even if the chosen actions differ.
                rid=hashlib.blake2b(digest_size=16)
                for v in (z[:38],rr['w62_caps_N'],rr['active_wbc_contact'],rr['required_wrench'],rr['redistributed_force_target'],rr['qacc']):
                    rid.update(np.ascontiguousarray(v).tobytes())
                pair=event['pair_ref'];cmd=np.asarray(event['action'])
                observations=[]
                for delta in (10,50,175):
                    end=local+delta
                    if end>=len(tr):observations.append(np.full(40,np.nan));continue
                    future=tr[end];sub=tr[local:end+1]
                    work=float(np.sum(np.abs(sub[:-1,26:38]*sub[:-1,50:62]))*.002)
                    slip=float(np.sum(np.linalg.norm(np.diff(sub[:,62:74].reshape(-1,4,3)[:,:,:2],axis=0),axis=-1)*sub[:-1,98:102]))
                    observations.append(np.r_[future[38:50],future[86:98],future[74:86],future[1]-tr[local,1],work,slip,future[3]])
                packet=dict(**rr,**geom,qpos=z[1:20],qvel=z[20:38],grid=grid,memory=hist,
                    component=pair,issued=cmd,issued_mode=np.int8(event['mode']),clock=np.float64(n*.002),
                    query_event=np.int16(ei),offset=np.int16(off),branch=np.int8(branch),true_common=np.bool_(common and ei==first),
                    full_cost=np.float64(cand['physical_cost']),outcomes=np.array(observations),
                    spectrum=np.asarray(cand['adaptation']['coefficients_MPa']),
                    calibr_rmse=np.float64(cand['adaptation']['calibration_rmse_N'] or 0.))
                packets.append(packet);meta.append(dict(state=rid.hexdigest(),event=ei,offset=off,branch=branch,
                    mode=int(event['mode']),active=event.get('planner_enabled',False),selection_same_prefix=bool(common and ei==first)))
    if packets:
        tmp=save_to.with_suffix('.writing.npz');np.savez_compressed(tmp,**{k:np.stack([x[k] for x in packets]) for k in packets[0]})
        tmp.replace(save_to.with_suffix('.npz'))
    return dict(key=key,case=case,specimen=out['specimen'],phase=out['phase'],arm=out['arm'],seed=out['seed'],index=out['index'],
        source_sha=out['source'],support_digest=out['physical_support_digest'],branches=names,
        physical_cost=[q['physical_cost'] for q in labels],step_counts=[q['query_steps'] for q in labels],
        sampled=len(packets),rows=meta,observed_decisions=[len(e) for e in events],first_distinct=first,
        common_state=common,physical_difference=labels[0]['physical_cost']-labels[1]['physical_cost'])
