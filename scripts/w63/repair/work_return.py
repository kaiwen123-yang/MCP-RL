"""Separate joint travel and torque at matched radial return sections.

Requires work_events first. Only logged actuator and pose records are read.
"""
import json
from pathlib import Path
import numpy as np
from xml.etree import ElementTree as ET
from w63.repair.work_events import OUT,NEW,OLD,HZ,ORDER,MODEL,JOINT,first,sha,read,save
from w63.repair.work_interaction import C,diff

RADII=(.70,.50,.30,.12,.05,.02)
DAMP=np.array([float(ET.parse(MODEL).find(".//joint[@name='"+k+"_joint']").attrib['damping']) for k in JOINT])
SECTIONS=[f'r{int(a*100)}_to_r{int(b*100)}' for a,b in zip(RADII,RADII[1:])]


def measured(base,h,ref):
    path=base/(h+'-0')
    z=[];pose=[]
    for p in (base/'common',path):
        with np.load(p/'trajectory.npz') as q:pose.append(q['control'][:,:26].astype(float))
        for f in sorted(p.glob('actuation-*.npz')):
            with np.load(f) as q:z.append(q['signal'].astype(float))
    q=np.concatenate(pose)
    a=np.concatenate(z)
    ix=np.arange(12000)
    start=round(ref['target_t']*HZ)
    assert np.array_equal(np.rint(q[:,0]*HZ),start+10*ix)
    assert np.array_equal(np.rint(a[:,0]*HZ),start+np.arange(1,120001))
    xy=q[:,1:3]-ref['home_xy']
    r=np.linalg.norm(xy,axis=1)
    cuts=[first((ix>=5500)&(r<=d)) for d in RADII]
    assert all(k is not None for k in cuts) and np.min(np.diff(cuts))>0
    sections=dict(zip(SECTIONS,zip(cuts,cuts[1:])))
    sections.update(r70_to_r12=(cuts[0],cuts[3]),r70_to_r2=(cuts[0],cuts[-1]),
                    clock_11s_to_r12=(5500,cuts[3]),after_first_r12=(cuts[3],len(q)),whole=(0,len(q)))
    yaw=np.unwrap(np.arctan2(2*(q[:,4]*q[:,7]+q[:,5]*q[:,6]),1-2*(q[:,6]**2+q[:,7]**2)))
    lifted=np.asarray([round(x['time_s']*HZ)-start for x in
        map(json.loads,(path/'w55-f/contact-events.jsonl').read_bytes().splitlines()) if x['kind']=='liftoff_committed'])
    records={}
    for name,(i,j) in sections.items():
        aa=a[i*10:j*10]; v=aa[:,1:13];torque=aa[:,13:25]
        p=v*torque
        work=np.sum(abs(p),axis=0)/HZ
        travel=np.sum(abs(v),axis=0)/HZ
        movement=np.diff(xy[i:j+1],axis=0)
        dist=np.linalg.norm(movement,axis=1).sum()
        qstop=min(j,len(r)-1)
        radial=r[i]-r[qstop]
        load=aa[:,27:37:3]>=1
        tan=np.linalg.norm(aa[:,37:49].reshape(-1,4,3)[:,:,:2],axis=2)
        records[name]=dict(work_J=work.sum(),joint_abs_J=work,
           duration_s=(j-i)*.002,travel_rad=travel,torque_per_abs_angle_Nm=work/travel,
           positive_J=np.maximum(p,0).sum()/HZ,absorbed_J=-np.minimum(p,0).sum()/HZ,
           viscous_damping_estimate_J=((v*v)@DAMP).sum()/HZ,
           path_m=dist,radial_m=radial,excess_arc_m=dist-radial,
           absolute_lateral_motion_m=np.abs(movement[:,1]).sum(),
           outward_x_motion_m=np.maximum(movement[:,0],0).sum(),
           abs_rotation_rad=np.abs(np.diff(yaw[i:j+1])).sum(),lift_count=int(((lifted>=i*10)&(lifted<j*10)).sum()),
           loaded_tangent_travel_m=(tan*load).sum()/HZ,loaded_foot_s=load.sum()/HZ,
           loaded_speed_m_s=(tan*load).sum()/load.sum(),peak_Fz_N=aa[:,27:37:3].max())
    assert abs(records['whole']['work_J']-ref['work_J'])<1e-6
    return records,dict(t_s=np.array(cuts)*.002,yaw_deg=np.degrees(yaw[cuts]),
       y_mm=xy[cuts,1]*1000,r_mm=r[cuts]*1000,vxy_m_s=np.linalg.norm(q[cuts,20:22],axis=1))


def partition(q,t):
    travel=(t['travel_rad']-q['travel_rad'])*.5*(q['torque_per_abs_angle_Nm']+t['torque_per_abs_angle_Nm'])
    torque=(t['torque_per_abs_angle_Nm']-q['torque_per_abs_angle_Nm'])*.5*(q['travel_rad']+t['travel_rad'])
    assert np.max(abs(t['joint_abs_J']-q['joint_abs_J']-travel-torque))<1e-7
    return dict(joint_motion_term_J=travel,joint_weighted_torque_term_J=torque,
        total_motion_term_J=travel.sum(),total_weighted_torque_term_J=torque.sum())


def main():
    source=OUT/'repair-work-interaction.json'
    h=read(source)
    by={}
    for name,row in h['parents'].items():
        n=NEW/name
        o=OLD/read(n/'receipt.json')['parent']
        segments=[];poses=[]
        for i,k in enumerate(ORDER):
            x,p=measured(o if i<2 else n,k.split('_')[1],row['measured'][k])
            segments.append(x);poses.append(p)
        summary={}
        for section in segments[0]:
            full=[s[section] for s in segments]
            terms=[partition(full[i],full[i+2]) for i in (0,1)]
            summary[section]=dict(**diff(full,C),**diff(terms,[1.,-1.]))
        by[name]=dict(conditions=dict(zip(ORDER,poses)),interaction=summary,
            arm_work_J={s:[r[s]['work_J'] for r in segments] for s in segments[0]},
            arm_path_m={s:[r[s]['path_m'] for r in segments] for s in segments[0]})
    avg={s:diff([r['interaction'][s] for r in by.values()],np.full(4,.25)) for s in segments[0]}
    chronology={}
    for key,r in h['parents'].items():
        for k in ('quick','timed'):
            e=r['events'][k]
            chronology[key+'_'+k]=dict(prefix_identical=bool(e['pre_effect_equal_raw_grf'] and e['pre_effect_equal_state_and_command']),
                onset_s=e['RR_force_s'],joint_velocity_lag_ms=1000*(e['qdot_s']-e['RR_force_s']),
                applied_torque_lag_ms=1000*(e['tau_s']-e['RR_force_s']),
                control_lag_ms=1000*(e['command_s']-e['RR_force_s']),
                shift_precedes_sustained_onset_ms=-e['first_distinct_soft_RR_from_onset_ms'])
    report=dict(source_sha256=sha(source),script_sha256=sha(Path(__file__)),order=ORDER,radial_thresholds_m=RADII,
       definition='(timed-loaded minus quick-loaded) minus (timed-fresh minus quick-fresh). Same parent, identical 24 s endpoints. Each radius uses the first 500 Hz pose at or inside the threshold after 11 s. No speed or stability constraint at these cuts. Intervals are nested; only consecutive rings add.',
       decomposition='Absolute joint work = total absolute joint rotation times |torque| averaged with |joint velocity| weights. The exact symmetric difference uses each factor change times the other factor midpoint, computed per joint and history before subtraction.',
       scope='Viscous damping is the model XML coefficient times recorded poststep squared speed, integrated for scale only. No Coulomb loss, electric conversion, battery consumption or full energy balance is inferred. Loaded tangential speed uses the archived foot boundary signal; normal load threshold 1 N. Arc less radial progress includes lateral and outward movement.',
       chronology=chronology,analysis_only=True,new_physics=0,new_QP=0,policy_updates=0,parents=by,mean_interaction=avg)
    save(OUT/'repair-work-return.json',report)
    for k,v in avg.items():
        print(k, np.round([v[z] for z in ('work_J','total_motion_term_J','total_weighted_torque_term_J','path_m','duration_s','absolute_lateral_motion_m','outward_x_motion_m','viscous_damping_estimate_J')],4),flush=True)



if __name__=='__main__':main()
