"""Recount fixed-world target/upper-layer landing authority using real, registered development forks."""
from pathlib import Path
import hashlib
import sys
import numpy as np

from w62.motion.b0 import RADIUS
from w62.motion.world import read,save
from w63.ab_native import blocks,overlap
from w63.ab_target import HALF,SOLE,LOAD_N
from w63.fr_epoch_evidence import replay
from w63.reorient_task import DirectedRoute

ROOT=Path(__file__).resolve().parents[2]
STORE=ROOT/'work/w63/jobs'
ID='reorient-BC-geometry-and-route-v1'
CENTRES=np.array([[x,y] for x in np.linspace(-1.,1.,11) for y in np.linspace(-1.,1.,11)])*RADIUS[:2]


def jobs(root):
    return [dict(id=ID,lane='B',deps=[],slots=1,ram_gib=2.,scratch_gib=.04,
                 argv=[sys.executable,'-u','-m','w63.reorient_task_geometry'])]


def axes(q):
    w,x,y,z=q
    v=np.array([1.-2*(y*y+z*z),2*(w*z+x*y)])
    v/=np.linalg.norm(v)
    return np.column_stack((v,[-v[1],v[0]]))


def bounded_patch(nominal,frame,r,center):
    # Separating axis theorem for the oriented legal centre rectangle and each
    # world target strip expanded by the (axis-aligned) square sole half-width.
    rectcenter=.5*(r[:,:2]+r[:,2:]);half=.5*(r[:,2:]-r[:,:2])+HALF
    d=rectcenter-nominal
    ok=np.all(np.abs(d)<half+np.abs(frame)@RADIUS[:2],axis=1)
    ok &= np.all(np.abs(d@frame)<half@np.abs(frame)+RADIUS[:2],axis=1)
    if not ok.any():return False,0.,0.,None
    exact_target_local=(center-nominal)@frame
    offsets=np.vstack([CENTRES,np.clip(exact_target_local,-RADIUS[:2],RADIUS[:2])])
    pts=nominal+offsets@frame.T
    areas=overlap(pts,r)/SOLE
    best=int(np.argmax(areas))
    # Every translated sole is inside this axis-aligned enclosing swept box. Its
    # disjoint-strip overlap yields a conservative fraction bound, capped at one sole.
    ext=np.abs(frame)@RADIUS[:2]+HALF
    w=np.maximum(0,np.minimum(nominal+ext,r[:,2:])-np.maximum(nominal-ext,r[:,:2]))
    upper=min(1.,float(np.prod(w,axis=1).sum()/SOLE))
    return True,float(areas[best]),upper,offsets[best]


def replay_branch(job,arm):
    support=job/'support';q=job/arm;r=read(q/'result.json');reg=read(support/'registration.json')
    target=reg['observed_footprint']
    if r['source_missing'] or target is None:
        return dict(job=job.name,arm=arm,source_missing=True,reason=r['reason'])
    rect=np.asarray(target['rectangles']);xy=np.asarray(target['xy'])
    with np.load(q/'trajectory.npz') as z:track=z['control']
    home=np.array(read(support/'support-result.json')['home'])[:2]
    route=DirectedRoute(home)
    start=r['query_start_s'];cut=start+11.
    if not len(track):return dict(job=job.name,arm=arm,source_missing=False,reason=r['reason'],query_steps=0)
    # B0 swings are known at liftoff. Never use subsequent observed footholds to
    # form the command rectangle. These are per-swing feasible command envelopes;
    # hard WBC/plant response is measured separately.
    swings=read(q/'b0-swings.json')
    # The complete prospective flight confirmation is taken from the already completed 5kHz samples.
    hist=replay(q,r,reg)
    confirmed=hist.get('flight_confirmation_available_s');interference=hist.get('first_interference_s')
    mask_time=lambda t:confirmed is not None and t>=confirmed-1e-9 and (interference is None or t<interference)
    records=[]
    t=track[:,0].astype(float)
    for swing in swings:
        when=swing['time_s'];td=swing['planned_touchdown_s']
        if swing['leg']!=3 or when<start-2e-5:continue
        ix=int(np.argmin(abs(t-when)))
        if abs(t[ix]-when)>2e-5:continue
        frame=axes(track[ix,4:8].astype(float));nom=np.array(swing['nominal'][:2]);plan=np.array(swing['landing'][:2])
        pos,gain,upper,bias=bounded_patch(nom,frame,rect,xy)
        disp=(xy-nom)@frame
        records.append(dict(liftoff_s=when,planned_touchdown_s=td,planned_in_public_uncontaminated_gap=mask_time(td),
            phase='return' if when>=cut else 'outbound',body_xy=track[ix,1:3],yaw_rad=np.arctan2(frame[1,0],frame[0,0]),
            nominal_xy=nom,landing_xy=plan,target_minus_nominal_body_m=disp,command_rectangle_any_positive=pos,
            sampled_feasible_fraction=gain,envelope_fraction_upper=upper,best_sample_offset_body_m=bias,
            nominal_overlap_fraction=overlap(nom[None,:],rect)[0]/SOLE,
            planned_overlap_fraction=overlap(plan[None,:],rect)[0]/SOLE,guided=swing['guided']))
    # Report loaded contact only for the intended destination (RR) and in the
    # native confirmation epoch. Capture all runs including entirely missed opportunities.
    max_load=max_any=0.;near=None;minimum=float('inf');best_actual=None;actual_samples=0
    for ticks,xyz,fz in blocks(q):
        tt=ticks*.0002
        on=(fz[:,3]>=LOAD_N)
        if not on.any():continue
        rr=xyz[:,3,:2];frac=overlap(rr[on],rect)/SOLE
        max_any=max(max_any,float(frac.max(initial=0.)))
        valid=(tt[on]>=confirmed) if confirmed is not None else np.zeros(frac.size,dtype=bool)
        if interference is not None:valid &= tt[on]<interference
        if not valid.any():continue
        points=rr[on][valid];times=tt[on][valid];dist=np.linalg.norm(points-xy,axis=1);i=int(dist.argmin())
        if dist[i]<minimum:
            minimum=float(dist[i]);near=dict(t=float(times[i]),xy=points[i],target_minus_RR_world_m=xy-points[i])
        a=frac[valid];k=int(a.argmax())
        if best_actual is None or a[k]>max_load:
            max_load=float(a[k]);best_actual=dict(t=times[k],xy=points[k],Fz_N=fz[on,3][valid][k])
        actual_samples+=len(points)
    eligible=[s for s in records if s['planned_in_public_uncontaminated_gap']]
    it=int(np.argmin(abs(t-target['t_reg'])));reg_support=np.load(support/'support-end.npz')
    q0=reg_support['qpos'];reg_support.close();basis=axes(q0[3:7])
    with np.load(support/'support.npz') as sig:
        qtime=np.argmin(abs(sig['time']-target['t_reg']))
        fr=sig['xy'][qtime,1];rr=sig['xy'][qtime,3];sampletime=sig['time'][qtime]
    left=track[:,1:3].astype(float);peak=np.maximum.accumulate(left[:,0]-home[0])
    turn_index=int(np.searchsorted(t,cut))
    # Use actual home distance at the recorded endpoint directly, including the final integration tick.
    return dict(job=job.name,case=r['case'],material=r['specimen'],seed=r['initial_seed'],arm=arm,
        source_sha=r['source_prefix_sha256'],source_missing=False,target_sha=hashlib.sha256(rect.tobytes()).hexdigest(),
        target_xy=xy,source_registered_s=target['t_reg'],source_sample_s=sampletime,source_FR_xy=fr,source_RR_xy=rr,
        initial_yaw_rad=reg['initial_condition']['yaw_rad'],fork_yaw_rad=np.arctan2(basis[1,0],basis[0,0]),
        fork_body_xy=q0[:2],fork_FR_minus_RR_body_m=(fr-rr)@basis,source_foot_area_m2=np.prod(rect[:,2:]-rect[:,:2],axis=1).sum(),
        confirmation_s=confirmed,interference_s=interference,native_loaded_samples_in_gap=actual_samples,
        RR_swing_count=len(records),RR_swings_whose_planned_touchdown_in_gap=len(eligible),
        any_geometric_intersection_in_gap=any(s['command_rectangle_any_positive'] for s in eligible),
        achievable_command_lower_fraction=max((s['sampled_feasible_fraction'] for s in eligible),default=0.),
        command_outer_upper_fraction=max((s['envelope_fraction_upper'] for s in eligible),default=0.),
        max_measured_native_fraction_in_gap=max_load,max_measured_native_fraction_full_query=max_any,
        sustained_20pct_40ms=hist.get('new_later_RR_confirmed'),nearest_actual_in_gap=near,best_actual_in_gap=best_actual,
        attained_progress_m=r['progress_m'],home_error_m=r['home_error_m'],absolute_work_J=r['absolute_work_J'],
        completed=r['success'],reason=r['reason'],query_steps=r['query_steps'],directed_at_start_m=route.remaining(left[0],False,0),
        terminal_remaining_m=r['home_error_m']+2*max(0.,route.length-r['progress_m']) if t[-1]>=cut else route.remaining(left[-1],False,peak[-1]),
        drift_y_m=[float(left[:,1].min()-home[1]),float(left[:,1].max()-home[1])],RR_swings=records)


def main():
    out=STORE/ID;out.mkdir(parents=True,exist_ok=True);rows=[]
    for m in range(630801,630805):
        for s in (63091,63092):
            for case in 'AB':
                n=f'p2-ac-m{m}-s{s}-{case}';p=STORE/n
                if not (p/'A0C0/result.json').is_file():
                    rows.append(dict(job=n,case=case,not_run_or_unsealed=True));continue
                rows.append(replay_branch(p,'A0C0'))
                save(out/'progress.json',dict(assigned=16,analyzed=len(rows),last=n))
    summary={}
    for c in 'AB':
        use=[r for r in rows if r.get('case')==c and 'RR_swings' in r]
        summary[c]=dict(assigned=8,analyzed=len(use),any_reachable=sum(r['any_geometric_intersection_in_gap'] for r in use),
            sampled_reachable_at_20pct=sum(r['achievable_command_lower_fraction']>=.20 for r in use),
            measured_20pct=sum(r['max_measured_native_fraction_in_gap']>=.20 for r in use),
            sustained=sum(bool(r['sustained_20pct_40ms']) for r in use),route_success=sum(bool(r['completed']) for r in use))
    save(out/'receipt.json',dict(id=ID,status='development_readback_complete',assigned=16,rows=rows,summary=summary,
        native_plant_steps_added=0,training_used=0,geometry='Per actual uncommitted RR nominal centre at liftoff. SAT in both body and world axes tests positive intersection; 11x11 reachable-command witnesses and a clipped target give lower bounds, union area inside the swept axis-aligned box gives outer upper bounds. Closure of dynamics and loaded duration are measured in 5kHz originals.',
        effect_scope='A0C0 frozen baseline geometry only; initial and fork yaw, world drift and foot order reported separately. Missing sources or unsealed jobs remain in the denominator.'))
if __name__=='__main__':main()
