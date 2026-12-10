"""RR at the next gait cycle. Offline inverse-map replay, no modification of any committed swing."""
import numpy as np
from p02.common import R, PLAN, read, sha, publish, require
from p01.protocol import check
from w63.next.contact import HALF, SOLE, RADIUS, TRANSFER, TARGET, Margin, overlap, soft_mask, project
from w63.next.contact_replay import rotation, native, requests
from w63.next.target_timing import basis
from w63.repair.arrival import PRIOR, NEW
from w63.next.execution_ports import chunks

HZ=5000
N=PLAN['RR_samples']
F=PLAN['RR_load_N']


def floor_fraction(center, rect, err):
    # Piecewise bilinear area of the union of the disjoint footprint strips.
    # Evaluate breakpoints exactly, including interior edges of the uncertainty box.
    widths=[]
    for i in (0,1):
        lo,hi=center[i]-err,center[i]+err
        edges=np.unique(rect[:,[i,i+2]])
        shifts=np.r_[edges-HALF,edges+HALF]
        x=np.unique(np.r_[lo,shifts[(shifts>lo)&(shifts<hi)],hi])[:,None]
        widths.append(np.maximum(0.,np.minimum(x+HALF,rect[:,i+2])-np.maximum(x-HALF,rect[:,i])))
    return float((widths[0]@widths[1].T).min()/SOLE)


def inverse(nominal, Rb, target, fixed_error, margin, *, issued=False, speed=0.):
    """World -> signed RR input -> original constrained forward map. All arguments precede lift."""
    if issued:
        return dict(eligible=False,reason='swing_already_committed')
    frame=basis(Rb)
    want=np.asarray(target['xy'])
    needed=frame.T@(want-nominal)-fixed_error
    si=TRANSFER.copy()
    si[:2]=np.clip(needed*[1.,-1.],-RADIUS[:2],RADIUS[:2])
    command,_=project(TARGET,np.r_[nominal,0.],Rb,si)
    inferred=command+frame@fixed_error
    rect=np.asarray(target['rectangles'])
    # The tracking box is calibrated around the command itself. Do not center
    # the original absolute error box on an already bias-corrected prediction.
    radius=margin.spatial+speed*margin.tolerance_s
    floor=floor_fraction(command,rect,radius)
    predicted=float(overlap(inferred[None,:],rect)[0]/SOLE)
    # All authorized SI commands project inside this world-axis bounding box.
    # A positive gap proves separation even with tracking errors helping the controller.
    span=np.abs(frame)@RADIUS[:2]+HALF+radius
    sep=np.maximum(nominal-span-rect[:,2:].max(0),rect[:,:2].min(0)-nominal-span)
    allowed=bool(soft_mask(command[None,:])[0] and floor>=PLAN['RR_overlap'])
    return dict(eligible=allowed,all_commands_disjoint=bool(sep.max()>0),
            lower_bound_edge_gap_mm=1000*float(max(0.,sep.max())),reason='covered' if allowed else 'outside_robust_footprint',
            saturated=bool(np.any(abs(needed)>RADIUS[:2])),requested_body_m=needed.tolist(),
            issued_if_selected_m=si[:2].tolist(),projected_world_m=command.tolist(),
            predicted_center_m=inferred.tolist(),predicted_fraction=predicted,box_m=radius,
            guaranteed_fraction_under_box=floor,center_gap_mm=1000*float(np.linalg.norm(inferred-want)))


def outcome(t,feet,fz,swing,target):
    tt=swing['planned_touchdown_s']
    window=(t>=round((tt-.10)*HZ))&(t<=round((tt+.18)*HZ))
    tz=t/HZ
    i=np.flatnonzero(window&(fz>0))
    threshold=np.flatnonzero(window&(fz>=F))
    loaded=(fz>=F).astype(int)
    sustained=np.flatnonzero((np.convolve(loaded,np.ones(N,dtype=int),mode='valid')==N)&window[:len(t)-N+1])
    v=dict(first_positive_s=float(tz[i[0]]) if len(i) else None,
           first_positive_xy=feet[i[0]].tolist() if len(i) else None,
           first_loaded_s=float(tz[threshold[0]]) if len(threshold) else None,
           first_loaded_xy=feet[threshold[0]].tolist() if len(threshold) else None)
    if not len(sustained):
        return dict(v,window_observed=False)
    start=int(sustained[0])
    pos=feet[start:start+N]; force=fz[start:start+N]
    xy=np.average(pos,axis=0,weights=force)
    frac=overlap(pos,target['rectangles'])/SOLE
    return dict(v,window_observed=True,onset_s=float(tz[start]),confirm_s=float(tz[start+N-1]),
        center_m=xy.tolist(),center_error_mm=1000*float(np.linalg.norm(xy-target['xy'])),
        movement_after_load_mm=1000*float(np.linalg.norm(pos[-1]-pos[0])),
        impulse_40ms_Ns=float(force[1:].sum()/HZ),minimum_fraction=float(frac.min()),
        continuous_overlap=bool(np.all(frac>=PLAN['RR_overlap'])))


def history(archive,ref):
    path=archive/(ref['history']+'-0')
    require(sha(path/'result.json')==ref['result_sha256'],'reference branch')
    r=read(path/'result.json')
    q=read(archive/'split.json')['pre_action_public']['target']
    require(q['target_leg']==TARGET and q['release_s'] is not None,'public RR target')
    with np.load(path/'trajectory.npz') as z:
        c=z['control'].astype(float)
    rr=[s for s in read(path/'b0-swings.json') if s['leg']==TARGET]
    which=next(k for k,s in enumerate(rr) if abs(s['time_s']-ref['chosen']['t'])<1e-7)
    t,xyz,fz=native(path,4)
    records=[]
    for s in rr[which:which+2]:
        lift=s['time_s']; k=round((lift-c[0,0])*500)
        require(abs(c[k,0]-lift)<2e-6,'lift control row')
        prev=[e for e in r['events'] if e['event']=='support_commit' and e['t']<lift+1e-8][-1]
        require(TARGET in prev['pair'] and prev['b0_mode']!=1,'RR handover')
        event=outcome(t,xyz[:,TARGET,:2],fz[:,TARGET],s,q)
        require(event['window_observed'],'incomplete archived RR observation')
        guide=q['xy'] if s['guided'] else None
        rpt,_=project(TARGET,s['nominal'],rotation(c[k]),np.asarray(prev['action']),guide)
        residual=float(np.linalg.norm(rpt-s['landing'][:2]))
        require(residual<1e-7,'unchanged RR action does not reconstruct the archived landing')
        records.append(dict(unchanged_command_error_m=residual,lift_s=lift,commit_s=prev['t'],touch_plan_s=s['planned_touchdown_s'],
            nominal=s['nominal'][:2],landing=s['landing'][:2],body_xy=c[k,1:3].tolist(),rotation=rotation(c[k]),
            observed=event))
    first,second=records
    preview=[x['plan_publication'][TARGET] for x in requests(path)
        if first['lift_s']<x['sample_time_s']<=second['commit_s'] and TARGET in x['planned_pair']
        and x['plan_publication'][TARGET]['source']=='forecast_pair'][-1]
    require(preview['valid'] and preview['publication_time_s']<=second['commit_s'] and
            preview['publication_time_s']<second['lift_s'],'future or fixed target')
    i=round((preview['publication_time_s']-c[0,0])*500)
    require(abs(c[i,0]-preview['publication_time_s'])<2e-6,'publication time')
    offset=basis(first['rotation']).T@(np.asarray(first['observed']['center_m'])-first['landing'])
    return dict(job=archive.name,history=ref['history'],material=r['specimen'],source_sha256=ref['result_sha256'],
        events=records,target=q,offset=offset,preview=preview,pre_state=c[i])


def replay(item,calibration,margin):
    sample=[z for z in calibration if item['material']!=z['material']]
    offset=np.median([z['offset'] for z in sample],axis=0)
    first,second=item['events']
    p=item['preview'];state=item['pre_state'];v=state[20:22]
    est_touch=p['target_time_s']+margin.handover_lag_s
    seconds=est_touch-.2-p['publication_time_s']
    est_body=state[1:3]+v*seconds
    est_nominal=np.asarray(p['xy'])+v*margin.handover_lag_s
    est_onset=est_touch+margin.delay_s
    target=item['target']
    preview=inverse(est_nominal,rotation(state),target,offset,margin,speed=float(np.linalg.norm(v)))
    next_lift=inverse(second['nominal'],second['rotation'],target,offset,margin)
    uncorrected=inverse(second['nominal'],second['rotation'],target,np.zeros(2),margin)
    observed=second['observed']
    clock_error=observed['onset_s']-est_onset
    track_errors=[]
    for e in (first,second):
        rotation_lift=e.pop('rotation')
        diff=np.asarray(e['observed']['center_m'])-e['landing']
        track_errors.append(dict(direct_mm=1000*float(np.linalg.norm(diff)),
            other_material_offset_mm=1000*float(np.linalg.norm(diff-basis(rotation_lift)@offset))))
    return dict(job=item['job'],history=item['history'],source_sha256=item['source_sha256'],
        calibration_jobs=[z['job'] for z in sample],offset_body_m=offset.tolist(),address=target['xy'],
        preview_time_s=p['publication_time_s'],predicted_lift_body_xy=est_body.tolist(),
        lift_body_error_mm=1000*float(np.linalg.norm(est_body-second['body_xy'])),
        predicted_nominal=est_nominal.tolist(),nominal_error_mm=1000*float(np.linalg.norm(est_nominal-second['nominal'])),
        requested_load_window_s=[est_onset-margin.tolerance_s,est_onset+margin.tolerance_s],
        clock_error_ms=1000*clock_error,within_clock=bool(abs(clock_error)<=margin.tolerance_s),
        preview=preview,replay_at_lift=next_lift,no_bias_at_lift=uncorrected,
        calibration_error_on_executed_steps=track_errors,original=first,following=second)


def hold_motion(path):
    r=read(path/'result.json')
    h=next(e for e in r['events'] if e['event']=='support_commit' and e['b0_mode']==1)
    c=chunks(path/'w55-f','control-*.npz',['time','rolling_contact_velocity','measured_grf','confirmed_contact'])
    pick=(c['time']>=h['t']-1e-8)&(c['time']<h['t']+h['action'][3]-1e-8)
    use=(c['measured_grf'][pick,:,2]>=F)&c['confirmed_contact'][pick]
    speed=np.linalg.norm(c['rolling_contact_velocity'][pick,:,:2],axis=2)
    return dict(job=path.parent.name,branch=path.name,source_sha256=sha(path/'result.json'),
        hold_s=h['action'][3],confirmed_samples=use.sum(0).tolist(),
        speed_p95_mm_s=float(1000*np.percentile(speed[use],95)),
        rolling_contact_travel_mm=(2*(speed*use).sum(0)).tolist())


def main():
    margin=Margin(**read(R/'r1-contact.json')['calibration']['frozen'])
    panel=[]
    for v in check()['cases'].values():
        ref=read(R/(v['parent'].replace('rv3-value','b1-timed')+'.json'))
        p=PRIOR/ref['job']
        require(sha(p/'receipt.json')==ref['receipt_sha256'],'archive receipt')
        panel.extend(history(p,b) for b in ref['branches'])
    calibration=[i for i in panel if i['history']=='loaded']
    rows=[replay(item,calibration,margin) for item in panel]
    held=[hold_motion(p) for p in sorted(NEW.glob('next-b1-reach-*/[lf]*-2')) if p.is_dir()]
    summary=dict(parents=len(calibration),histories=len(rows),previous_wait_branches=len(held),
        first_40ms_over_20pct=sum(r['original']['observed']['continuous_overlap'] for r in rows),
        following_40ms_over_20pct=sum(r['following']['observed']['continuous_overlap'] for r in rows),
        preview_robust=sum(r['preview']['eligible'] for r in rows),within_clock=sum(r['within_clock'] for r in rows),
        next_lift_robust=sum(r['replay_at_lift']['eligible'] for r in rows),
        unchanged_command_max_error_m=max(r[k]['unchanged_command_error_m'] for r in rows for k in ('original','following')),
        all_commands_disjoint=sum(r['replay_at_lift']['all_commands_disjoint'] for r in rows),
        minimum_edge_gap_mm=min(r['replay_at_lift']['lower_bound_edge_gap_mm'] for r in rows),
        following_center_gap_mm=np.percentile([r['following']['observed']['center_error_mm'] for r in rows],[0,50,100]).tolist(),
        projected_gap_mm=np.percentile([r['replay_at_lift']['center_gap_mm'] for r in rows],[0,50,100]).tolist(),
        measured_offset_error_mm={k:float(np.mean([r['calibration_error_on_executed_steps'][1][k] for r in rows]))
                                  for k in ('direct_mm','other_material_offset_mm')})
    publish('landing',__file__,summary=summary,rows=rows,old_wait=held,
        scope='Existing A trajectories only. First continuous 1 N window is distinct from the registered later overlap confirmation. Forecast uses a prior RR publication and constant measured velocity. At-lift analysis uses the logged nominal; no actual swing was changed. No fitted dynamics, new hold, or surface-relative slip claim.')


if __name__=='__main__':
    main()
