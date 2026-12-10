"""Unissued reference design. Keep the 0.50 s four-foot hold and the original x/y box.
The caller supplies a signed longitudinal forecast error fitted on separate material.
"""
import numpy as np
from w63.next.contact import FootChart,TARGET,WAIT,SOLE,HALF,overlap
from w63.next.target_timing import basis
from w63.repair.wait import DT,WAIT_S,V,RAMP,DelayedOptions,DelayedQuick,DelayedTreatment

def overlap_floor(centre,rect,err):
    # A union of disjoint axis-aligned rectangles. On every box between these
    # edge breakpoints the overlap is bilinear, so a minimum occurs at a corner.
    pts=[]
    for i in (0,1):
        lo,hi=centre[i]-err,centre[i]+err
        edges=np.unique(rect[:,[i,i+2]])
        changes=np.r_[edges-HALF,edges+HALF]
        pts.append(np.unique(np.r_[lo,changes[(changes>lo)&(changes<hi)],hi]))
    x,y=np.meshgrid(*pts)
    p=np.c_[x.ravel(),y.ravel()]
    return float(overlap(p,rect).min()/SOLE)

def progress_plan(quick_clock,chart,yaw_frame,v_ref,lag_m):
    """Inverse reference-distance budget when both ramps finish before RR liftoff."""
    v0=float(v_ref[0]);rack=quick_clock['remaining_to_lift_s']
    if not (0.<v0<=V+1.e-8 and lag_m>0 and WAIT_S>=v0/RAMP and rack>=v0/RAMP):
        return dict(eligible=False,reason='insufficient_time_for_both_ramps')
    # At equal requested contact delay, keeping u through the hold recovers u*T
    # versus a full-stop command. Quantise upward to a single 500 Hz ramp step.
    dv=DT*RAMP;u=float(np.ceil(lag_m/(WAIT_S*dv))*dv)
    if u>=v0:return dict(eligible=False,reason='not_recoverable_within_current_speed')
    base=np.asarray(quick_clock['nominal_xy'],float)
    delayed=base.copy();delayed[0]-=lag_m
    proposed=delayed.copy();proposed[0]+=u*WAIT_S
    solution=chart.candidates(proposed,yaw_frame)
    old=chart.candidates(delayed,yaw_frame)
    if solution is None or not solution['can_hit']:return dict(eligible=False,reason='no_legal_sole_intersection')
    floor=overlap_floor(solution['hit'],chart.rect,chart.margin.spatial)
    return dict(eligible=bool(floor>=.20),reason='bounded_progress_reference' if floor>=.20 else 'tracking_uncertainty',
        observed_lag_from_other_material_m=lag_m,hold_reference_mps=u,extra_nominal_travel_m=u*WAIT_S,
        planned_lift_xy_without_correction=delayed.tolist(),original_can_hit_after_lag=bool(old and old['can_hit']),
        corrected_nominal_xy=proposed.tolist(),corrected_projected_xy=solution['hit'].tolist(),
        predicted_minimum_fraction=floor,tracking_box_m=chart.margin.spatial,
        minimum_ramp_time_s=(v0-u)/RAMP,hold_duration_s=WAIT_S,remaining_to_next_lift_s=rack)

class ProgressOptions(DelayedOptions):
    def transfer(self,t,mission,mq,grf,mask):
        before=self.intent.held
        mode,cmd=super().transfer(t,mission,mq,grf,mask)
        if self.intent.mode==WAIT and self.intent.held and not before:
            proposal=self.policy.option.progress
            assert proposal['eligible'] and mode==1 and float(cmd[3])==WAIT_S and np.all(cmd[:3]==0.)
            mission.route_speed=proposal['hold_reference_mps']
            self.events[-1].update(hold_progress_reference_m_s=mission.route_speed)
        return mode,cmd

class ProgressPolicy(DelayedQuick):
    """The position budget is checked at the fork; the speed change waits for a legal support commit."""
    def __init__(self,m,off,lag_m):
        super().__init__(m,off);self.lag_m=lag_m
    def bind(self,w):
        super().bind(w)
        plan=self.intent.delay
        self.progress=progress_plan(plan,self.intent.chart,w.data.xmat[w.base].reshape(3,3),w.mission.v,self.lag_m)
        if not self.progress['eligible']:raise ValueError('No qualified same-address progress request')
        plan['progress_correction']=self.progress
    def finish(self,r):
        super().finish(r);r['target_execution']['progress_correction']=self.progress

class ProgressTreatment(DelayedTreatment):
    options_type=ProgressOptions
    def __init__(self,history,ix,area,m,off,lag_m):
        super().__init__(history,ix,area,m,off)
        self.option=ProgressPolicy(m,off,lag_m)
