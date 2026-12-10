"""Delay the *actual* RR transfer, preserving the registered FR address and the 500 Hz speed ramps."""
from itertools import product
import numpy as np
from w63.ab_native import overlap
from w63.next.contact import (WAIT, QUICK, PROTECT, TARGET, SOLE, RADIUS, TRANSFER, FootChart,
    TargetControl, TargetOptions, TargetPolicy, Intent, project, translate)
from w63.next.target_timing import screen,basis
from w63.reorient_oracle_physics import Treatment

DT=.002
WAIT_S=.500
RAMP=.50
V=.215
SPAN=.040
DELAY_RANGE=(.30,.70)

def advance(v0,until,stop,restart):
    """Integral of the original 500 Hz longitudinal speed limiter, no plant/model calls."""
    ticks=int(round(until/DT));t=DT*np.arange(1,ticks+1)
    brake=(t>stop+1e-9)&(t<=restart+1e-9)
    # An issue at step t is consumed by Mission on the following control tick.
    v=float(v0);dist=0.
    for b in brake:
        v+=max(-RAMP*DT,min(RAMP*DT,(0. if b else v0)-v))
        dist+=v*DT
    return v,dist

def wait_plan(target,m,fork,pub,velocity,R,expiry,off):
    """Use only the forecast available at the FR-clearance split. No known quick arrival is an input."""
    timing=screen(target,m,fork,pub,velocity,R,expiry,off)
    if not timing['eligible']:
        return dict(available=False,reason=timing['reason'])
    commit=timing['prior_commit_s']; expected=timing['expected_load_s']
    requested=expected+WAIT_S
    dt=expected-.20-m.delay_s-commit
    if dt<0 or commit<fork or requested+m.tolerance_s+SPAN>=expiry:
        return dict(available=False,reason='no_uncommitted_window')
    # Predict the relative reach loss at lift. A full ramp both ways cancels
    # the 0.50 s delay in position, up to a single 2 ms reference step.
    v=float(velocity[0])
    v1,x1=advance(v,dt+WAIT_S,0.,WAIT_S)
    nominal=np.array(timing['witnesses'][-1]['nominal'])
    nominal[0]+=x1-dt*v+.31*(v1-v)
    chart=FootChart(target,m)
    q=chart.candidates(nominal,R)
    if q is None or not q['can_hit']:
        return dict(available=False,reason='RR_outside_legal_sole_set')
    commanded=q['hit'];err=basis(R)@np.asarray(off)
    # For every centre in the tracking box, the intersection of the four
    # corner soles is guaranteed occupied. Only count the registered rectangle union.
    xy=np.array(list(product([-1.,1.],repeat=2)))*m.spatial+commanded
    corner=float(np.min(overlap(xy,chart.rect))/SOLE)
    half=np.sqrt(SOLE)/2.-m.spatial
    common=np.maximum(0.,np.minimum(chart.rect[:,2:],commanded+half)-np.maximum(chart.rect[:,:2],commanded-half))
    common_fraction=float(np.sum(np.prod(common,axis=1))/SOLE)
    return dict(available=bool(corner>=.20),reason='empirical_corner_screen' if corner>=.20 else 'tracking_corner_miss',
       quick_estimate_s=expected,requested_s=requested,tolerance_s=m.tolerance_s,selected=dict(commit_s=commit),
       transfer_extra_s=timing['requested_extra_s'],forecast_s=pub['publication_time_s'],
       nominal_xy=nominal.tolist(),intended_xy=commanded.tolist(),loaded_estimate_xy=(commanded+err).tolist(),
       overlap_at_predicted_mean=float(overlap((commanded+err)[None],chart.rect)[0]/SOLE),
       min_tracking_corner_fraction=corner,common_core_fraction=common_fraction,velocity_at_lift=v1,
       position_difference_m=x1-v*dt,remaining_to_lift_s=dt)

class DelayedOptions(TargetOptions):
    def select(self,t):
        c=super().select(t)
        # The hold has no authority to slow the base until a legal four-foot handover.
        if self.intent.mode==WAIT and not self.intent.held and not self.intent.outcome:
            self.w.mission.route_speed=V
            self.events[-1]['route_speed_m_s']=V
        return c

    def transfer(self,t,mission,mq,grf,mask):
        policy=self.policy.option
        before=self.intent.held
        mode,action=super().transfer(t,mission,mq,grf,mask)
        if self.intent.mode==WAIT and not before and self.intent.held:
            if TARGET not in self.w.ctl.next_pair or not bool(mask[1]):
                raise ValueError('wrong wait pair or masked support')
            policy.held_at=float(t)
            self.events[-1].update(actual_brake_issue_s=float(t),route_speed_m_s=0.,no_xy_during_hold=True)
        elif (self.intent.mode==WAIT and self.intent.held and policy.resumed_at is None):
            if mode!=0 or TARGET not in self.w.ctl.next_pair or t<policy.held_at+WAIT_S-1e-9:
                raise ValueError('wait did not preserve the uncommitted diagonal')
            action=action.copy();action[3]+=self.intent.delay['transfer_extra_s']
            assert abs(action[3]-TRANSFER[3])<=RADIUS[3]+1e-10
            policy.resumed_at=float(t)
            self.events[-1].update(action=action.tolist(),resume_speed_m_s=mission.route_speed)
        return mode,action

class DelayedQuick(TargetPolicy):
    def __init__(self,m,off):
        super().__init__(WAIT,m,WAIT_S);self.off=off
        self.held_at=None;self.resumed_at=None
    def bind(self,w):
        self.w=w;self.runner=w.ctl.w63_runner
        assert isinstance(self.runner,DelayedOptions) and isinstance(w.ctl,TargetControl)
        t=float(w.data.time);target=w.registry.public();expiry=w.protocol['support_s']+w.protocol['query_turn_s']
        assert w.registry.interference is None and target is not None
        plan=wait_plan(target,self.margin,t,w.ctl.plan_publication[TARGET],w.mission.v,
                       w.data.xmat[w.base].reshape(3,3),expiry,self.off)
        if not plan['available']:raise ValueError('ineligible wait at live fork')
        self.intent=Intent(WAIT,target,self.margin,t,expiry,plan)
        self.runner.intent=self.intent;w.registry.arm(self.intent)
    def __call__(self,c):
        if not self.intent.held and c['t']>=self.intent.delay['selected']['commit_s']-self.margin.tolerance_s:
            if TARGET not in c['pending_pair'] or not c['mask'][WAIT]:
                self.intent.outcome='masked_wrong_pair_or_hold'
        return super().__call__(c)
    def finish(self,r):
        super().finish(r)
        r['target_execution'].update(hold_issue_s=self.held_at,resume_issue_s=self.resumed_at,
                 requested_hold_s=WAIT_S,hold_elapsed_s=None if self.resumed_at is None else self.resumed_at-self.held_at)

class DelayedTreatment(Treatment):
    options_type=DelayedOptions
    def __init__(self,history,ix,area,m,off):
        super().__init__(WAIT,history,ix,area);self.option=DelayedQuick(m,off)
    def finish(self,r):
        super().finish(r);self.option.finish(r)
