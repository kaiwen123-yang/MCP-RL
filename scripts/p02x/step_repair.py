"""Target-centre development on independent, physically generated histories.
Never substitute an old P01 timestamp for the upcoming legal handover."""
from .resident import ROOT,DATA,PLAN,read,put,head,FLAGS
from .storage import check
from .ladder import sha
from .footprints import original
from .design import PAIRS
from .margin import floor_fraction
from .onset import first_contact
from .follow import V1
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import json,os,sys,subprocess,traceback,time
from collections import Counter

STABLE=ROOT.parent/'MCP-RL-p02x-465c2db47fe1/work/p02x'
MODES=('joint','timing','progress','endpoint')
DT=.0002

def native(path):
    for mat,act in zip(sorted(path.glob('material-*.npz')), sorted(path.glob('actuation-*.npz')),strict=True):
        with np.load(mat) as a, np.load(act) as b:
            foot=a['foot'];sig=b['signal']
            ticks=np.rint(foot[:,1]*5000).astype(int)
            check(np.array_equal(ticks,np.rint(sig[:,0]*5000).astype(int)),'time binding')
            yield ticks*DT,foot[:,6:18].reshape(-1,4,3),sig[:,25:37].reshape(-1,4,3),foot[:,2:6].astype(bool)

def support(path,rect,history,ground):
    from w63.ab_native import overlap,runs
    a=list(native(path))
    t,x,f,soft=[np.concatenate(p) for p in zip(*a)]
    load=(f[:,:,2]>=1.)
    region=np.stack([overlap(x[:,k,:2],rect)/.001 for k in range(4)],axis=1)
    active=load if ground=='rigid' else load&soft
    valid=(region>=.2)&active
    segments=list(runs(valid[:,1]))
    longest=max([b-a for a,b in segments],default=0)
    maxload=float(np.max(region[active],initial=0.))
    source=float(np.max(region[active[:,1],1],initial=0.))
    return dict(verified=bool(longest>=201 if history=='loaded' else maxload<.20),
        ground=ground,source_overlap=source,all_feet_max=maxload,source_longest_samples=int(longest),
        source_last_s=float(t[segments[-1][1]-1]) if segments else None,virtual=ground=='rigid')

def measure(w,d,rect,target,pre):
    from w63.ab_native import overlap,runs
    from w63.next.execution_gate import hard_rows
    agent=w.ctl;flight=agent.accepted
    audit=hard_rows(d,w.model) if list((d/'w55-f').glob('control-*.npz')) else None
    a=list(native(d))
    row=dict(mode=agent.method,hard=audit,flight=flight,exchange=agent.proposals,
             prepared=pre['verified'],source_only=pre['source_overlap'],stop=w.stop,
             realized_steps=sum(len(x[0]) for x in a),passed=False,reason=w.stop or 'no_reachable_transfer')
    if w.stop or not flight or not a:return row
    if not flight['legal']:return dict(row,reason='outside_execution_box')
    t,x,f,soft=[np.concatenate(p) for p in zip(*a)]
    later=[e['time_s'] for e in agent.applied_trajectories if e['leg']==3 and e['time_s']>flight['lift_s']+1.e-6]
    end=min(later) if later else float(t[-1]+DT)
    i=first_contact(t,f[:,3,2],flight['lift_s']+flight.get('duration_s',.20)/2,end)
    if i is None:return dict(row,reason='unloaded')
    ov=overlap(x[:,3,:2],rect)/.001
    on=(t>=t[i])&(t<end)&(f[:,3,2]>=1)
    if not pre['virtual']:on&=soft[:,3]
    spans=[(a,b) for a,b in runs(on&(ov>=.20)) if b-a>=201]
    confirm=float(t[spans[0][0]+200]) if spans else None
    until=confirm if confirm else end
    interference=[]
    for k in range(3):
        # Ignore the tail of the actual FR source load only until its first release.
        loaded=f[:,k,2]>=1.
        if k==1 and loaded[0] and not pre['virtual']:
            off=np.flatnonzero(~loaded)
            loaded[:int(off[0]) if len(off) else len(t)]=False
        crossed=loaded&(t<until)&(overlap(x[:,k,:2],rect)>=.0002)
        if np.any(crossed):interference.append(dict(leg=k,first_s=float(t[np.flatnonzero(crossed)[0]])))
    dist=float(1000*np.linalg.norm(x[i,3,:2]-target))
    clock=float(1000*(t[i]-flight['target_s']))
    reasons=[]
    if not audit or audit['bad_ticks']:reasons.append('hard_limit')
    if not pre['verified']:reasons.append('history_not_prepared')
    if interference:reasons.append('other_foot')
    if dist>10:reasons.append('position')
    if abs(clock)>30:reasons.append('time')
    if not spans:reasons.append('no_sustained_overlap')
    return dict(row,reason=reasons[0] if reasons else 'hit',failed_conditions=reasons,
        passed=not reasons,onset_s=float(t[i]),position_mm=dist,clock_ms=clock,
        measured_xy=x[i,3,:2].tolist(),earliest_confirmation_s=confirm,
        actual_plan_error_ms=float(1000*(t[i]-flight['lift_s']-flight.get('duration_s',.20))),
        prior_P01_error_ms=float(1000*(t[i]-agent.historical_time)),
        max_overlap=float(np.max(ov[on],initial=0.)),interference=interference)

def parent(mode,history,pair,folder,methods=MODES):
    from w62.motion.world import MotionWorld,PROTOCOL,run_support,save
    from w62.motion.b0 import FootprintB0,TRANSFER,RADIUS
    from w63.cd_projection import CurrentChartProjection
    from w63.reorient_oracle_physics import integration,digest_array
    from w63.next.execution_gate import hard_rows
    from w63.ab_native import overlap
    cfg=read(PROTOCOL);mat,seed=map(int,pair.split('-'))
    cfg.update(support_s=6.2,query_s=24.,query_turn_s=11.,far_progress_min_m=.70,home_radius_m=.12)
    rng=np.random.default_rng(seed);entry=cfg['development_cases']['A']
    entry['vy']+=float(rng.uniform(-.01,.01));entry['yaw_rad']+=float(rng.uniform(-.008,.008))
    source=original(pair,history)/'result.json'
    ref=read(source);target=np.array(ref['registered_target']['xy'])
    rect=np.array(ref['registered_target']['rectangles'])
    calibration=V1/'L4_inverse.json'
    check(sha(calibration)==read(V1/'state.json')['tasks']['L4_inverse']['sha256'],'inverse model binding')
    fit=read(calibration)['fits'][pair]
    bias=np.array(fit['bias'][:2]);box=max(fit['uncertainty'][:2])+.215*fit['uncertainty'][2]
    goal=target-bias
    fixed=methods[0] in ('clock','phase','duration','preview','paired','reobserve','transport')
    phase_lock=methods[0] in ('phase','duration','preview','paired','reobserve','transport')
    lead=float(fit['bias'][2])
    def bounded_endpoint(R,nominal,exact_box=False):
        # Project the inverse endpoint into the original box. Use the full
        # uncertainty envelope for the geometric decision, then measure it.
        request=R@(goal-nominal)
        actual=R.T@np.clip(request,-RADIUS[:2],RADIUS[:2])
        predicted=nominal+actual+bias
        upper=float(np.linalg.norm(predicted-target)+np.sqrt(2.)*box)
        if exact_box:
            # The farthest vertex of the same world-coordinate square.
            # Its coordinates have the sign of the center residual.
            upper=float(np.linalg.norm(np.abs(predicted-target)+box))
        return request,actual,predicted,upper
    class Center(CurrentChartProjection,FootprintB0):
        method=None
        proposal=None
        accepted=None
        executing=None
        preflight=None
        historical_time=float(ref['target_execution']['chosen']['planned_touch_s'])
        def frame(self,mq):
            u=mq['R'][:2,0];u=u/np.linalg.norm(u)
            return np.array([u,[-u[1],u[0]]])
        def w62_decide(self,t,mission,mq,grf,mask):
            cmd=TRANSFER.copy()
            # Advance the preparatory transfers before the FR writes and
            # before the last all-stance opportunity. No committed change.
            if phase_lock and not self.accepted and 5.65<=t<self.historical_time-.16:
                # Leave the write step alone. Predicted full transfers include
                # observed search and load confirmation. Use past liftoffs only.
                if not hasattr(self,'prepare_request'):self.prepare_request=self.request_count
                nleft=max(0,4-int(self.request_count-self.prepare_request))
                if nleft:
                    flights=sorted(set(float(a['time_s']) for a in self.applied_trajectories))[-4:]
                    confirm=float(np.clip(np.median(np.diff(flights))-.07,.20,.26))
                    # Smooth the last observed transfer with its 220 ms
                    # nominal swing plus contact-settling interval.
                    stand=.5*(confirm+.22)
                    ideal=(self.historical_time-.20+.010-.07-t)/nleft-stand
                    cmd[3]=float(np.clip(.002*round(ideal/.002),.05,.09))
                    if self.method in ('preview','paired','reobserve','transport') and nleft==1 and 1 in self.next_pair:
                        # Do not wait for RR to become the next pair. Make
                        # the preceding diagonal finish early enough for a
                        # loaded, confirmed transfer at the registered time.
                        recent=sorted(set(e['time_s'] for e in self.applied_trajectories))
                        past=[t-recent[-1]-.20]
                        for x,y in zip(recent[-5:-1],recent[-4:]):
                            sent=max(a['time_s'] for a in self.w62_decisions if a['time_s']<y-1.e-6)
                            past.append(sent-x-.20)
                        # At the FR/RL request use the settling times of the
                        # last two FR/RL flights only. The other diagonal's
                        # longer unload transient must not force a short step.
                        if self.method in ('paired','reobserve','transport'):
                            same=[v for v,start in zip(past[1:],recent[-5:-1]) if
                                  any(e['leg']==1 and e['time_s']==start for e in self.applied_trajectories)]
                            check(len(same)==2,'FR/RL timing history')
                            observed=np.median(same)
                        else:observed=max(past)
                        dwell=max(self.cfg['contact_events']['touch_confirm_s'],float(observed))
                        room=self.historical_time-t-.16-.05-lead-dwell
                        # Total free-flight allowance is distributed over
                        # the current release and the next uncommitted swing.
                        if room<cmd[3]+.20:
                            cmd[3]=.05
                            duration=float(np.clip(.002*np.floor((room-.05)/.002),.16,.20))
                            self.preflight=dict(decision_s=float(t),release_s=float(cmd[3]),
                                 duration_s=duration,observed_dwell_s=float(dwell),pair=self.next_pair.tolist(),
                                 lifted=[])
            elif fixed and not self.accepted and 5.10<=t<self.historical_time-.20 and not phase_lock:
                cmd[3]=.05
            if not self.method or self.accepted or self.proposal or 3 not in self.next_pair or t>8.55:
                return 0,cmd
            # Prospective rule. Current body state, nominal hip and published move only.
            hip=(mq['R']@self.nominal_feet_body[3])[:2]
            v=mission.v[:2];vm=mq['com_velocity'][:2]
            xy=self.model_data_root[:2]+hip+.35*v+.04*(vm-v)
            if fixed:
                stamp=self.historical_time
                R=self.frame(mq)
                preferred=stamp-.20-t-lead
                options=[]
                # Candidate release times in exact 500 Hz ticks. A support
                # hold may buy time, but requires another real decision.
                for duration in ((.20,.18,.16) if self.method in ('duration','preview','paired','reobserve','transport') else (.20,)):
                  preferred=stamp-duration-t-lead
                  waits=([0.]+[.002*j for j in range(25,51)] if self.method in ('paired','reobserve','transport') else [0.,.05,.076,.10])
                  for wait in (waits if mask[1] else [0.]):
                    aim=preferred-wait
                    times=sorted(set([.05,.07,.09,float(np.clip(.002*round(aim/.002),.05,.09))]))
                    if self.method in ('preview','paired','reobserve','transport'):times=[i*.002 for i in range(25,46)]
                    for lag in times:
                        eta=t+wait+lag+duration
                        nom=xy+(wait+lag)*vm
                        req,offset,pred,upper=bounded_endpoint(R,nom)
                        err=abs(eta+lead-stamp)
                        options.append((max(err/.030,upper/.010),err,wait,lag,nom,req,pred,upper,duration))
                score,err,wait,lag,nom,delta,pred,upper,duration=min(options,key=lambda q:q[:4])
                row=dict(decision_s=float(t),request=int(self.request_count),delay_s=lag,
                    nominal_xy=nom.tolist(),required_m=delta.tolist(),
                    utilization=float(np.max(abs(delta)/RADIUS[:2])),
                    planned_overlap=floor_fraction(pred,rect,0.),minimum_overlap=floor_fraction(pred,rect,box),
                    confirmed=int(np.sum(self.confirmed)),pair=self.next_pair.tolist(),target_s=stamp,
                    predicted_error_mm=upper*1000,forecast_clock_error_ms=err*1000,planned_s=t+wait+lag+duration,duration_s=duration)
                if self.method=='transport' and (err>.030 or upper>.010):
                    # Propagate root translation, tilted hip and the feedback
                    # term to liftoff. The old projection held the hip and COM
                    # velocity fixed throughout the pending transfer.
                    root_v=w.data.qvel[:2].copy()
                    omega=mq['R']@w.data.qvel[3:6]
                    hip_rate=np.cross(omega,mq['R']@self.nominal_feet_body[3])[:2]
                    transported=[]
                    for _,_,hold,release,_,_,_,_,flight_s in options:
                        h=hold+release
                        vel_at_lift=vm+np.clip(v-vm,-.5*h,.5*h)
                        displacement=h*(root_v+.5*(vel_at_lift-vm)+hip_rate)
                        nom=xy+displacement+.04*(vel_at_lift-vm)
                        req,_,pred,bound=bounded_endpoint(R,nom,True)
                        clock_error=abs(t+h+flight_s+lead-stamp)
                        score=max(clock_error/.030,bound/.010)
                        transported.append((score,clock_error,hold,release,nom,req,pred,bound,flight_s))
                    _,err,wait,lag,nom,delta,pred,upper,duration=min(transported,key=lambda q:q[:4])
                    row.update(delay_s=lag,nominal_xy=nom.tolist(),required_m=delta.tolist(),
                               utilization=float(np.max(abs(delta)/RADIUS[:2])),planned_overlap=floor_fraction(pred,rect,0.),
                               minimum_overlap=floor_fraction(pred,rect,box),forecast_clock_error_ms=err*1000,
                               predicted_error_mm=upper*1000,planned_s=t+wait+lag+duration,duration_s=duration,
                               transported=True,uncertainty_box_half_m=float(box))
                self.proposals.append(row)
                if err<=.030 and upper<=.010 and row['minimum_overlap']>=.20:
                    if wait>0.:
                        row['prospective_hold_s']=wait
                        cmd[3]=wait
                        return 1,cmd
                    self.proposal=row
                    cmd[3]=lag
                elif self.method in ('reobserve','transport') and mask[1]:
                    # A negative forecast at a single all-stance sample does
                    # not identify the body velocity 50-100 ms later. Spend
                    # the permitted support hold on a new measurement only
                    # if a legal release can still meet the immutable clock.
                    holds=[]
                    for ticks in range(25,51):
                        hold=.002*ticks
                        earliest=t+hold+.05+.16+lead
                        latest=t+hold+.09+.20+lead
                        reach=min(.215,float(mission.task['command_speed_m_s']))*(hold+.09)+float(np.linalg.norm(RADIUS[:2]))
                        if earliest<=stamp+.030 and latest>=stamp-.030 and np.linalg.norm(goal-xy)<=reach:
                            holds.append((abs(t+hold+.07+.16+lead-stamp),hold))
                    if holds:
                        _,hold=min(holds)
                        row.update(observation_hold_s=hold,prospective_hold_s=hold)
                        cmd[3]=hold
                        return 1,cmd
                return 0,cmd
            candidates=[]
            for lag in ((.05,.07,.09) if self.method in ('timing','joint','vector','bounded') else (.07,)):
                nom=xy+lag*vm
                delta=self.frame(mq)@(goal-nom)
                need=float(np.max(abs(delta)/RADIUS[:2]))
                candidates.append((need,abs(lag-.07),lag,nom,delta))
            need,_,lag,nom,delta=min(candidates,key=lambda v:v[:2])
            row=dict(decision_s=float(t),request=int(self.request_count),delay_s=lag,
                nominal_xy=nom.tolist(),required_m=delta.tolist(),utilization=need,
                planned_overlap=floor_fraction(goal,rect,0.),minimum_overlap=floor_fraction(goal,rect,box),
                confirmed=int(np.sum(self.confirmed)),pair=self.next_pair.tolist(),target_s=float(t+lag+.20))
            self.proposals.append(row)
            if need<=1 and row['minimum_overlap']>=.20:
                self.proposal=row
                cmd[3]=lag
            elif self.method in ('vector','bounded') and mask[1] and delta[0]>RADIUS[0] and row['minimum_overlap']>=.20:
                # One legal all-support hold buys fore-aft travel, without
                # moving an already committed foot or promising a future landing.
                holds=[]
                for hold in (.05,.075,.10):
                    for release in (.05,.07,.09):
                        shifted=self.frame(mq)@(goal-xy-(hold+release)*vm)
                        cost=float(np.max(abs(shifted)/RADIUS[:2]))
                        if cost<=1.:holds.append((cost,hold,release))
                if holds:
                    cost,hold,release=min(holds)
                    row.update(prospective_hold_s=hold,forecast_release_s=release,hold_cost=cost)
                    cmd[3]=hold
                    return 1,cmd
            return 0,cmd
        def _start_swing(self,t,leg,*args):
            self.executing=(t,leg)
            super()._start_swing(t,leg,*args)
            duration=.20
            if self.method in ('preview','paired','reobserve','transport') and self.preflight and leg in self.preflight['pair'] and leg not in self.preflight['lifted']:
                duration=self.preflight['duration_s']
                self.preflight['lifted'].append(int(leg))
            if self.method in ('duration','preview','paired','reobserve','transport') and self.proposal and (
                    self.accepted is None or abs(self.accepted['lift_s']-t)<1.e-7):
                duration=self.proposal['duration_s']
            if duration<.20:
                # Rebuild both diagonal splines at lift, with the actual
                # initial position/velocity and exactly the same endpoint.
                from s1_w54_f_r52_backend import quintic
                mq=args[1];s=self.swing[leg];dt=duration;h=dt/2
                a=mq['feet'][leg].copy();v=mq['foot_velocity'][leg].copy();b=s['landing']
                mid=(a+b)/2;mid[2]=max(a[2],b[2])+.03
                vm=(b-a)/dt;vm[2]=0.
                zero=np.zeros(3)
                s.update(end=t+dt,apex=t+h,half=h,rise=quintic(a,v,zero,mid,vm,zero,h),
                         fall=quintic(mid,vm,zero,b,zero,zero,h))
                self.applied_trajectories[-1]['planned_touchdown_s']=float(t+dt)
            self.executing=None
        def _swing_reference(self,t,leg):
            s=self.swing[leg]
            if s and 'half' in s:
                from s1_w54_f_r52_backend import curve
                h=s['half'];tau=float(np.clip(t-s['start'],0.,2*h))
                return curve(s['rise'],tau) if tau<=h else curve(s['fall'],tau-h)
            return super()._swing_reference(t,leg)
        def _future_contact_feet(self,t,times,mq,mission):
            contact,feet=super()._future_contact_feet(t,times,mq,mission)
            if self.method in ('duration','preview','paired','reobserve','transport'):
                for leg,s in enumerate(self.swing):
                    if s and 'half' in s and self.event_mode[leg]=='swing':
                        for j in np.flatnonzero((times>=s['start'])&(times<s['end'])):
                            feet[j,leg]=self._swing_reference(times[j],leg)[0]
            return contact,feet
        def _foot_shift(self,t,leg,nominal,mq):
            R=self.frame(mq);delta=np.zeros(3)
            if leg==1 and 5.15<t<5.90:
                desired=R@(target-nominal[:2])
                if history=='loaded':
                    delta[:2]=R.T@np.clip(desired,-RADIUS[:2],RADIUS[:2])
                else:
                    # Only alter the physical approach. Choose the farther fore-aft endpoint.
                    sign=1. if desired[0]<=0 else -1.
                    delta[:2]=R.T@np.array([sign*RADIUS[0],0.])
            if leg==3 and self.proposal is not None and self.accepted is None:
                req=R@(goal-nominal[:2]);legal=bool(np.all(abs(req)<=RADIUS[:2]))
                if fixed:
                    req,off,pred,upper=bounded_endpoint(R,nominal[:2],self.method=='transport')
                    legal=bool(upper<=.010 and floor_fraction(pred,rect,box)>=.20)
                    if legal:delta[:2]=off
                elif legal:delta[:2]=R.T@req
                if self.executing==(t,leg):
                    self.accepted=dict(**self.proposal,lift_s=float(t),legal=legal,actual_required_m=req.tolist(),
                                       commanded_xy=(nominal[:2]+delta[:2]).tolist())
            return delta,0.,False
    w=MotionWorld(folder/'prefix','A',mat,cfg,(Center,))
    if mode=='rigid':w.joint.ground.kind='rigid'
    w.ctl.w62_target_xy=None
    run_support(w);w.flush()
    if w.stop:
        save(folder/'prefix.json',dict(stop=w.stop,steps=w.joint.physics_steps,verified=False))
        return
    pre=support(folder/'prefix',rect,history,mode)
    pre.update(pair=pair,history=history,target=target.tolist(),source_sha256=sha(source),steps=w.joint.physics_steps,
               integration_sha256=digest_array(integration(w)),hard=hard_rows(folder/'prefix',w.model),source=head(),**FLAGS)
    save(folder/'prefix.json',pre)
    # Use only past committed RR steps to estimate the next two release cycles.
    recent=[e for e in w.ctl.applied_trajectories if e['leg']==3][-4:]
    period=float(np.median(np.diff([e['time_s'] for e in recent])))
    start=float(w.data.time);phase=recent[-1]['time_s']
    times=[phase+i*period for i in (1,2,3,4) if phase+i*period>start]
    x0=w.data.qpos[0]+(w.data.xmat[w.base].reshape(3,3)@w.ctl.nominal_feet_body[3])[0]
    required=[(goal[0]-x0)/(.35+at-start) for at in times]
    tempo=min((abs(v-.205),at,v) for at,v in zip(times,required) if v>0.)
    vx=float(np.clip(tempo[2],.12,.215))
    for method in methods:
        if method in ('vector','bounded'):
            # The original four arms are unchanged and not reissued.
            old=ROOT.parent/'MCP-RL-p02x-f277a09336e9/work/p02x/artifacts'/f'L4R_{mode}_{history}'/pair/'prefix.json'
            pre['reference_prefix_sha256']=sha(old)
            prior=read(old)
            pre['paired_start']=prior['integration_sha256']==pre['integration_sha256']
            check(pre['source_sha256']==prior['source_sha256'] and pre['target']==prior['target'],'different target')
            save(folder/'prefix.json',pre)
        if fixed:
            pre.update(paired_start=False,new_physical_preparation=True,registered_target_s=w.ctl.historical_time)
            save(folder/'prefix.json',pre)
        with (folder/(method+'.issued')).open('x') as f:
            json.dump(dict(id=method,at=start,prefix=pre['integration_sha256'],previous_period_s=period,
                proposed_lift_s=tempo[1] if method in ('progress','joint') else None,effective_speed=vx if method in ('progress','joint') else None,reference_s=w.ctl.historical_time if fixed else None,**FLAGS),f)
        pid=os.fork()
        if pid==0:
            try:
                dest=folder/method;w.branch_outputs(dest);w.ctl.method=method;w.ctl.proposals=[]
                original_update=w.mission.update
                steering=[]
                def update(t,*args):
                    last=w.mission.v.copy()
                    goal_body,yaw=original_update(t,*args)
                    if method in ('progress','joint') and w.ctl.accepted is None and w.mission.phase=='outbound':
                        desired=min(vx,float(w.mission.task['command_speed_m_s']))
                        diff=float(last[0]+np.clip(desired-last[0],-.001,.001)-w.mission.v[0])
                        w.mission.v[0]+=diff;w.mission.body_target[0]+=.002*diff
                        goal_body=w.mission.body_target.copy()
                    if (fixed or method=='bounded' or (method=='vector' and not w.ctl.accepted)) and w.mission.phase=='outbound':
                        dt,pos=args[:2]
                        hip=(w.data.xmat[w.base].reshape(3,3)@w.ctl.nominal_feet_body[3])[:2]
                        # Servo the predicted nominal (unshifted) hind foot. The
                        # endpoint is still checked in the yaw frame at lift.
                        dy=goal[1]-pos[1]-hip[1]
                        vy=float(np.clip(dy/.35,-.12,.12))
                        cap=float(w.mission.task['command_speed_m_s'])
                        if fixed or method=='bounded':
                            # The policy refreshes its speed cap every 0.5 s.
                            # It may tighten the registered target, never raise it.
                            cap=min(.215,cap)
                            if w.ctl.accepted:vy=float(np.clip(w.mission.v[1],-.12,.12))
                        want=np.array([min(w.mission.v[0],np.sqrt(cap*cap-vy*vy)),vy])
                        delta=want-last[:2]
                        slew=max(abs(delta))
                        cmd=last[:2]+delta*(.5*dt/slew if slew>.5*dt else 1.)
                        if fixed or method=='bounded':
                            # Mission.update already integrated x only.
                            w.mission.body_target[0]+=dt*(cmd[0]-w.mission.v[0])
                            w.mission.body_target[1]+=dt*cmd[1]
                        else:w.mission.body_target[:2]+=dt*(cmd-w.mission.v[:2])
                        w.mission.v[:2]=cmd
                        goal_body=w.mission.body_target.copy()
                        steering.append([t,*cmd,dy,max(abs(cmd-last[:2]))/dt])
                    return goal_body,yaw
                w.mission.update=update
                w.advance(4750);w.save_trajectory()
                r=measure(w,dest,rect,target,pre)
                if method in ('preview','paired','reobserve','transport'):r['preceding_transfer']=w.ctl.preflight
                if fixed or method in ('vector','bounded'):
                    u=np.asarray(steering)
                    np.savez_compressed(dest/'steering.npz',t_vx_vy_dy_max_accel=u)
                    r.update(peak_command_m_s=float(np.linalg.norm(u[:,1:3],axis=1).max()),
                             peak_lateral_m_s=float(max(abs(u[:,2]))),peak_axis_accel=float(max(u[:,4])),
                             paired_start=pre['paired_start'],holds=sum('prospective_hold_s' in a for a in r['exchange']))
                    if r['peak_command_m_s']>.2150001 or r['peak_axis_accel']>.500001 or r['peak_lateral_m_s']>.120001:
                        r.update(passed=False,reason='command_limit')
                if pre['hard']['bad_ticks']:r.update(passed=False,reason='prefix_hard_limit')
                save(dest/'result.json',r);os._exit(0)
            except BaseException:
                (folder/(method+'.error')).write_text(traceback.format_exc());os._exit(1)
        _,rc=os.waitpid(pid,0)
        if rc:raise RuntimeError('unresolved child '+method)

def group(mode,history):
    k=f'L4R_{mode}_{history}';folder=DATA/'artifacts'/k;folder.mkdir(parents=True,exist_ok=False)
    def run(pair):
        d=folder/pair;d.mkdir()
        with (d/'process.log').open('xb') as f:
            return subprocess.call([sys.executable,'-B','-m','p02x.step_repair','one',mode,history,pair,str(d)],stdout=f,stderr=f)
    with ThreadPoolExecutor(4) as ex:statuses=list(ex.map(run,PAIRS))
    rows=[read(p) for p in sorted(folder.glob('*/*/result.json'))]
    prefixes=[read(p) for p in folder.glob('*/prefix.json')]
    return dict(ok=True,passed=len(rows)==16 and not any(statuses),closed=len(rows),denominator=16,
        issued=len(list(folder.glob('*/*.issued'))),verified_prefixes=sum(x['verified'] for x in prefixes),
        technical_workers=statuses,physics_steps=sum(x['steps'] for x in prefixes)+sum(x['realized_steps'] for x in rows),
        hits=sum(r['passed'] for r in rows),reasons=dict(Counter(r['reason'] for r in rows)),
        by_method={m:sum(r['passed'] for r in rows if r['mode']==m) for m in MODES},
        scope='target-centre development probes only; frozen G2 denominator and verdict unchanged')
def vector(history,method='vector'):
    group_id={'transport':'L4X','reobserve':'L4Q','paired':'L4F','preview':'L4A','duration':'L4D','bounded':'L4K','vector':'L4V','clock':'L4T','phase':'L4P'}[method]
    folder=DATA/'artifacts'/(group_id+'_TM02_'+history)
    folder.mkdir(parents=True,exist_ok=False)
    def run(pair):
        d=folder/pair;d.mkdir()
        with (d/'process.log').open('xb') as f:
            return subprocess.call([sys.executable,'-B','-m','p02x.step_repair','steer',history,pair,str(d),method],stdout=f,stderr=f)
    # The 4-core placement graph closed before the bounded cohort.
    with ThreadPoolExecutor(1 if method=='vector' else 4) as threads:
        statuses=list(threads.map(run,PAIRS))
    rows={p.parent.parent.name:read(p) for p in sorted(folder.glob('*/'+method+'/result.json'))}
    pre=[read(p) for p in folder.glob('*/prefix.json')]
    return dict(ok=True,closed=len(rows),denominator=len(PAIRS),technical_workers=statuses,
        issued=len(list(folder.glob('*/*.issued'))),verified_prefixes=sum(x['verified'] for x in pre),
        paired_starts=sum(x.get('paired_start',False) for x in pre),hits=sum(x['passed'] for x in rows.values()),
        reasons=dict(Counter(x['reason'] for x in rows.values())),
        physics_steps=sum(x['steps'] for x in pre)+sum(x['realized_steps'] for x in rows.values()),
        scope='P01 target time and world mark, independently prepared TM02 development' if method in ('clock','phase','duration','preview','paired','reobserve','transport') else 'Steered TM02 development; no rescore or progression of frozen G2.',
        results={k:{f:v for f,v in x.items() if f in ('reason','passed','holds','paired_start','position_mm','clock_ms',
                  'prior_P01_error_ms','peak_command_m_s','peak_axis_accel','peak_lateral_m_s','onset_s')} for k,x in rows.items()})

if __name__=='__main__':
    if sys.argv[1]=='one':parent(*sys.argv[2:5],Path(sys.argv[5]))
    elif sys.argv[1]=='steer':parent('TM02',sys.argv[2],sys.argv[3],Path(sys.argv[4]),(sys.argv[5],))
    elif sys.argv[1] in ('vector','bounded','clock','phase','duration','preview','paired','reobserve','transport'):print(json.dumps(vector(sys.argv[2],sys.argv[1]),allow_nan=False))
    else:print(json.dumps(group(*sys.argv[1:]),allow_nan=False))
