"""High-yaw native 90-degree mission. Keep the 4 s observation separate
from turn completion at 7.5 s. Both release and onset trigger synchronous MPC.
"""
import sys
import numpy as np
from p04 import native_p1 as p
from p03.f_clock import continuous, require, tick

class Horizon(p.Factorial):
    forecasting_hold=False
    turn_started=False
    brake_yaw=False
    speed_cap=False

    def signal(self,hold,release,notice):
        self.p04_replan=release or (hold and not self.r2_blocked)
        return super().signal(hold,release,notice)

    def _update_schedule(self,t,*args):
        if self.r2_method and not self.r2_pending and self.w62_mode is None:
            # Enforce the same per-swing permission on all arms after release.
            self.next_liftoff=max(self.next_liftoff or t,t+.002)
        return super()._update_schedule(t,*args)

    def _forecast_events(self,t,end_time,mq,mission):
        if not self.forecasting_hold:return super()._forecast_events(t,end_time,mq,mission)
        due=self.next_liftoff
        try:
            if self.w62_mode is None:self.next_liftoff=None
            events=super()._forecast_events(t,end_time,mq,mission)
        finally:self.next_liftoff=due
        # Preserve the first already-bound swing and its exact touchdown.
        if self.w62_mode in (0,2):
            for leg,items in enumerate(events):
                accepted=[]
                seen=False
                for begin,end,swing in items:
                    if "rise" in swing and swing is not self.swing[leg]:
                        if leg not in self.next_pair or seen:continue
                        seen=True
                    accepted.append((begin,end,swing))
                events[leg]=accepted
        return events

    def replan(self,t,data,mq,mission):
        self.forecasting_hold=self.r2_blocked and self.r2_method=="hold_horizon"
        try:
            super().replan(t,data,mq,mission)
            if self.p04_replan:self.w59_joint.latest_plan=self.latest_plan
            require(np.array_equal(self.last_plan["contact"][0],
                    self.measured & (self.event_mode!="swing")),"first contact changed")
        finally:self.forecasting_hold=False

def design(i):
    require(0<=i<8,"P3 index")
    spec=p.design(i)
    spec.update(group="P3",protocol="P04-dev-P3",specimen=804500+i,seed=804600+i,
        route="forward",medium="all_patch",entry="in_swing",load_kg=.35,
        load_side=1 if i//2%2==0 else -1,bias_rad=.003 if i%2==0 else -.003,
        yaw_sign=1 if i<4 else -1,after_ticks=3750,
        arms=("guard","hold_horizon","speed_cap_rebalance"),
        cards=dict(xy_only_keep_yaw=500,xy_and_yaw_brake=500),
        autonomy="per-swing B0 commitment required after release",
        target_abs_yaw_deg=90.,turn_tolerance_deg=10.,min_progress_m=.40)
    return spec

def setup(path,spec,control):
    w=p.build(path,spec,control)
    if w.stop:return w
    c=w.ctl
    mission=w.mission
    native=mission.update
    yaw_goal=spec["yaw_sign"]*np.pi/2
    def step(t,dt,pos,velocity,ori,omega,standing):
        prior=mission.v[:2].copy()
        xy=mission.body_target[:2].copy()
        old=mission.w[2]
        goal,heading=native(t,dt,pos,velocity,ori,omega,standing)
        if not c.turn_started and pos[0]>=1.04:c.turn_started=True
        if c.turn_started:
            turning=np.arctan2(np.sin(yaw_goal-ori[2]),np.cos(yaw_goal-ori[2]))
            rate=.30 if c.speed_cap and not c.r2_blocked else .50
            cmd=0. if c.brake_yaw and c.r2_blocked else np.clip(1.5*turning,-rate,rate)
            mission.w[2]=old+np.clip(cmd-old,-dt,dt)
            speed=.155 if c.speed_cap and not c.r2_blocked else .215
            desired=speed*np.array([np.cos(ori[2]),np.sin(ori[2])])
            mission.v[:2]=prior+np.clip(desired-prior,-.5*dt,.5*dt)
            mission.body_target[:2]=xy+dt*mission.v[:2]
            mission.heading=ori[2]+dt*mission.w[2]
            goal=mission.body_target.copy();heading=mission.heading
        return goal,heading
    mission.update=step
    return w

def select(w,spec):
    rows=[]
    counts=dict(direction=0,mask=0,phase=0)
    c=w.ctl
    sign=spec["yaw_sign"]
    for _ in range(5000):
        data=w.data
        v=data.qvel[:6]
        if c.turn_started and sign*w.mission.w[2]>=.44 and sign*v[5]>=.32 and v[0]>0.:
            if np.mean(np.array(rows[-100:])[:,1])>=.1:
                counts["direction"]+=1
                if w.joint.soft.all():
                    counts["mask"]+=1
                    if p.phase(c)=="in_swing" and 35<=w.ticks-tick(c.last_liftoff)<=55:
                        counts["phase"]+=1
                        break
        rows.append([w.ticks,v[0],*v,*w.mission.v[:2],w.mission.w[2],*w.joint.soft])
        try:w.step(False)
        except Exception as exc:p.f.stop_reason(w,exc)
        if w.stop:break
    return rows,counts

def configure(w,spec,card,arm,tr,a,b):
    w.ctl.brake_yaw=card=="xy_and_yaw_brake"
    w.ctl.speed_cap=arm=="speed_cap_rebalance"
    return evaluate

def evaluate(w,spec,doc,raw,tr,omega,ctrl,masks,hard):
    d=p.evaluate(w,spec,doc,raw,tr,omega,ctrl,masks,hard)
    for key in ("success","restart","net_progress_m","additional_after_first_m","recovered100_ms",
                "directed_progress_m","end200_mean_v_m_s","strict_brake_eligible"):
        d.pop(key,None)
    d.update(success=False)
    a,b=doc["window"];n=b-a
    if len(tr)<n:return d
    turn=spec["yaw_sign"]*np.unwrap(tr[:,8])
    v=np.sum(tr[:,6:8]*np.column_stack([np.cos(tr[:,8]),np.sin(tr[:,8])]),axis=1)
    still=np.linalg.norm(tr[n-101:n,6:8],axis=1)<=.05
    braking=doc["duration"]=="xy_and_yaw_brake"
    d.update(xy_still200=bool(still.all()),yaw_braking=braking,
        yaw_hold_delta_deg=np.degrees(turn[n-1]-turn[0]),entry_yaw_rad_s=omega[0,2],
        last200_yaw_mean_rad_s=omega[n-101:n,2].mean())
    if len(tr)<=n:return d
    markers=d["post_release_pair_events"]
    loaded=max((e["confirmed_load_ms"] or 1e8 for e in markers),default=1e8)
    settled=(abs(np.degrees(turn[n:])-90.)<=10.) & (abs(omega[n:,2])<=.20)
    turn_ix=continuous(settled,101)
    d["turn_settled_ms"]=None if turn_ix is None else 2*turn_ix
    d["terminal_yaw_deg"]=np.degrees(turn[-1])
    with np.load(w.out/"signals.npz") as z:
        d["max_abs_roll_pitch_deg"]=np.degrees(np.max(abs(z["rpy"][:,:2])))
    for key,h in (("fixed4",2000),("full",spec["after_ticks"])):
        covered=len(raw)>=10*(n+h)
        done=min(n+h,len(tr))
        progress=float(sum(v[n:done])*.002)
        reached=bool(d["pair_ok"] and loaded<=2*h and covered)
        recovery=continuous((v[n:done]>=.05)&(2*np.arange(done-n)>=loaded),51)
        d[key]=dict(covered=covered,observed_ticks=done-n,travel_body_forward_m=progress,
            two_loads_observed=reached,yaw_deg=np.degrees(turn[done-1]),
            recovered_after_load_ms=None if recovery is None else 2*recovery,
            settled200=bool(covered and settled[h-101:h].all()))
    d["restart"]=bool(d["safety_complete"] and d["post_release_bound"] and d["full"]["two_loads_observed"]
                    and d["full"]["recovered_after_load_ms"] is not None and d["full"]["travel_body_forward_m"]>=.4)
    d["success"]=bool(d["restart"] and d["full"]["settled200"] and d["xy_still200"]
                     and (not braking or d["still200"]))
    return d

if __name__=="__main__":
    p.run(design(int(sys.argv[1])),control=Horizon,setup=setup,select=select,configure=configure)

