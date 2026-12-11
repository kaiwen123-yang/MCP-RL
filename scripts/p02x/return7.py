"""Closed-loop, same-episode FR preparation and RR return with a frozen common clock."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import os
import subprocess
import sys

import numpy as np

from .design import PAIRS
from .field import measure, registered_samples
from .footprints import original
from .ladder import sha
from .margin import floor_fraction
from .onset import first_contact
from .resident import DATA, FLAGS, PLAN, head, put, read
from .step_repair import STABLE, V1, support
from .storage import check

SPEC=read(PLAN/'return7-repair.json')

def yaw_frame(rotation):
    axis=rotation[:2,0]
    u=axis/np.linalg.norm(axis)
    return np.array([u,[-u[1],u[0]]])

def episode(label,history,pair,root,guard=False):
    from w62.motion.b0 import FootprintB0,RADIUS,TRANSFER
    from w62.motion.world import MotionWorld,PROTOCOL,run_support
    from w63.cd_projection import CurrentChartProjection
    from w63.reorient_oracle_physics import integration,digest_array
    from w63.next.execution_gate import hard_rows
    from w63.ab_native import overlap,runs
    cfg=read(PROTOCOL)
    cfg.update(support_s=6.2,query_s=24.,query_turn_s=11.,far_progress_min_m=.70,home_radius_m=.12)
    mat,seed=map(int,pair.split('-'))
    rng=np.random.default_rng(seed); entry=cfg['development_cases']['A']
    entry['vy']+=float(rng.uniform(-.01,.01));entry['yaw_rad']+=float(rng.uniform(-.008,.008))
    src=original(pair,history)/'result.json';ref=read(src)['registered_target']
    mark=np.array(ref['xy']);rect=np.array(ref['rectangles'])
    clock=SPEC['clocks'][pair];stamp=clock['common_s'];turn=SPEC['route']['turn_s']
    check(sha(STABLE/clock['calibration_source'])==clock['swing_sha256'],'changed return-clock reference')
    cal=V1/'L4_inverse.json'
    check(sha(cal)==read(V1/'state.json')['tasks']['L4_inverse']['sha256'],'changed inverse model')
    fit=read(cal)['fits'][pair]
    bias=np.array(fit['bias'][:2]);goal=mark-bias;lead=fit['bias'][2]
    box=max(fit['uncertainty'][:2])+.215*fit['uncertainty'][2]
    width=SPEC['widths'][label]
    with (root/'episode.issued').open('x') as f:
        json.dump(dict(pair=pair,history=history,width_m=width,mark=mark.tolist(),rect=rect.tolist(),planned_s=stamp,
            clock_reference=clock,original_sha256=sha(src),inverse_sha256=sha(cal),**FLAGS),f)
    class ReturnStep(CurrentChartProjection,FootprintB0):
        actual=None
        committed=None
        intend=False
        def w62_decide(self,t,mission,mq,grf,mask):
            cmd=TRANSFER.copy()
            if mission.phase!='return' or self.committed or t>stamp or t<stamp-2.:
                return 0,cmd
            self.intend=False
            if 3 in self.next_pair:
                lag=stamp-lead-.20-t
                if .05-.030<=lag<=.09+.030:
                    cmd[3]=np.clip(round(lag/.002)*.002,.05,.09)
                    self.intend=True
                    return 0,cmd
                if .12<lag<=.19 and mask[1]:
                    cmd[3]=np.clip(round((lag-.07)/.002)*.002,.05,.10)
                    return 1,cmd
            # Correct phase before the last diagonal using only past flights.
            lifts=[s['time_s'] for s in self.applied_trajectories if s['leg']==3]
            if len(lifts)>=4:
                cycle=np.median(np.diff(lifts[-4:]))
                m=max(1,round((stamp-lead-.20-lifts[-1])/cycle))
                drift=stamp-lead-.20-(lifts[-1]+m*cycle)
                cmd[3]=np.clip(round((.07+drift/(2*m))/.002)*.002,.05,.09)
            return 0,cmd
        def _start_swing(self,t,leg,*args):
            self.actual=(t,leg)
            super()._start_swing(t,leg,*args)
            self.actual=None
        def _foot_shift(self,t,leg,nominal,mq):
            frame=yaw_frame(mq['R']);shift=np.zeros(3)
            if leg==1 and 5.15<t<5.90:
                desired=frame@(mark-nominal[:2])
                local=np.clip(desired,-RADIUS[:2],RADIUS[:2]) if history=='loaded' else np.array(
                    [RADIUS[0] if desired[0]<=0 else -RADIUS[0],0.])
                shift[:2]=frame.T@local
                return shift,0.,False
            if t<cfg['support_s'] or t>stamp+.4 or np.linalg.norm(nominal[:2]-mark)>.12:
                return shift,0.,False
            seeking=(self.intend and self.committed is None and leg==3 and t>turn
                     and abs(t+.20+lead-stamp)<=.030000001)
            if seeking:
                requested=frame@(goal-nominal[:2])
                offset=frame.T@np.clip(requested,-RADIUS[:2],RADIUS[:2])
                pred=nominal[:2]+offset+bias
                upper=float(np.linalg.norm(pred-mark)+np.sqrt(2.)*box)
                legal=upper<=.010 and floor_fraction(pred,rect,box)>=.20
                if self.actual==(t,leg):
                    self.attempts.append(dict(lift_s=t,predicted_error_mm=upper*1000,legal=bool(legal)))
                    if legal:
                        self.committed=dict(lift_s=t,planned_s=stamp,local_m=(frame@offset).tolist(),upper_mm=1000*upper)
                if legal:
                    shift[:2]=offset
                    return shift,0.,False
            # Protect an earlier FR write and the fresh matched world patch
            # through all intervening swings, including other RR landings.
            if overlap(nominal[None,:2],rect)[0]>=.0002:
                alternatives=np.array([[0.,0.]]+[[x,y] for x in (-RADIUS[0],0.,RADIUS[0])
                                                   for y in (-RADIUS[1],0.,RADIUS[1])])
                worlds=nominal[:2]+alternatives@frame
                area=overlap(worlds,rect)
                order=np.lexsort((np.linalg.norm(alternatives,axis=1),area))
                shift[:2]=worlds[order[0]]-nominal[:2]
            return shift,0.,False
    class StripPair(ReturnStep):
        def _foot_shift(self,t,leg,nominal,mq):
            offset,apex,guided=super()._foot_shift(t,leg,nominal,mq)
            # The other member of a committed diagonal has its own pad.
            # Project its touchdown inside the strip using the original
            # yaw-local action box, accounting for the entire sole width.
            half=.5*np.sqrt(.001)
            if t<turn or (leg==3 and abs(t+.20+lead-stamp)<=.030000001):
                return offset,apex,guided
            if not .8-half<=nominal[0]+offset[0]<=2.2+half:
                return offset,apex,guided
            edge=width/2-half-box
            y=nominal[1]+offset[1]
            if abs(y)<=edge:return offset,apex,guided
            frame=yaw_frame(mq['R'])
            local=frame@offset[:2]
            normal=np.sign(y)*frame[:,1]
            # Closest point in a 2D box intersected with a half-plane.
            # Beyond reach, use the inward-most legal endpoint and record
            # the remaining distance; the native outside test stays strict.
            inward=np.where(normal>0,-RADIUS[:2],RADIUS[:2])
            if abs(y)-edge>=np.dot(normal,local-inward):
                corrected=inward
            else:
                lo,hi=0.,max((abs(local[i]-inward[i])/abs(normal[i]) for i in range(2) if abs(normal[i])>1e-12),default=0.)
                for _ in range(34):
                    mid=.5*(lo+hi)
                    trial=np.clip(local-mid*normal,-RADIUS[:2],RADIUS[:2])
                    if np.dot(normal,local-trial)<abs(y)-edge:lo=mid
                    else:hi=mid
                corrected=np.clip(local-hi*normal,-RADIUS[:2],RADIUS[:2])
            offset[:2]=frame.T@corrected
            if self.actual==(t,leg):
                self.strip_commands.append(dict(leg=leg,lift_s=t,nominal_y_m=float(nominal[1]),
                    original_y_m=float(y),commanded_y_m=float(nominal[1]+offset[1]),local_m=corrected.tolist()))
            return offset,apex,guided
    w=MotionWorld(root/'prefix','A',mat,cfg,((StripPair if guard else ReturnStep),))
    w.ctl.strip_commands=[]
    g=w.joint.ground
    g.interior=lambda xy:.8+g.half<=xy[0]<=2.2-g.half and abs(xy[1])<=width/2-g.half
    w.ctl.w62_target_xy=None; w.ctl.attempts=[]
    run_support(w)
    if w.stop:
        put(root/'result.json',dict(reason=w.stop,eligible=False,physical_event=False,physics_steps=w.joint.physics_steps,
            failed_primary_mm=32.,returned=False));return
    pre=support(root/'prefix',rect,history,'TM02')
    pre.update(integration_sha256=digest_array(integration(w)),hard=hard_rows(root/'prefix',w.model))
    put(root/'prefix.json',pre)
    dest=root/'query';w.branch_outputs(dest)
    old=w.mission.update;steering=[]
    def servo(t,dt,pos,velocity,ori,omega,standing):
        previous=w.mission.v.copy()
        body,yaw=old(t,dt,pos,velocity,ori,omega,standing)
        if w.mission.phase!='return' or t>stamp+.20 or w.ctl.committed:
            return body,yaw
        hip=(w.data.xmat[w.base].reshape(3,3)@w.ctl.nominal_feet_body[3])[:2]
        cap=min(.215,float(w.mission.task['command_speed_m_s']))
        # Target the unshifted RR nominal on the already registered return
        # flight. Distribute correction over remaining travel and swing lead.
        remaining=max(0.,stamp-t-.20-lead)
        want=(goal-pos[:2]-hip-.04*velocity[:2])/(remaining+.31)
        want[1]=np.clip(want[1],-min(.12,cap),min(.12,cap))
        want[0]=np.clip(want[0],-np.sqrt(max(0.,cap*cap-want[1]**2)),0.)
        diff=want-previous[:2]
        cmd=previous[:2]+diff*min(1.,.5*dt/max(1.e-12,max(abs(diff))))
        w.mission.body_target[:2]+=dt*(cmd-w.mission.v[:2])
        w.mission.v[:2]=cmd
        steering.append([t,*cmd,cap,max(abs(cmd-previous[:2]))/dt])
        return w.mission.body_target.copy(),yaw
    w.mission.update=servo
    w.advance(round(SPEC['route']['end_s']*500)); w.save_trajectory()
    if guard:put(dest/'pair-placement.json',dict(commands=w.ctl.strip_commands,commit=w.ctl.committed,proposals=w.ctl.attempts))
    arr=np.asarray(steering).reshape(-1,5)
    np.savez_compressed(dest/'return-command.npz',t_vx_vy_cap_accel=arr)
    r=measure(w,dest,rect,mark,stamp,'centre',width)
    # Match an actual rising edge to the committed return swing. Count
    # earlier contamination by all four feet from the end of preparation.
    streams=[]
    masks=list(zip(sorted(dest.glob('material-*.npz')),sorted(dest.glob('actuation-*.npz')),strict=True))
    for j,(mf,af) in enumerate(masks):
        with np.load(mf) as m,np.load(af) as a:
            sig=a['signal']; ft,_=registered_samples(m['foot'],sig,j==len(masks)-1 and bool(w.stop))
            streams.append((np.rint(ft[:,1]*5000)*.0002,ft[:,6:18].reshape(-1,4,3),sig[:,25:37].reshape(-1,4,3),ft[:,2:6].astype(bool)))
    commit=w.ctl.committed;reasons=[]
    edge=None;span=0;prior=[];off_strip=[0]*4;common_n=0;err_mm=err_ms=None
    if not pre['verified']:reasons.append('history_not_prepared')
    if not commit:reasons.append('no_legal_return_flight')
    if streams:
        t,x,f,soft=[np.concatenate(v) for v in zip(*streams)]
        end=float(t[-1]+.0002)
        if commit:
            end=min([s['time_s'] for s in w.ctl.applied_trajectories if s['leg']==3 and s['time_s']>commit['lift_s']+1.e-7]+[end])
            edge=first_contact(t,f[:,3,2],commit['lift_s']+.10,end)
        common_n=int(np.sum((np.rint(t*5000)>=round(stamp*5000))&(np.rint(t*5000)<round(stamp*5000)+2000)))
        loaded=f[:,:,2]>=1.;ov=np.stack([overlap(x[:,i,:2],rect)/.001 for i in range(4)],axis=1)
        held=[]
        if edge is not None:
            valid=(t>=t[edge])&(t<end)&loaded[:,3]&soft[:,3]&(ov[:,3]>=.2)
            held=[(a,b) for a,b in runs(valid) if b-a>=201]
            span=int(max([b-a for a,b in held],default=0))
            err_ms=float(1000*(t[edge]-stamp));err_mm=float(1000*np.linalg.norm(x[edge,3,:2]-mark))
        until=float(t[held[0][0]+200]) if held else stamp+.4
        for i in range(4):
            time_mask=t<(t[edge] if i==3 and edge is not None else until)
            active=loaded[:,i].copy()
            if i==1 and active[0] and history=='loaded':
                release=np.flatnonzero(~active)
                active[:int(release[0]) if len(release) else len(t)]=False
            contaminated=np.flatnonzero(time_mask&active&soft[:,i]&(ov[:,i]>=.20))
            if len(contaminated):prior.append(dict(leg=i,at_s=float(t[contaminated[0]])))
            interior_x=(x[:,i,0]>=.8+g.half)&(x[:,i,0]<=2.2-g.half)
            off_strip[i]=int(np.sum(interior_x&loaded[:,i]&(abs(x[:,i,1])>width/2-g.half)))
    if prior:reasons.append('intervening_foot')
    if edge is None or span<201:reasons.append('missing_sustained_return')
    if err_ms is None or abs(err_ms)>30 or err_mm>10:reasons.append('landing_error')
    if not r.get('clocks',{}).get('common') or common_n!=2000:reasons.append('incomplete_common_window')
    if not r.get('passed'):reasons.append(r['reason'])
    if pre['hard']['bad_ticks'] or not r.get('hard') or r['hard']['bad_ticks']:reasons.append('hard_limit')
    if len(arr) and (np.linalg.norm(arr[:,1:3],axis=1).max()>.2150001 or abs(arr[:,2]).max()>.120001 or arr[:,4].max()>.500001):
        reasons.append('command_limit')
    tr=np.asarray(w.trace);home=float(np.linalg.norm(w.data.qpos[:2]-w.mission.home))
    stable=len(tr)>=50 and np.linalg.norm(tr[-50:,20:23],axis=1).max()<.1 and np.linalg.norm(tr[-50:,23:26],axis=1).max()<.35
    returned=bool(not w.stop and home<=.12 and r.get('progress_m',0)>=.70 and stable and float(w.data.time)>=30.1998)
    event=not reasons
    if not returned:reasons.append('incomplete_round_trip')
    if sum(off_strip):reasons.append('loaded_outside_strip')
    eligible=not reasons
    r.update(physical_event=event,eligible=eligible,returned=returned,home_error_m=home,final_stable=bool(stable),
        reasons=reasons,reason=reasons[0] if reasons else 'qualified',common_samples=common_n,
        protected_patch_interference=prior,committed=commit,proposals=w.ctl.attempts,return_swing_samples=span,
        native_return_clock_ms=err_ms,native_return_error_mm=err_mm,off_strip_by_leg=off_strip,
        failed_primary_mm=None if eligible else 32.,physics_steps=w.joint.physics_steps,source=head(),**FLAGS)
    put(root/'result.json',r)

def group(label,history,guard=False):
    prefix='L4S_' if guard else 'L5U_'
    folder=DATA/'artifacts'/(prefix+label+'_'+history);folder.mkdir(parents=True,exist_ok=False)
    def one(pair):
        root=folder/pair;root.mkdir()
        with (root/'process.log').open('xb') as f:
            return subprocess.call([sys.executable,'-B','-m','p02x.return7','one',label,history,pair,str(root)]+(['guard'] if guard else []),stdout=f,stderr=f)
    with ThreadPoolExecutor(4) as workers:codes=list(workers.map(one,PAIRS))
    rows=[read(f) for f in sorted(folder.glob('*/result.json'))]
    return dict(ok=True,passed=len(rows)==len(PAIRS) and all(r['eligible'] for r in rows),
        denominator=len(PAIRS),issued=len(list(folder.glob('*/*.issued'))),closed=len(rows),exit_codes=codes,
        physical_events=sum(r['physical_event'] for r in rows),eligible=sum(r['eligible'] for r in rows),
        round_trips=sum(r['returned'] for r in rows),physics_steps=sum(r['physics_steps'] for r in rows),
        reasons=dict(Counter(r['reason'] for r in rows)),scope=SPEC['scope'],**FLAGS)
if __name__=='__main__':
    if sys.argv[1]=='one':episode(*sys.argv[2:5],Path(sys.argv[5]),guard=sys.argv[6:]==['guard'])
    elif sys.argv[1]=='pair':print(json.dumps(group(*sys.argv[2:],guard=True),allow_nan=False))
    else:print(json.dumps(group(*sys.argv[1:]),allow_nan=False))
