"""B1: use the existing transfer-time bound when RR fore-aft reach would saturate.
The measured FR address and the previous swing never change. No change to WBC.
"""
from pathlib import Path
import json, numpy as np
from w63.next.contact import FootChart,Margin,TargetOptions,TargetPolicy,TRANSFER,RADIUS,QUICK,TARGET,SOLE,overlap,plan_delay
from w63.next.registry import OUT,ROOT,J,read,sha,write,now
from w63.next.contact_replay import rotation,native,requests
from w63.reorient_oracle_physics import Treatment

def basis(R):
    u=np.array(R[:2,0],float);u/=np.linalg.norm(u)
    return np.column_stack((u,[-u[1],u[0]]))

def first_contact_errors():
    values=[];sources=[]
    for p in sorted(J.glob('p2-ac-m*-B/A0C0')):
        t,x,f=native(p,5);c=np.load(p/'trajectory.npz')['control'].astype(float)
        local=[]
        for r in read(p/'b0-swings.json'):
            if r['leg']!=TARGET or r['time_s']<c[0,0]-1.e-6 or r['planned_touchdown_s']>t[-1]/5000-.1:continue
            end=r['planned_touchdown_s']
            ids=np.flatnonzero((t>=round((end-.1)*5000))&(t<round((end+.15)*5000))&(f[:,3]>=1))
            if not len(ids):continue
            i=ids[0];k=round((r['time_s']-c[0,0])/.002)
            if i+201>len(t) or not (f[i:i+201,3]>=1).all():continue
            mat=basis(rotation(c[k]))
            local.append(((x[i:i+201,3,:2]-r['landing'][:2])@mat).mean(0))
        if local:
            values.extend(local)
            sources.append(dict(parent=p.parent.name,n=len(local),median_m=np.median(local,axis=0).tolist()))
    return dict(sources=sources,rows=len(values),signed_median_body_m=np.median(values,axis=0).tolist(),
        scope='P2 fixed B only. First continuous 201 loaded samples after planned RR swing. No A outcome in calibration.')

def screen(target,m,when,pub,v,R,expiry,offset):
    chart=FootChart(target,m);vel=np.asarray(v,float)[:2]
    base=plan_delay(chart,pub,when,v,R,.5,expiry)
    if 'quick_estimate_s' not in base:return dict(eligible=False,reason=base['reason'])
    eta=base['quick_estimate_s']
    delta=eta-m.delay_s-pub['target_time_s']
    nominal=np.asarray(pub['xy'],float)+vel*delta
    F=basis(R);err=F@offset
    need=float((F.T@(chart.center-nominal-err))[0]-RADIUS[0])
    speed=float((F.T@vel)[0])
    if not (0.<need and speed>0 and delta>m.handover_lag_s+.002):
        return dict(eligible=False,reason='No saturated future RR approach requiring a prior transfer')
    # 500 Hz control lattice, with no advance or delay outside the original B0 box.
    ticks=min(round(RADIUS[3]/.002),int(np.ceil(need/speed/.002)))
    proposed=ticks*.002
    witnesses=[]
    for dt in [0.,proposed]:
        a=chart.candidates(nominal+dt*vel,R)
        if a is None or not a['can_hit']:return dict(eligible=False,reason='No reachable paired opportunity')
        hit=a['hit']+err
        frac=float(overlap(hit[None],chart.rect)[0]/SOLE)
        witnesses.append(dict(delay_s=dt,nominal=(nominal+dt*vel).tolist(),predicted_loaded=hit.tolist(),fraction=frac))
    legal=bool(witnesses[1]['fraction']>witnesses[0]['fraction'] and witnesses[1]['fraction']>=.20 and
        eta+proposed+m.tolerance_s<=expiry and proposed<=m.tolerance_s)
    return dict(eligible=legal,reason='prior_transfer_to_reduce_reach_saturation' if legal else 'no_expected_overlap_gain',
        initial_forecast_s=pub['target_time_s'],prior_commit_s=pub['target_time_s']+m.handover_lag_s-.20-TRANSFER[3],
        initial_issued_at=when,expected_load_s=eta+proposed,allowed_error_s=m.tolerance_s,
        requested_extra_s=proposed,witnesses=witnesses,fore_aft_shortfall_m=need)

class TimedOptions(TargetOptions):
    def transfer(self,t,mission,mq,grf,mask):
        mode,act=super().transfer(t,mission,mq,grf,mask)
        action=self.policy.option
        spec=action.plan
        if action.timing_applied is None and self.intent.pick is None and self.intent.outcome is None:
            if TARGET in self.w.ctl.next_pair and abs(t-spec['prior_commit_s'])<=spec['allowed_error_s']:
                act=act.copy();act[3]+=spec['requested_extra_s']
                assert mode==0 and abs(act[3]-TRANSFER[3])<=RADIUS[3]+1e-10
                action.timing_applied=dict(t=float(t),old_s=float(TRANSFER[3]),new_s=float(act[3]),pair=self.w.ctl.next_pair.tolist())
                self.events[-1].update(action=act.tolist(),prior_timing=action.timing_applied)
        return mode,act

class TimedQuick(TargetPolicy):
    def __init__(self,m,off):
        super().__init__(QUICK,m);self.off=off;self.timing_applied=None
    def bind(self,w):
        super().bind(w)
        self.plan=screen(w.registry.public(),self.margin,float(w.data.time),w.ctl.plan_publication[TARGET],
            w.mission.v,w.data.xmat[w.base].reshape(3,3),self.intent.expiry,self.off)
        if not self.plan['eligible']:raise ValueError('Live RR screen rejected the registered prior transfer')
    def finish(self,r):
        super().finish(r)
        r['target_execution'].update(transfer_plan=self.plan,actual_prior_transfer=self.timing_applied)

class TimedTreatment(Treatment):
    options_type=TimedOptions
    def __init__(self,h,ix,area,m,off):
        super().__init__(QUICK,h,ix,area);self.option=TimedQuick(m,off)
    def finish(self,r):
        super().finish(r);self.option.finish(r)

def qualify():
    import mujoco
    from w63.next.execution_gate import hard_rows
    cal=first_contact_errors();real=read(OUT/'r1-contact.json');m=Margin(**real['calibration']['frozen'])
    reg=read(OUT/'r6-registration.json'); gate=read(OUT/'r2-gate.json')
    model=mujoco.MjModel.from_xml_path(str(ROOT.parent/'MCP-RL-w59/outputs/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w59-b3-a-original-e30-a01/model/G1-project-go2.xml'))
    assert real['geometry_regression']['max_error_m']<=1e-12 and reg['B2']['gate_sha256']==sha(OUT/'r2-gate.json')
    rows={}
    for item in reg['B1']['assignments']:
        if item['option']!='quick_reload':continue
        k=item['parent'];root=J/k;s=read(root/'split.json');base=read(root/'receipt.json')
        assert sha(root/'split.json')==real['parents'][k]['split_sha256']==base['split_sha256']
        orig=[x for x in base['branches'] if x['mode']==0]
        if any(not x['success'] for x in orig):
            rows[k]=dict(eligible=False,reason='Prior first allocation or WBC failure unresolved, no route gate for this parent');continue
        ctx=s['pre_action_public'];t=s['fork_s'];c=np.load(root/'common/trajectory.npz')['control'].astype(float)
        pub=real['parents'][k]['prior_forecast']
        w=screen(ctx['target'],m,t,pub,ctx['v_ref'],rotation(c[-1]),s['registered_fork_s']+11,cal['signed_median_body_m'])
        checks={}
        for b in orig:
            h=b['history'];p=root/(h+'-0');old=read(p/'result.json')
            proof=hard_rows(p,model)
            first=next(a for a in old['events'] if a['event']=='support_commit')
            matched=(w['eligible'] and TARGET in first['pair'] and abs(first['t']-w['prior_commit_s'])<=m.tolerance_s)
            branch=next(z for z in real['branches'] if z['parent']==k and z['decision']==0 and z['history']==h)
            checks[h]=dict(wbc=proof,original_first_commit_s=first['t'],old_success=old['success'],
               actual_original_201=branch['actual_original']['sustained'],old_result_sha256=sha(p/'result.json'),
               matched=bool(matched),passing=bool(matched and not proof['bad_ticks'] and branch['actual_original']['sustained'] and
                 old['success'] and old['terminal_stability_100ms'] and old['route_returned'] and old['physical_termination'] is None))
        rows[k]=dict(eligible=bool(w['eligible'] and all(z['passing'] for z in checks.values())),R1=w,R2=checks,
          prior_sha256=sha(root/'receipt.json'),fork=s['fork_s'],source_sha256=s['parent_support_sha256'])
        print(now(),k,rows[k]['eligible'],w.get('requested_extra_s'),[x['wbc']['bad_ticks'] for x in checks.values()],flush=True)
    out=dict(schema='W63-B1-bounded-transfer-1',time=now(),frozen_source=sha(Path(__file__)),calibration=cal,
        entry='Use the earliest eligible uncommitted RR transfer before the target, once. Anticipate forward reach saturation with the independent B landing error. Only time within the existing ±20 ms transfer range changes. The same target and original hard rows apply.',
        previous_reg=sha(OUT/'r6-registration.json'),evidence=rows,non_quick='Wait parents have certified hard-infeasible late WBC, 630804 has an unresolved allocation or WBC first failure. Do not issue those cells.',new_physics=0,new_QP=0)
    write(ROOT/'work/auto/b1-gate.json',out)
if __name__=='__main__':qualify()
