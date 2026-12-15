"""A discrete outer MPC step with same-tick native WBC cost feedback."""
import copy
import json
import time
from types import SimpleNamespace
import numpy as np
from p04.closed_audit import native
from p04.closed_mpc import immutable
from p04.native_review import check, packet, sha
from p06j.impact import landing
from p06j.strict import violation
from s1_w54_f_r52_backend import ControllerNumericalFailure
from tm02.s1_contact import StanceReferenceInfeasible
from . import candidates as lib


def preview_copy(c, k):
    """Isolate warm starts, mutable diagnostics, observer inverse caches and files.
    No step, contact update, policy sample, actuator write or solver state install.
    """
    p = copy.copy(c)
    p.timing = copy.deepcopy(c.timing)
    p.record_dir = c.record_dir/'j7-preview'/str(k)
    p.record_dir.mkdir(parents=True,exist_ok=True)
    p.rows, p.impact_edits, p.j6_late_rows = [], [], []
    p.transfer_checked, p.transfer_written = [], []
    p.transfer_counts = c.transfer_counts.copy()
    p.transfer_pending = None
    p.w63_projection_method = None  # CPU-only projection log has no effect on returned x.
    p.w57_new_plan_call = None
    p.w62_feet = [copy.copy(foot) for foot in c.w62_feet]
    for foot in p.w62_feet:
        if foot is not None:
            foot.probes = foot.probes.copy()
    # Do not move the live material call marker during speculative inversions.
    p.current_material_info = dict(c.current_material_info,material_observer=SimpleNamespace(
        time=c.w62_observer.time, mark=lambda *args:None))
    p.preview = True
    return p


def evaluate_body(p, plan, old, new, gain):
    p.last_plan = plan
    p.j7_gain = gain
    u = p.wbc(*p.frame)
    row = p.rows[-1]
    check(np.array_equal(u,row['mapped_u']) and np.array_equal(plan['forces'][0],row['mpc_force']),
          'preview command lineage')
    fail = violation(u,p.model.actuator_ctrlrange)
    box = p.model.actuator_ctrlrange
    margin = np.minimum(u-box[:,0],box[:,1]-u).min()
    forces = row['force']
    err = np.linalg.norm(row['body_acceleration_residual'])
    swing = np.linalg.norm(row['feet_acceleration_residual'][new])
    tracking = np.linalg.norm(forces[old,2]-plan['forces'][0,old,2])
    peak = forces[old,2].max()
    force_box = p.model.actuator_forcerange
    held = row['predicted_hold_torque']
    tau_margin = np.minimum(held-force_box[:,0],force_box[:,1]-held).min()
    # Dimensioned development score in force-equivalent units. Common hard
    # rejection is applied in both arms; only the two-way arm uses this cost.
    feedback = (.65*peak + .30*tracking + .25*p.mass*err + .15*swing
                + 2.*max(0.,.04-margin)/.04 + max(0.,1.-tau_margin))
    stats = p.w62_solver_stats
    return dict(ok=fail is None, refusal=fail, mapped=u, wbc_force=forces,
                wbc_target=row['redistributed_force_target'], body_error=err,
                swing_error=swing, tracking_N=tracking, return_cost=feedback,
                margin_rad=margin, torque_margin_Nm=tau_margin,
                wbc_status=stats['status_val'], wbc_iterations=stats['iterations'],
                max_row_residual=stats['physical_max_row_violation'],
                original_tolerance=stats['original_primal_tolerance'], hard_rows=p.row_count)


class Feedback(landing.Landing):
    preview = False

    def _update_schedule(self,t,data,mq,mission,soft,info,observed,grf):
        active = super()._update_schedule(t,data,mq,mission,soft,info,observed,grf)
        if self.feedback_active:
            self.frame = (t,data,mq,mission,active,observed,grf,soft,info)
        return active

    def _body_reference(self,t,mq,mission):
        x,ref = super()._body_reference(t,mq,mission)
        if self.feedback_active:
            self.j7_ref = ref
        return x,ref

    def _future_contact_feet(self,t,times,mq,mission):
        contacts,feet = super()._future_contact_feet(t,times,mq,mission)
        if self.feedback_active:
            self.j7_path = (t,contacts[:-1],feet,times)
        return contacts,feet

    def j6_brake(self,leg,d,*args):
        return self.j7_gain*d

    def _solve(self,P,q,A,lo,hi,kind,t,warm=None):
        if kind=='wbc' and self.preview:
            self.row_count = len(lo)
            check(self.row_count==190, 'articulated preview hard rows')
        origin = super()._solve(P,q,A,lo,hi,kind,t,warm)
        if kind!='mpc' or not self.feedback_active or self.j7_arm=='base':
            return origin
        self.j7_gain = 1.
        if self.r2_blocked or not self.j6_lifts or not self.ready or self.macro_request[2]:
            return origin
        _,_,_,_,scheduled,observed,*_ = self.frame
        old = np.flatnonzero(scheduled)
        new = np.flatnonzero(~scheduled)
        if len(old)!=2 or not (observed & self.confirmed & self.load_bearing)[old].all() or observed[new].any():
            return origin
        when,contact,feet,times = self.j7_path
        check(when==t==self.frame[0] and np.array_equal(contact[0],scheduled), 'current contact chart')
        arrivals = np.flatnonzero(contact[:,new].all(axis=1))
        if not len(arrivals):
            return origin
        j = int(arrivals[0])
        if j==0 or not contact[:j+1,old].all() or contact[:j,new].any():
            return origin
        start = time.perf_counter_ns()
        stages = lib.scenarios(A,hi,contact,old,new,j)
        check(stages and self.engine.last['forecast_tick']==self.start_tick, 'fresh candidate inputs')
        estimate = self.outputs['median'][self.start_tick-self.origin]
        stamp = immutable(P,A,lo,hi)
        rows,solutions = [], {0:origin}
        n = len(contact)
        for k,g,gain in lib.costs(q,self.cfg,old,new,contact,j,estimate):
            p = preview_copy(self,k)
            r = dict(id=k, ok=False, gain=gain, delta_q=g-q)
            rows.append(r)
            phase = 'mpc'
            try:
                if k:
                    solutions[k] = super(Feedback,p)._solve(P,g,A,lo,hi,'mpc',t,warm)
                z,stats = solutions[k]
                state = z[:12*(n+1)].reshape(n+1,12)
                forces = z[12*(n+1):].reshape(n,4,3)
                r.update(force=forces,state=state,mpc_status=stats['status_val'],iterations=stats['iterations'])
                r.update(lib.predict(z,stages,contact,old,new,j,gain))
                # WBC reads only the constant friction block of the previous
                # assembly. The motion and all force stages are the new solution.
                plan = dict(self.last_plan, time=t,times=times,contact=contact,feet=feet,
                            forces=forces,state=state,reference=self.j7_ref,status=stats)
                phase = 'wbc'
                r.update(evaluate_body(p,plan,old,new,gain))
            except (ControllerNumericalFailure,StanceReferenceInfeasible) as exc:
                r.update(error=type(exc).__name__,detail=str(exc),failed_stage=phase)
        check(immutable(P,A,lo,hi)==stamp, 'MPC feasible set changed')
        one,two,fallback = lib.selection(rows)
        choice = two if self.j7_arm=='two' else one
        self.j7_gain = rows[choice]['gain']
        entry = dict(tick=self.start_tick, lift=self.j6_lifts, old=old,new=new,estimate=estimate,
                     original_q=q, feasible_set=stamp, contact=contact, candidates=rows,
                     one=one,two=two,selected=choice,fallback=fallback,elapsed_ns=time.perf_counter_ns()-start)
        self.j7_pending = entry
        self.j7_records.append(entry)
        return solutions[choice]

    def record_macro_force(self,row,grf):
        super().record_macro_force(row,grf)
        if self.preview or not self.feedback_active or self.j7_pending is None:
            return
        e = self.j7_pending
        r = e['candidates'][e['selected']]
        check(self.start_tick==e['tick'] and np.array_equal(self.last_plan['forces'], r['force']) and
              np.array_equal(self.last_plan['state'],r['state']), 'MPC installation mismatch')
        e.update(installed=True, preview_verified=False,actual_u=row['mapped_u'].copy())
        if e['fallback'] is None:
            check(np.array_equal(r['mapped'],row['mapped_u']) and np.array_equal(r['wbc_force'],row['force']),
                  'live WBC did not reproduce chosen preview')
            e['preview_verified'] = True
        self.j7_pending = None

    def end_tick(self,*args):
        super().end_tick(*args)
        if not self.j7_records or self.j7_records[-1]['tick']!=self.start_tick:
            return
        e = self.j7_records[-1]
        check(np.array_equal(e['actual_u'],args[-2]),'actual write')
        e['applied'] = True
        # Small online receipt. Full plans and rejected candidates are sealed at branch end.
        line = dict(tick=e['tick'],one=e['one'],two=e['two'],selected=e['selected'],
                    fallback=e['fallback'],preview=e['preview_verified'],valid=sum(r['ok'] for r in e['candidates']),
                    overhead_ns=e['elapsed_ns'])
        with (self.record_dir/'j7-actual.jsonl').open('a') as log:
            log.write(json.dumps(line,default=native,allow_nan=False)+'\n')


def configure(w,spec,card,arm,tr,a,b):
    c = w.ctl
    c.j7_gain, c.j7_arm = 1.,arm
    c.j7_records, c.j7_pending = [],None
    landing.ARMS[arm] = (True,True,True)
    landing.configure(w,spec,card,arm,tr,a,b)
    c.engine.memo = None
    c.engine.meta.pop('memo_receipt',None)
    return evaluate


def evaluate(w,spec,doc,raw,tr,omega,ctrl,soft,hard):
    records = w.ctl.j7_records
    file = w.out/'j7-candidates.jsonl'
    with file.open('x') as f:
        for record in records:
            f.write(json.dumps(record,default=native,allow_nan=False,separators=(',',':'))+'\n')
    v = landing.evaluate(w,spec,doc,raw,tr,omega,ctrl,soft,hard)
    ts,force,state = packet(w.out/'w55-f','w62-horizons-*.npz',['time','planned_force','state'])
    a,b = doc['window']
    for e in records:
        k = e['tick']-a
        check(k>=b-a, 'no lookahead to release')
        ix = np.flatnonzero(np.rint(ts*500)==e['tick'])
        r = e['candidates'][e['selected']]
        check(len(ix)==1 and np.array_equal(force[ix[0]],r['force']) and
              np.array_equal(state[ix[0]],r['state']), 'published plan')
        if k<len(ctrl):
            check(e.get('applied') and np.array_equal(ctrl[k],e['actual_u']), 'port receipt')
    v['j7'] = dict(first_tick=records[0]['tick'] if records else None, candidates_sha=sha(file),
                   decisions=len(records), disagreement=sum(e['one']!=e['two'] for e in records),
                   changed=sum(e['selected']!=0 for e in records),
                   fallback=sum(e['fallback'] is not None for e in records),
                   rejected=sum(not r['ok'] for e in records for r in e['candidates']),
                   verified=sum(e.get('preview_verified',False) for e in records),
                   applied=sum(e.get('applied',False) for e in records),
                   cost_ms=[e['elapsed_ns']*1e-6 for e in records])
    return v
