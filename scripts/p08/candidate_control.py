"""Frozen P08 handover alternatives. Only soft objectives can change."""
from functools import partial
import json
import numpy as np

from p04.closed_audit import native
from p04.closed_mpc import immutable
from p04.native_review import check, packet, sha
from p06j import control
from p06j.impact import landing
from .candidate_math import MENU, correction, gradient


class Candidate(landing.Landing):
    def _update_schedule(self,t,data,mq,mission,soft,info,observed,grf):
        active = super()._update_schedule(t,data,mq,mission,soft,info,observed,grf)
        if self.feedback_active:
            self.p8_frame = (t,active.copy(),observed.copy())
        return active

    def _future_contact_feet(self,t,times,mq,mission):
        contact,feet = super()._future_contact_feet(t,times,mq,mission)
        if self.feedback_active:
            self.p8_path = (t,contact[:-1].copy())
        return contact,feet

    def j6_brake(self,leg,d,*args):
        return d if self.p8_gain==1. else self.p8_gain*d

    def _solve(self,P,q,A,lo,hi,kind,t,warm=None):
        if kind!='mpc' or not self.feedback_active or self.r2_blocked or not self.j6_lifts:
            return super()._solve(P,q,A,lo,hi,kind,t,warm)
        self.p8_replans += 1
        when,scheduled,observed = self.p8_frame
        old = np.flatnonzero(scheduled)
        new = np.flatnonzero(~scheduled)
        if (not self.ready or self.macro_request[2] or len(old)!=2 or
                not (observed & self.confirmed & self.load_bearing)[old].all() or observed[new].any()):
            return super()._solve(P,q,A,lo,hi,kind,t,warm)
        plan_t,contact = self.p8_path
        check(when==t==plan_t and np.array_equal(contact[0],scheduled),'current contact chart')
        arrivals = np.flatnonzero(contact[:,new].all(axis=1))
        if not len(arrivals):
            return super()._solve(P,q,A,lo,hi,kind,t,warm)
        j = int(arrivals[0])
        if j==0 or not contact[:j+1,old].all() or contact[:j,new].any():
            return super()._solve(P,q,A,lo,hi,kind,t,warm)
        k = self.start_tick-self.origin
        sample = self.engine.last
        check(sample['fresh'] and sample['forecast_tick']==self.start_tick and self.ready_mask[k]
              and sample['obs_tick']<self.start_tick, 'estimator causality')
        estimate = self.outputs['median'][k].copy()
        m = self.cfg['mpc']
        weight = m['force_regularization']+m['force_difference_weight']
        stamp = immutable(P,A,lo,hi)
        g = gradient(q,contact,old,new,j,estimate,weight,self.p8_load,self.p8_share)
        edits = np.flatnonzero(g!=q)
        rec = dict(tick=self.start_tick, observation_tick=sample['obs_tick'], lift=self.j6_lifts,
                   old=old, new=new, arrival_node=j, contacts=contact, estimate=estimate,
                   weight=weight, columns=edits, before=q[edits], after=g[edits],
                   feasible_set_sha256=stamp, solved=False)
        self.p8_log.append(rec)
        solution,stats = super()._solve(P,g if len(edits) else q,A,lo,hi,kind,t,warm)
        check(immutable(P,A,lo,hi)==stamp, 'hard constraint modification')
        forces = solution[12*(len(contact)+1):].reshape(-1,4,3)
        rec.update(solved=True, solver_status=int(stats['status_val']), forces=forces.copy())
        return solution,stats


def configure(w,spec,card,arm,tr,a,b):
    # The harness forks a separate process per branch. This patch lives inside
    # that child only. Unmodified clearance arms use exactly the J6 function.
    c = w.ctl
    onset,c.p8_gain,c.p8_load,c.p8_share = MENU['base' if arm=='twin' else arm]
    c.p8_log = []
    c.p8_replans = 0
    if onset != .014:
        landing.correction = partial(correction,onset=onset)
    control.ARMS[arm] = ('pd9',spec['profile'],True)
    control.configure(w,spec,card,arm,tr,a,b)
    c.impact_mode = (True,True,True)
    c.impact_edits = []
    return evaluate


def evaluate(w,spec,doc,raw,tr,omega,ctrl,soft,hard):
    result = landing.evaluate(w,spec,doc,raw,tr,omega,ctrl,soft,hard)
    records = w.ctl.p8_log
    a,b = doc['window']
    ts,forces = packet(w.out/'w55-f','w62-horizons-*.npz',['time','planned_force'])
    ticks = np.rint(ts*500).astype(int)
    changed = []
    for r in records:
        tick = r['tick']
        check(tick>=b, 'objective edit before release')
        if len(r['columns']):
            changed.append(tick)
        r['written'] = bool(tick-a<len(ctrl))
        if not r['solved']:
            check(not doc['completed'] and not r['written'],'unsolved plan applied')
            continue
        ix = np.flatnonzero(ticks==tick)
        r['published'] = bool(len(ix)==1 and np.array_equal(forces[ix[0]],r['forces']))
        check(r['published'] or (not len(ix) and not r['written'] and not doc['completed']),
              'published force plan discrepancy')
    path = w.out/'candidate-mpc.jsonl'
    with path.open('x') as log:
        for r in records:
            log.write(json.dumps(r,default=native,allow_nan=False,separators=(',',':'))+'\n')
    first_brake = result['impact']['first_tick']
    starts = changed + ([] if first_brake is None else [first_brake])
    result['j7'] = dict(first_tick=min(starts) if starts else None)
    result['candidate'] = dict(first_brake_tick=first_brake,
            first_mpc_edit_tick=changed[0] if changed else None,
            mpc_edits=len(changed), eligible=len(records), post_lift_replans=w.ctl.p8_replans,
            unchanged_ineligible=w.ctl.p8_replans-len(records),
            written_with_edit=sum(bool(len(r['columns'])) and r['written'] for r in records),
            mpc_sha256=sha(path), prewrite_refused=bool(result['prewrite_refusal']))
    return result
