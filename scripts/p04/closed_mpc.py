"""Independent P04 experiment. Bias the native MPC objective, never its admissible set.

Run only on a registered, shadow-verified parent. No transfer mixin or model veto.
"""
from pathlib import Path
import hashlib
import os
import sys

import numpy as np
from p04.closed_transfer import targets, ensure

ARMS = ('mpc_pd9','mpc_student')
LABEL = 'P04-dev-CLmpcR'
RULE = dict(
    scope='Separate direct MPC objective intervention. Native contact gate and WBC allocation unchanged.',
    clock='On a native replan only, inside a blocked hold and only before any live B0 commitment. '
          'No additional refresh or knowledge of the release time. Never write the next liftoff time.',
    action='A causal difference between previous solved WBC pair imbalance and estimated imbalance '
           'defines opposite force preferences. Gain 0.25, at most 3% body weight, clipped using prior '
           'tangential force, support floor and current material caps. Apply only on the first two '
           'adjacent 25 ms stages while both contacts are scheduled, conditional on their forecast caps.',
    objective='For each eligible stage, subtract 2 R delta from the first vertical force gradient and '
              'add 2 R delta to the second, using the original force regularizer R. All state and force '
              'difference costs, P, A, row bounds, solver settings and acceptance remain unchanged.',
    evidence='Published force and actual application are compared against an independently executed '
             'native sibling from the same verified prefix. Changes are outcomes, not success criteria.')


def immutable(P,A,lo,hi):
    h = hashlib.sha256()
    for arr in (P.indptr,P.indices,P.data,A.indptr,A.indices,A.data,lo,hi):
        h.update(np.ascontiguousarray(arr).tobytes())
    return h.hexdigest()


def shift(q,lo,hi,contact,pair,prior,estimate,current_cap,mu,weight,floor,R):
    """Hold reference from the previous WBC. Never consume a future plan solution."""
    n = len(contact)
    ensure(n>=2 and len(q)==12*(2*n+1) and len(lo)==len(hi)==12+40*n and R>0,'MPC layout')
    offset = 12*(n+1)
    adjusted = q.copy()
    delta = np.zeros(2)
    columns = np.zeros((2,2),int)
    valid = True
    for k in range(2):
        col = offset+k*12+pair*3+2
        columns[k] = col
        bound_rows = 12+40*k+28+pair*3+2
        valid = valid and bool(contact[k,pair].all())
        if not valid:
            continue
        ensure((lo[bound_rows]==0.).all() and (hi[bound_rows]>=0.).all(),'force bound layout')
        caps = np.asarray(current_cap).copy()
        caps[pair] = np.minimum(caps[pair],hi[bound_rows])
        _,detail = targets(prior,pair,estimate,caps,mu,weight,floor)
        delta[k] = detail[-1]
        if not delta[k]:
            valid = False
            continue
        adjusted[col] += np.array([-2.*R*delta[k],2.*R*delta[k]])
    changed = np.flatnonzero(q!=adjusted)
    ensure(np.array_equal(changed,np.sort(columns[delta!=0.].ravel())),'gradient locality')
    return adjusted,delta,columns


class MPCBias:
    def _future_contact_feet(self,t,times,mq,mission):
        contact,feet = super()._future_contact_feet(t,times,mq,mission)
        if getattr(self,'direct_mpc_enabled',False):
            self.direct_schedule = t,contact[:-1].copy()
        return contact,feet

    def _solve(self,P,q,A,lo,hi,kind,t,warm=None):
        if kind!='mpc' or not getattr(self,'direct_mpc_enabled',False):
            return super()._solve(P,q,A,lo,hi,kind,t,warm)
        self.direct_counts['replans'] += 1
        if not self.r2_blocked or self.w62_mode is not None:
            return super()._solve(P,q,A,lo,hi,kind,t,warm)
        self.direct_counts['blocked_uncommitted'] += 1
        when,contact = self.direct_schedule
        ensure(when==t and len(contact)==self.cfg['mpc']['intervals'] and not self.macro_request[2],
               'stale forecast or concurrent W59 request')
        if not self._pair_can_bear(self.measured&contact[0]):
            return super()._solve(P,q,A,lo,hi,kind,t,warm)
        pair = np.array([i for i in range(4) if i not in self.next_pair],int)
        ensure(tuple(pair) in ((0,3),(1,2)) and np.array_equal(pair,self.preference_pair),'actual pair')
        self.direct_counts['eligible'] += 1
        sample = self.engine.last
        if not (self.ready and sample['fresh'] and sample['forecast_tick']==self.start_tick):
            return super()._solve(P,q,A,lo,hi,kind,t,warm)
        ensure(sample['obs_tick']==self.start_tick-1 and sample['command_tick']==self.start_tick-2,
               'forecast clock')
        j = self.start_tick-self.origin
        pred = self.outputs['median'][j].astype(float)
        ensure(self.ready_mask[j] and np.array_equal(pred,sample['median']),'prediction readout')
        last = self.last_force.copy()
        bw = self.mass*9.81
        R = self.cfg['mpc']['force_regularization']
        baseline = immutable(P,A,lo,hi)
        modified,delta,columns = shift(q,lo,hi,contact,pair,last,pred,self.w62_upper,
                self.cfg['force_pyramid_slope'],bw,bw*self.cfg['contact_events']['load_on_bodyweight_fraction'],R)
        self.direct_counts['fresh'] += 1
        self.direct_counts['changed'] += int(np.any(delta))
        self.direct_rows.append(dict(tick=self.start_tick,when=t,pair=pair,measured=self.measured.copy(),
                predicted=pred,previous_wbc=last,contact=contact[:2],delta=delta,columns=columns,
                original_q=q.copy(),applied_q=modified.copy(),immutable=baseline,
                force_regularization=R,published=np.full((2,4,3),np.nan),solver_status=-1))
        solution,stats = super()._solve(P,modified,A,lo,hi,kind,t,warm)
        ensure(baseline==immutable(P,A,lo,hi),'MPC feasible set changed')
        forces = solution[12*(len(contact)+1):].reshape(-1,4,3)
        self.direct_rows[-1].update(published=forces[:2].copy(),solver_status=int(stats['status_val']))
        return solution,stats


def configure(w,spec,card,arm,tr,a,b):
    from p04 import closed_native as native
    ensure(arm in ARMS,'MPC branch')
    method = 'pd9' if arm==ARMS[0] else 'student'
    native.configure(w,dict(spec,method=method),card,arm,tr,a,b)
    c = w.ctl
    ensure(c.feedback_active and c.engine is not None,'prediction missing')
    c.direct_rows = []
    c.direct_counts = dict(replans=0,blocked_uncommitted=0,eligible=0,fresh=0,changed=0)
    c.direct_mpc_enabled = True
    return evaluate


def evaluate(w,spec,doc,raw,tr,omega,ctrl,soft,hard):
    from p04 import closed_native as native
    result = native.evaluate(w,spec,doc,raw,tr,omega,ctrl,soft,hard)
    c = w.ctl
    ensure(result['vetoed']==0,'MPC arm changed the authorization gate')
    if c.mode=='mpc_pd9':
        for row in result['observed_window'].values():
            row['q10'] = None
    details = c.direct_rows
    path = w.out/'direct_mpc.npz'
    arrays = {key:np.asarray([r[key] for r in details]) for key in details[0]} if details else {}
    with path.open('xb') as stream:
        np.savez_compressed(stream,**arrays)
    first = next((r['tick'] for r in details if np.any(r['delta'])),None)
    if details:
        time,force = native.packet(w.out/'w55-f','w62-horizons-*.npz',['time','planned_force'])
        released = doc['window'][1]
        for r in details:
            ensure(r['tick']<released,'altered outside hold')
            if r['solver_status']<0:
                ensure(not doc['completed'],'no solver result')
                continue
            ix = np.flatnonzero(time==r['when'])
            ensure(len(ix)==1 and np.array_equal(force[ix[0],:2],r['published']),'published plan mismatch')
    result['direct_mpc'] = dict(rule=RULE,counts=c.direct_counts,first_nonzero=first,
           sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    return result


def verify(status,path,arm,card,row):
    from p04 import closed_native as native
    if not row.get('completed') or not row.get('hard') or row['hard']['bad_ticks'] or row['input_margin_rad']<0:
        return 'incomplete_or_constraint_failure'
    if row.get('hold_violation') or row['vetoed']:
        return 'authorization_failure'
    start = row['direct_mpc']['first_nonzero']
    cut = row['ticks'] if start is None else start-row['window'][0]
    ensure(0<=cut<=row['ticks'],'MPC action clock')
    old = Path(status['spec']['reference'])/(card+'-native')
    new = path/(card+'-'+arm)
    check = native.compare(old,new,cut)
    if start is not None:
        panels = []
        for folder in (old,new):
            t,force = native.packet(folder/'w55-f','w62-horizons-*.npz',['time','planned_force'])
            k = np.flatnonzero(np.rint(t*500)==start)
            ensure(len(k)==1,'matching replan')
            panels.append(force[k[0]])
        check['first_plan_max_delta_N'] = float(abs(panels[1]-panels[0]).max())
        with np.load(old/'signals.npz') as a,np.load(new/'signals.npz') as b:
            check['first_ctrl_max_delta_rad'] = float(abs(a['applied_ctrl'][cut]-b['applied_ctrl'][cut]).max())
            ensure(np.array_equal(a['measured'][cut],b['measured'][cut]),'different initial force')
    status['checks'][card+'-'+arm] = check
    if not check['passed']:
        return 'prefix_mismatch'


def main():
    from p04 import closed_native as native
    from p04 import native_p1 as p
    ensure(os.environ.get('W61_SLOTS') and os.environ.get('CODEX_HOOK')=='0','lease')
    native.torch.set_num_threads(1)
    i = int(sys.argv[1])
    spec = native.design('transfer',i,'student')
    spec.update(group='CLmpcR',protocol=LABEL,arms=ARMS,veto_rule='none',direct_mpc=RULE)
    class Direct(MPCBias,native.Closed):
        pass
    dest = p.OUT/f'{LABEL}-{i:02d}'
    dest.mkdir(parents=True,exist_ok=False)
    row = p.execute(spec,dest,control=Direct,configure=configure,select=native.select,verify=verify)
    row['unissued'] = row['planned']-len(row['rows'])
    p.save(dest/'status.json',row)
    p.save(dest/'result.json',row)


if __name__=='__main__':
    main()
