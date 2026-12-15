"""P04 diagonal-load feedback on the WBC reference during a blocked, uncommitted hold."""
from pathlib import Path
import hashlib
import numpy as np

MODES = ('learned_transfer','analytic_transfer')
GAIN = .25
CAP_BW = .03
FIELDS = ('tick','i','j','estimate_i','estimate_j','old_i','old_j','raw_delta',
          'lower','upper','delta','new_i','new_j','gradient_i','gradient_j',
          'solved_i','solved_j','measured_i','measured_j')
RULE = dict(gain=GAIN,max_bodyweight_fraction=CAP_BW,
    eligibility='Only blocked, uncommitted, active W59 support diagonal. Require both original measured contacts, '
                'confirmed contact and load-bearing flags, plus a fresh causal estimate. No extra veto.',
    law='Subtract one quarter of the estimated minus requested inter-foot load difference from the first '
        'target and add it to the second. Hold pair sum and tangential requests fixed. Limit by 3% body '
        'weight, native normal caps, existing support preload and the original square friction pyramid.',
    consumer='Applied after native allocation. Native WBC receives changed force tracking targets, including '
             'its published soft-contact inverse when applicable. Original W59 and allocator records '
             'are the pre-feedback references. No solver bounds, schedule, measured forces or actions overwritten.',
    units='Force N. Verify gradient on the two force coordinates and compare mapped input to actual ctrl in rad.')


def ensure(ok,reason):
    if not ok:
        raise ValueError('transfer: '+reason)


def targets(f,pair,prediction,upper,mu,weight,floor):
    """Compute a zero-sum reference correction without changing the input array."""
    i,j = map(int,pair)
    old = f[pair,2]
    lower = np.maximum(floor,np.max(abs(f[pair,:2]),axis=1)/mu)
    limit = np.asarray(upper)[pair]
    ensure(np.isfinite(old).all() and np.isfinite(prediction[pair]).all() and not np.isnan(limit).any(),
           'nonfinite live force or cap')
    raw = GAIN*((old[0]-old[1])-(prediction[i]-prediction[j]))
    low = max(-CAP_BW*weight,lower[0]-old[0],old[1]-limit[1])
    high = min(CAP_BW*weight,limit[0]-old[0],old[1]-lower[1])
    # Never force a new feasible point onto a clipped or unsupported native reference.
    if low>0. or high<0.:
        return f,(raw,low,high,0.)
    delta = min(high,max(low,raw))
    if abs(delta)<=1.e-12:
        return f,(raw,low,high,0.)
    result = f.copy()
    result[i,2] += delta
    result[j,2] -= delta
    if not (np.all(result[pair,2]>=lower) and np.all(result[pair,2]<=limit)):
        # A rounded endpoint cannot relax a bound. Keep the unmodified reference.
        return f,(raw,low,high,0.)
    ensure(abs(result[pair,2].sum()-old.sum())<1.e-10,'pair force sum')
    return result,(raw,low,high,delta)


def setup(w):
    c = w.ctl
    ensure(c.mode in MODES and c.engine is not None and c.feedback_active,'arming')
    ensure(c.cfg['wbc']['force_weight']>0. and c.cfg['force_pyramid_slope']>0.,'zero authority')
    c.transfer_checked = []
    c.transfer_written = []
    c.transfer_pending = None
    c.transfer_counts = dict(holds=0,uncommitted=0,eligible=0,fresh=0,nonzero=0,
                             gradient_verified=0,target_verified=0)


class Transfer:
    def _redistribute(self,forces,mq,active,required=None):
        original,wrench = super()._redistribute(forces,mq,active,required)
        if not getattr(self,'feedback_active',False) or getattr(self,'mode',None) not in MODES:
            return original,wrench
        self.transfer_pending = None
        counts = self.transfer_counts
        if not self.r2_blocked:
            return original,wrench
        counts['holds'] += 1
        if self.w62_mode is not None:
            return original,wrench
        counts['uncommitted'] += 1
        if not self.w59_pair_applicable:
            return original,wrench
        pair = np.array([k for k in range(4) if k not in self.next_pair],int)
        ensure(tuple(pair) in ((0,3),(1,2)) and np.array_equal(self.preference_pair,pair),
               'support/commit mismatch')
        if not (active&self.measured&self.confirmed&self.load_bearing)[pair].all():
            return original,wrench
        counts['eligible'] += 1
        offset = self.start_tick-self.origin
        sample = self.engine.last
        if not (self.ready and self.ready_mask[offset] and sample['fresh'] and
                sample['forecast_tick']==self.start_tick):
            return original,wrench
        lag = sample.get('extra_age',0)
        ensure(lag>=0 and sample['obs_tick']==self.start_tick-1-lag and sample['command_tick']==self.start_tick-2-lag,
               'prediction timestamp')
        counts['fresh'] += 1
        pred = self.outputs['median'][offset].astype(float)
        ensure(np.array_equal(pred,sample['median']),'estimate storage mismatch')
        weight = self.mass*9.81
        floor = self.cfg['contact_events']['load_on_bodyweight_fraction']*weight
        changed,details = targets(original,pair,pred,self.w62_upper,self.cfg['force_pyramid_slope'],
                                  weight,floor)
        delta = details[-1]
        if delta:
            counts['nonzero'] += 1
        self.transfer_pending = dict(tick=self.start_tick,pair=pair,estimated=pred[pair].copy(),
             old=original[pair,2].copy(),new=changed[pair,2].copy(),details=details)
        return changed,wrench

    def _solve(self,P,q,A,lo,hi,kind,t,warm=None):
        pending = getattr(self,'transfer_pending',None)
        if kind=='wbc' and pending is not None:
            ensure(self.start_tick==pending['tick'],'stale WBC')
            gradient = q[self.model.nv:].reshape(4,3)[pending['pair'],2]
            coefficient = -2.*self.cfg['wbc']['force_weight']
            ensure(np.allclose(gradient,coefficient*pending['new'],rtol=0,atol=1.e-11),
                   'WBC did not consume force target')
            if pending['details'][-1]:
                ensure(not np.array_equal(gradient,coefficient*pending['old']),'inactive gradient')
            pending['gradient'] = gradient.copy()
            self.transfer_counts['gradient_verified'] += 1
        return super()._solve(P,q,A,lo,hi,kind,t,warm)

    def record_macro_force(self,row,grf):
        super().record_macro_force(row,grf)
        v = getattr(self,'transfer_pending',None)
        if v is None:
            return
        pair = v['pair']
        ensure(np.array_equal(row['transfer_support_pair'],pair)
               and np.array_equal(row['redistributed_force_target'][pair,2],v['new'])
               and np.array_equal(row['measured_grf'],grf),'logged force target or native measurement changed')
        self.transfer_counts['target_verified'] += 1
        self.transfer_checked.append([v['tick'],*pair,*v['estimated'],*v['old'],*v['details'],
                                      *v['new'],*v['gradient'],*row['force'][pair,2],*grf[pair,2]])
        self.transfer_written.append(row['mapped_u'].copy())
        self.transfer_pending = None


def finish(w):
    c = w.ctl
    rows = np.asarray(c.transfer_checked,dtype=float).reshape(-1,len(FIELDS))
    written = np.asarray(c.transfer_written,dtype=float).reshape(-1,12)
    ticks = rows[:,0].astype(int)
    with np.load(w.out/'signals.npz') as s:
        applied = s['applied_ctrl']
    rel = ticks-c.origin
    ensure((rel>=0).all() and len(np.unique(ticks))==len(rows),'duplicate/negative tick')
    audit = rel<len(applied)
    ensure(np.array_equal(written[audit],applied[rel[audit]]),'mapped command differs from application')
    if not w.stop:
        ensure(audit.all() and c.transfer_counts['fresh']==len(rows),'successful branch missing readback')
    path = Path(w.out)/'transfer.npz'
    with path.open('xb') as stream:
        np.savez_compressed(stream,rows=rows,fields=' '.join(FIELDS),mapped=written,applied_mask=audit)
    delta = np.abs(rows[:,FIELDS.index('delta')])
    active = delta>0
    return dict(mode=c.mode,rule=RULE,counts=c.transfer_counts,ticks=len(rows),
                nonzero_verified=int(active.sum()),mapped_verified=int(audit.sum()),
                nonzero_applied=int((active&audit).sum()),first_nonzero=int(ticks[active][0]) if active.any() else None,
                median_abs_delta_N=float(np.median(delta)) if len(delta) else None,
                max_abs_delta_N=float(delta.max(initial=0.)),source_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                artifact_sha=hashlib.sha256(path.read_bytes()).hexdigest())
