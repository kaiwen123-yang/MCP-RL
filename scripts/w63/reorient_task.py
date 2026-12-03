"""Prospective W63 route, observable material features and fixed option policies (development only)."""
from dataclasses import dataclass
import numpy as np

from w62.material.belief import THICKNESS, SCALE, patch
from w62.material.revisit_data import soft_mask
from w63.ab_material import CausalMaterialBelief
from w63.ab_physics import attach_provider
from w63.ef_policy import obs as public_observation

NAMES = ('quick_reload', 'protect', 'wait', 'detour')
PROBE_FORCE_N = 100.
FEATURES = ('depth_at_100N_m', 'residual_m', 'tangent_N_m', 'indentation_work_J',
            'uncertainty_N', 'uncertainty_observed', 'in_force_domain')
FEATURE_SCALES = np.array([.001, .001, 1e6, .05, 100., 1., 1.])


class FirstCommitted:
    """Hold the predeclared option until the actual gait handover commits it once."""
    def __init__(self, mode, wait_s=.5):
        self.mode = int(mode)
        self.wait_s = float(wait_s)

    def bind(self, w):
        self.runner = w.ctl.w63_runner
        self.first_index = len(self.runner.events)

    def __call__(self, c):
        committed = any(e['event'] == 'support_commit' for e in self.runner.events[self.first_index:])
        mode = 0 if committed else self.mode
        if not c['mask'][mode]:
            raise ValueError(f'Registered option {NAMES[mode]} unavailable at {c["t"]}')
        return mode, self.wait_s if mode == 2 else .05, [0., 0.]


def fixed_option(mode):
    return FirstCommitted(mode)


class DirectedRoute:
    """Remaining out-and-back distance in world coordinates, measured from the fork home."""
    def __init__(self, home_xy, far_progress_m=.70):
        self.home = np.asarray(home_xy, float).copy()
        self.length = float(far_progress_m)
        self.turn = self.home + [self.length, 0.]

    def remaining(self, body_xy, return_phase, attained_outbound_m):
        p = np.asarray(body_xy)
        if return_phase:
            missed = max(0., self.length-float(attained_outbound_m))
            return float(np.linalg.norm(p-self.home)) + 2.*missed
        return self.length + float(np.linalg.norm(p-self.turn))

    def progress(self, body_xy, return_phase, attained_outbound_m):
        return 2.*self.length-self.remaining(body_xy, return_phase, attained_outbound_m)


def material_options(belief, ctx, *, max_wait_s=.5):
    """Finite load probes at issued-option reference locations and prespecified lookaheads.

    These probe times and contact locations are model inputs, not claimed future contacts.
    """
    target = ctx['target']
    registered = target is not None
    foot = int(target['target_leg']) if registered else int(ctx['pending_pair'][0])
    xy = np.array(target['xy'] if registered else ctx['feet'][foot,:2], dtype=float)
    now = float(ctx['t'])
    if belief.time > now+1e-7:
        raise ValueError('Material observation newer than decision')
    # RR's +side-signed native detour shift points toward its right side.
    # Estimate body axes from the current front/rear foot pairs, shared by all arms.
    toes = np.asarray(ctx['feet'])[:,:2]
    forward = toes[:2].mean(axis=0)-toes[2:].mean(axis=0)
    forward /= np.linalg.norm(forward)
    right = np.array([forward[1],-forward[0]])
    options = []
    for mode, delay in enumerate((.20, .22, .20+max_wait_s, .20)):
        site = xy+.015*right if mode==3 else xy.copy()
        port = belief.foot(foot, list(patch(site)), .002, at=now+delay)
        feasible = port.minimum<=PROBE_FORCE_N<=port.maximum
        if feasible:
            depth,_ = port.inverse(PROBE_FORCE_N)
            excess = np.maximum(0., depth/THICKNESS-port.free)
            integral = .5*SCALE*THICKNESS*port.stiffness * (port.area @ (excess**2))
            tangent = port.tangent(depth)
        else:
            depth = tangent = integral = None
        options.append(dict(option=mode, name=NAMES[mode], mask=bool(ctx['mask'][mode]),
            target_registered=registered, site_xy_m=site.tolist(), forecast_delay_s=delay,
            observed_through_s=float(belief.time), decision_s=now, probe_load_N=PROBE_FORCE_N,
            depth_at_100N_m=depth, residual_m=-port.free_height(), tangent_N_m=tangent,
            indentation_work_J=None if integral is None else float(integral),
            uncertainty_N=port.uncertainty_N, uncertainty_observed=port.uncertainty_N is not None,
            in_force_domain=bool(feasible), version=belief.version))
    return options


def material_observation(belief, ctx, *, max_wait_s=.5):
    """E feature interface: original public channels plus observable per-option material probes."""
    rows=material_options(belief,ctx,max_wait_s=max_wait_s)
    values=np.array([[0. if row[k] is None else float(row[k]) for k in FEATURES] for row in rows])
    original=public_observation(ctx).detach().numpy()
    return np.r_[original[:-4],(values/FEATURE_SCALES).ravel(),original[-4:]].astype(np.float32),rows


@dataclass(frozen=True)
class MaterialWeights:
    # A 50 micrometre sinkage advantage is 5% of the 1 mm model depth domain.
    # It is an option threshold, distinct from the 5% paired route-work endpoint.
    min_gain_m: float = .00005
    time_price_m_s: float = .00002
    risk_weight: float = 1.
    max_wait_s: float = .5


def fixed_decision(rows, weights, source_visible):
    w=weights
    scores={}
    for r in rows:
        if not r['mask'] or not r['in_force_domain']:continue
        # Identical uncalibrated priors for reset/age-only; mark unknown uncertainty in
        # the feature vector. No information from deleted support is used to fill it.
        band = r['uncertainty_N']
        margin = 0. if band is None else band/max(r['tangent_N_m'],1e-9)
        scores[r['option']]=float(r['depth_at_100N_m']+w.risk_weight*margin+
                                  w.time_price_m_s*(r['forecast_delay_s']-.20))
    mode=0
    if source_visible and 0 in scores:
        best=min(scores,key=lambda k:(scores[k],k))
        if scores[0]-scores[best]>w.min_gain_m:mode=best
    return mode,scores


class MaterialPolicy:
    """Four fixed physical coefficients; no policy fitting or parameters adapted from query outcomes."""
    def __init__(self, visibility='shared', scope='planner_only', weights=MaterialWeights()):
        if scope not in ('planner_only','whole_belief_and_provider'):raise ValueError(scope)
        self.visibility,self.scope,self.weights=visibility,scope,weights
        self.log=[]

    def bind(self,w):
        self.w=w
        target=w.registry.public()
        self.bank=CausalMaterialBelief.from_support(w.support,visibility=self.visibility,target=target)
        if self.scope=='whole_belief_and_provider' or self.visibility=='shared':
            self.provider=self.bank
        elif self.scope=='planner_only':
            self.provider=CausalMaterialBelief.from_support(w.support,visibility='shared',target=target)
        else:
            raise ValueError(self.scope)
        attach_provider(w,self.provider)

    def observe(self,c):
        # ProviderControl advances its own bank on measured completed boundaries. A private
        # planner bank receives the same causal clock, never the shared provider's arrays.
        t=float(c['t'])
        self.bank.target=c['target']
        if self.bank is self.provider or t<=self.bank.time+1e-10:return
        xyz=np.asarray(c['feet'])
        self.bank.observe(dict(time=self.bank.time,dt=t-self.bank.time,xy=xyz[:,:2],bottom=xyz[:,2],
                               soft=soft_mask(xyz[:,:2]),fz=np.asarray(c['fz'])))

    def __call__(self,c):
        self.observe(c)
        feature,rows=material_observation(self.bank,c,max_wait_s=self.weights.max_wait_s)
        w=self.weights
        mode,scores=fixed_decision(rows,w,c['target'] is not None)
        self.log.append(dict(t=c['t'],public_release_s=c['target']['release_s'] if c['target'] else None,
            scores_m=scores,features=feature.tolist(),probes=rows,chosen=mode,
            visibility=self.visibility,scope=self.scope,provider_version=self.provider.version))
        return mode,w.max_wait_s if mode==2 else .05,[0.,0.]

    def finish(self,result):
        from w62.motion.world import save
        from dataclasses import asdict
        save(self.w.out/'material-option-decisions.json',self.log)
        result.update(material_policy='fixed-depth-margin-v1',material_policy_weights=asdict(self.weights),
                      E_feature_count=len(self.log[0]['features']) if self.log else None,
                      visibility=self.visibility,scope=self.scope)
