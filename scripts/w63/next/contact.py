"""Target-scoped W63 options. Only the new runner opts into this chart.

The controller can preview the next uncommitted swing repeatedly. Only an actual
liftoff consumes the target decision. Neither support selection nor an unrelated
diagonal is permission to clear a pending address.
"""
from dataclasses import dataclass
from itertools import product
import numpy as np
from w62.motion.b0 import CELL, RADIUS, TRANSFER, resolved_offset
from w62.material.revisit_data import soft_mask
from w63.ab_native import overlap
from w63.ab_physics import Options
from w63.ab_target import HALF, SOLE, TARGET
from w63.fr_causal_epoch import FlightFootprint

QUICK, PROTECT, WAIT, DETOUR = range(4)
OFFSETS = np.asarray(list(product((-1., 0., 1.), repeat=2))) * RADIUS[:2]


def public_cells(target):
    """World cells with positive-area intersection, using observed FR geometry only."""
    rectangles = np.asarray(target['rectangles'])
    low = np.floor(rectangles[:, :2]/CELL).astype(int)
    high = np.ceil(rectangles[:, 2:]/CELL).astype(int)
    return sorted({(x, y) for a, b in zip(low, high)
                   for x in range(a[0], b[0]) for y in range(a[1], b[1])})


def grid_boxes(keys):
    lower = CELL*np.asarray(keys)
    return np.c_[lower, lower+CELL]


def clearance(xy, boxes):
    p = np.atleast_2d(xy)[:, None, :]
    signed = np.maximum(boxes[:, :2]-p, p-boxes[:, 2:])
    return np.max(signed, axis=2).min(axis=1)-HALF


def project(leg, nominal, rotation, si, guide=None):
    """Sole coordinate conversion. No extra lateral detour, reflection, or yaw."""
    delta, apex, guided = resolved_offset(leg, nominal, rotation, 2 if guide is not None else 0,
                                         si, guide)
    return np.asarray(nominal)[:2]+delta[:2], (delta, apex, guided)


def translate(mode, hold, xy, mask, *, target, committed=False):
    """A hold has no XY actuator. Set an RR displacement only at its legal liftoff."""
    if committed or mode not in range(4) or not mask[mode]:
        return None
    if target is None and mode != QUICK:
        return None
    if mode == WAIT:
        if not .05 <= hold <= 12.:
            return None
        return 1, np.array([0., 0., 0., hold])
    physical = TRANSFER.copy()
    physical[:2] = np.clip(xy, -RADIUS[:2], RADIUS[:2])
    if mode == PROTECT:
        physical[3] = .09
    return (2 if mode == QUICK and target is not None else 0), physical


@dataclass(frozen=True)
class Margin:
    tracking_m: float
    localization_m: float
    delay_s: float
    tolerance_s: float
    stride_s: float
    handover_lag_s: float

    @property
    def spatial(self):
        return self.tracking_m + self.localization_m


class FootChart:
    def __init__(self, target, margin):
        self.target = target
        self.margin = margin
        self.center = np.asarray(target['xy'])
        self.rect = np.asarray(target['rectangles'])
        self.keys = public_cells(target)
        self.boxes = grid_boxes(self.keys)

    def candidates(self, nominal, rotation):
        """Use identical SI actions for planning, hard-bound screening and execution."""
        center = np.asarray(nominal)[:2]
        forward = np.array(rotation, float)[:2, 0]
        forward = forward / np.linalg.norm(forward)
        frame = np.column_stack((forward, [-forward[1], forward[0]]))
        envelope = np.abs(frame)@RADIUS[:2]
        # A separated enclosure proves that this nominal cannot touch a treated cell.
        pad = HALF+self.margin.spatial
        if np.any(center+envelope+pad < self.boxes[:, :2].min(axis=0)):
            return None
        if np.any(center-envelope-pad > self.boxes[:, 2:].max(axis=0)):
            return None
        xyz = np.r_[center, 0.]
        options = [translate(DETOUR, 0., x, (True,)*4, target=self.target)[1] for x in OFFSETS]
        points = np.stack([project(TARGET, xyz, rotation, action)[0] for action in options])
        gaps = clearance(points, self.boxes)
        # The old guided point is a reference, never added to the chosen detour.
        hit, _ = project(TARGET, xyz, rotation, TRANSFER, self.center)
        fraction = float(overlap(hit[None], self.rect)[0]/SOLE)
        in_soil = bool(soft_mask(hit[None])[0])
        allowed = soft_mask(points)
        chosen = int(np.argmax(np.where(allowed, gaps, -np.inf))) if np.any(allowed) else None
        can_hit = in_soil and fraction >= .20
        return dict(hit=hit, hit_fraction=fraction, can_hit=can_hit,
                    risk=bool(np.min(gaps)<=self.margin.spatial),
                    detour=None if chosen is None else options[chosen],
                    point=None if chosen is None else points[chosen],
                    margin=None if chosen is None else float(gaps[chosen]),
                    can_divert=bool(chosen is not None and gaps[chosen]>self.margin.spatial),
                    old_loaded_plausible=can_hit, nominal=center)


def plan_delay(chart, publication, now, velocity, rotation, wait_s, expiry):
    """Predict a prior hold and acceleration-limited resumption from the published step.

    Propagate only the body-reference difference from the nominal publication.
    This is a kinematic admission screen. A later state-dependent WBC check is
    still required before the action can be used as an information intervention.
    """
    if (not publication['valid'] or publication['source'] != 'forecast_pair'
            or publication['leg'] != TARGET or publication['publication_time_s'] > now+1.e-9):
        return dict(available=False, reason='no_uncommitted_public_forecast')
    m = chart.margin
    t0 = publication['target_time_s'] + m.handover_lag_s
    v = np.asarray(velocity)[:2]
    xy0 = np.asarray(publication['xy']) + v*m.handover_lag_s
    # Each additional uncommitted RR opportunity advances by one measured stride.
    time, xy = t0, xy0.copy()
    while time < expiry and chart.center[0]-xy[0] > -.1:
        possible = chart.candidates(xy, rotation)
        if possible is not None and possible['can_hit']:
            break
        if v[0] <= 0.:
            return dict(available=False, reason='no_outbound_progress')
        time += m.stride_s
        xy += v*m.stride_s
    else:
        return dict(available=False, reason='no_predicted_quick_opportunity')
    expected = time+m.delay_s
    requested = expected+wait_s
    # Only consider pre-target handovers. During a hold the standing reference
    # brakes at 0.5 m/s², then resumes at that same rate before the goal swing.
    plans = []
    t_commit = t0-.20-TRANSFER[3]
    while t_commit <= time-.20-TRANSFER[3]+1.e-8:
        if t_commit >= now-1.e-8:
            speed = max(0., float(v[0]))
            brake = min(wait_s, speed/.5)
            coast = speed*brake-.25*brake**2
            remain = max(0., time-.20-t_commit)
            resume = min(remain, brake)
            deficit = .5*brake*resume-.25*resume**2
            v_loss = .5*(brake-resume)
            # The backend nominal landing includes .35*v_ref and the .04
            # COM correction. Hold COM velocity at the same current observation.
            predicted = xy + np.array([coast-deficit-.31*v_loss, 0.])
            witness = chart.candidates(predicted, rotation)
            plans.append(dict(commit_s=float(t_commit), estimated_touch_s=float(requested),
                              nominal_xy=predicted.tolist(),
                              can_hit=bool(witness is not None and witness['can_hit']),
                              predicted_overlap=0. if witness is None else witness['hit_fraction']))
        t_commit += m.stride_s/2
    legal = [r for r in plans if r['can_hit'] and requested+m.tolerance_s < expiry]
    winner = max(legal, key=lambda r:r['predicted_overlap']) if legal else None
    return dict(available=winner is not None, reason='kinematic_only' if winner else 'no_same_site_delay',
                quick_estimate_s=expected, requested_s=requested, tolerance_s=m.tolerance_s,
                plans=plans, selected=winner)


class Intent:
    def __init__(self, mode, target, margin, fork, expiry, delay=None):
        self.mode, self.chart = mode, FootChart(target, margin)
        self.fork, self.expiry, self.delay = fork, expiry, delay
        self.pick = None
        self.outcome = None
        self.log = []
        self.held = False
        self.target_id = f"FR{round(target['t_reg']*5000)}-RR"
        if target['release_s'] is None or target['release_s'] > fork+1.e-8:
            raise ValueError('FR native clearance not yet confirmed')
        if mode == WAIT and not (delay and delay['available']):
            self.outcome = 'masked_no_same_site_delay'

    def evaluate(self, t, leg, nominal, rotation, *, execute=False, committed=False):
        """No dependence on future contacts. _forecast_events always uses execute=False."""
        ordinary = project(leg, nominal, rotation, TRANSFER)[1]
        if (committed or leg != TARGET or self.outcome is not None or self.pick is not None):
            return ordinary
        if t >= self.expiry:
            if execute:
                self.outcome = 'expired'
            return ordinary
        a = self.chart.candidates(nominal, rotation)
        if a is None or not a['risk']:
            return ordinary
        row = dict(t=float(t), nominal_xy=np.asarray(nominal)[:2].tolist(), target_id=self.target_id,
                   option=self.mode, best_detour_margin_m=a['margin'], planned_quick_overlap=a['hit_fraction'])
        if self.mode==DETOUR:
            if not a['can_divert']:
                if execute:
                    self.outcome='masked_insufficient_clearance'
                    self.log.append(dict(row, disposition=self.outcome))
                return ordinary
            action, guide = a['detour'], None
        else:
            if self.mode==WAIT:
                eta=t+.20+self.chart.margin.delay_s
                if not self.held or abs(eta-self.delay['requested_s']) > self.delay['tolerance_s']:
                    if execute:
                        self.log.append(dict(row, disposition='outside_requested_clock'))
                    return ordinary
            if not a['can_hit']:
                if execute:
                    self.log.append(dict(row, disposition='not_reachable_at_20pct'))
                return ordinary
            action, guide = TRANSFER, self.chart.center
        point, result = project(leg, nominal, rotation, action, guide)
        if execute:
            self.pick=dict(row, action=action.tolist(), intended_xy=point.tolist(),
                           margin_m=float(clearance(point,self.chart.boxes)[0]),
                           committed_s=float(t), planned_touch_s=float(t+.20), guided=bool(result[2]),
                           b0_mode=0 if guide is None else 2)
            self.log.append(dict(self.pick,disposition='committed'))
        return result



class ContactRegistry(FlightFootprint):
    """Attach only after the FR release. Original 201-point registration is unchanged."""
    def arm(self, intent):
        self.intent = intent
        self.grid_first = None
        self.grid_min = None
        self.first_rr = None
        self.early_foot = None
        self.passed = False
        self.rr_samples = 0
        self.rr_peak = 0.

    def measure(self, t, xyz, fz, yaw, fixed=False):
        super().measure(t,xyz,fz,yaw,fixed)
        if not hasattr(self, 'intent'):
            return
        i = self.intent
        if i.outcome is not None:
            return
        if self.interference is not None:
            i.outcome='intervening_load'
            self.early_foot = next(e['foot'] for e in self.events if e['event']=='intervening_load')
            return
        xy = np.asarray(xyz)[TARGET,:2]
        if fz[TARGET] >= 1. and soft_mask(xy[None])[0]:
            d = float(clearance(xy, i.chart.boxes)[0])
            self.grid_min = d if self.grid_min is None else min(d,self.grid_min)
            if d < 0. and self.grid_first is None:
                self.grid_first = float(t)
            if i.pick is not None and t >= i.pick['planned_touch_s']-.10:
                self.rr_samples += 1
                self.rr_peak=max(self.rr_peak,float(fz[TARGET]))
                if self.first_rr is None:
                    self.first_rr=dict(t=float(t),xy=xy.tolist(),actual_Fz=float(fz[TARGET]))
                if xy[0]-HALF > i.chart.boxes[:,2].max():
                    self.passed=True
        if i.mode == DETOUR and self.grid_first is not None:
            i.outcome='treated_cell_loaded'
        elif i.mode == DETOUR and self.passed and i.pick is not None:
            i.outcome='passed_clear' if i.pick['planned_quick_overlap'] >= .20 else 'no_verified_crossing_opportunity'
        elif i.mode in (QUICK,WAIT,PROTECT) and self.sustained:
            if i.pick is None:
                i.outcome='uncommanded_early_reload'
            elif i.mode == WAIT and abs(self.first_target-i.delay['requested_s']) > i.delay['tolerance_s']:
                i.outcome='same_site_wrong_time'
            else:
                i.outcome='sustained_reload'
        elif t >= i.expiry:
            i.outcome='expired'


class TargetOptions(Options):
    """Option 3 is a pending address. It does not apply a global +15 mm bias."""
    @staticmethod
    def destination(mode, hold, bias, mask, target, leg, nominal, rotation, *, committed=False):
        command=translate(mode,hold,bias,mask,target=target,committed=committed)
        if command is None or command[0]==1:
            return None
        underlying,action=command
        if leg!=TARGET:
            return project(leg,nominal,rotation,TRANSFER)[0]
        guide=target['xy'] if underlying==2 else None
        return project(leg,nominal,rotation,action,guide)[0]

    def select(self,t):
        c=super().select(t)
        # The per-leg mixin is the sole owner of world-target guidance.
        self.w.ctl.w62_target_xy=None
        self.w.mission.lateral=0.
        self.events[-1].update(route_lateral_m=0., requested_target_option=self.intent.mode,
                               target_id=self.intent.target_id)
        return c

    def transfer(self,t,mission,mq,grf,mask):
        if not self.pending:
            self.select(t)
        elif self.intent.mode==WAIT and not self.intent.held:
            # The route issue can precede a legal B0 commitment by hundreds of ms.
            # A pure wait is selected at that actual boundary, not at the fork.
            choice=self.policy(self.context(t))
            if choice[0]!=self.issued[0]:
                self.events.append(dict(t=float(t),event='hold_at_legal_handover',
                                        previous=self.issued[0],option=choice[0]))
                self.issued=choice
        option,wait,bias=self.issued
        allowed=[True,True,bool(mask[1]),True]
        command=translate(option,wait,bias,allowed,target=self.intent.chart.target)
        if command is None:
            raise ValueError('No legal target handover')
        underlying,act=command
        if option==WAIT:
            mission.route_speed=0.
            self.intent.held=True
        elif option==QUICK:
            # Empty base transfer. Final target-specific shift is recorded at liftoff.
            underlying=0
        self.events.append(dict(t=float(t),event='support_commit',option=option,b0_mode=underlying,
            action=act.tolist(),pair=self.w.ctl.next_pair.tolist(),actual_force_N=np.asarray(grf)[:,2].tolist(),
            target_id=self.intent.target_id,requested_target_option=self.intent.mode))
        self.pending=False
        return underlying,act


class TargetControl:
    """Opt in via acquire(..., mixins=(TargetControl, ...), registry_factory=ContactRegistry)."""
    def _start_swing(self,t,leg,data,mq,mission,soft,material_info):
        self._executing_lift = (t,leg)
        super()._start_swing(t,leg,data,mq,mission,soft,material_info)
        self._executing_lift = None
        runner=getattr(self,'w63_runner',None)
        if isinstance(runner,TargetOptions) and leg==TARGET:
            chosen=runner.intent.pick
            if chosen is not None and abs(chosen['committed_s']-t)<1.e-8:
                self.applied_trajectories[-1].update(target_choice=chosen)

    def _foot_shift(self,t,leg,nominal,mq):
        runner=getattr(self,'w63_runner',None)
        if not isinstance(runner,TargetOptions):
            return super()._foot_shift(t,leg,nominal,mq)
        if runner.intent.mode == PROTECT and self.w62_action[3]>.08:
            return project(leg,nominal,mq['R'],TRANSFER)[1]
        actual=getattr(self,'_executing_lift',None)==(t,leg)
        start=t if actual else max(t, self.next_liftoff)
        return runner.intent.evaluate(start,leg,nominal,mq['R'],execute=actual)


class TargetPolicy:
    options_type=TargetOptions

    def __init__(self, mode, margin, wait_s=.5):
        self.mode, self.margin, self.wait_s = mode, margin, wait_s

    def bind(self,w):
        self.w=w
        self.runner=w.ctl.w63_runner
        if not isinstance(self.runner,TargetOptions) or not isinstance(w.ctl,TargetControl):
            raise ValueError('Target policy requires matching physical runner and controller')
        now=float(w.data.time)
        target=w.registry.public()
        expiry=w.protocol['support_s']+w.protocol['query_turn_s']
        if target is None or w.registry.interference is not None:
            raise ValueError('No uncontaminated source for this target')
        delay=None
        if self.mode==WAIT:
            pub=w.ctl.plan_publication[TARGET]
            delay=plan_delay(FootChart(target,self.margin),pub,now,w.mission.v,
                             w.data.xmat[w.base].reshape(3,3),self.wait_s,expiry)
            if not delay['available']:
                raise ValueError('Masked wait without a predicted same-address arrival')
        self.intent=Intent(self.mode,target,self.margin,now,expiry,delay)
        self.runner.intent=self.intent
        w.registry.arm(self.intent)

    def __call__(self,c):
        i=self.intent
        mode=QUICK
        if i.outcome is None and i.pick is None:
            if self.mode==PROTECT and not any(e['event']=='support_commit' for e in self.runner.events):
                mode=PROTECT
            elif self.mode==DETOUR:
                mode=DETOUR
            elif self.mode==WAIT and not i.held:
                target=i.delay['selected']['commit_s']
                # The first issue may precede the first legal support commitment.
                # Re-evaluate scheduled holds on the actual handover below.
                if abs(c['t']-target) <= i.delay['tolerance_s']:
                    mode=WAIT
                elif c['t']>target+i.delay['tolerance_s']:
                    i.outcome='missed_legal_hold'
        if not c['mask'][mode]:
            raise ValueError('Requested target option is masked')
        return mode,self.wait_s if mode==WAIT else .05,[0.,0.]

    def finish(self,r):
        i=self.intent
        reg=self.w.registry
        r['target_execution']=dict(parent=self.w.prefix_sha,fork=i.fork,target_id=i.target_id,
              world_cells=i.chart.keys,leg=TARGET,legal_window=[i.fork,i.expiry],expiry=i.expiry,
              decision=i.mode,chosen=i.pick,events=i.log,delay=i.delay,actual_first=reg.first_rr,
              first_grid_load_s=reg.grid_first,minimum_grid_clearance_m=reg.grid_min,
              RR_peak_Fz_N=reg.rr_peak,RR_loaded_samples=reg.rr_samples,intervening_foot=reg.early_foot,
              delay_error_s=None if i.delay is None or reg.first_target is None else reg.first_target-i.delay['requested_s'],
              outcome=i.outcome or 'unresolved_at_end')


def paired_policy(mode, history, indices, areas, margin):
    """B1 adapter only. The integrator owns the split and the branch budget.

    Use acquire(..., mixins=(TargetControl, *approved_execution_mixins),
    registry_factory=ContactRegistry, source_epoch_version=...), then the
    unchanged common_prefix and selected_cells. No ticket is issued here.
    """
    from w63.reorient_oracle_physics import Treatment

    class TargetTreatment(Treatment):
        options_type=TargetOptions

        def finish(self, result):
            super().finish(result)
            self.option.finish(result)

    paired=TargetTreatment(mode,history,indices,areas)
    paired.option=TargetPolicy(mode,margin)
    return paired
