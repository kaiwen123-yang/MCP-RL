"""P04 XDR pre-registered simulation panel. No job, file write or physics on import."""
from collections import Counter
from functools import lru_cache
from pathlib import Path
import copy
import hashlib
import json
import numpy as np


SEED = 202612130741
COUNT = 72
PROTOCOL = 'P04-dev-XDR'
ARMS = ('ppo_pd9_prep', 'ppo_student_prep')
CARDS = {'short_brake':250, 'hidden_hold':750}
TIERS = ('nominal','low_friction','eccentric_load','lateral_speed','yaw_angle','combination_holdout')
MARGINS = {
    'low_friction': ((.380,.410),(.340,.370),(.300,.330)),
    'eccentric_load': ((.50,.60),(.65,.72),(.76,.85)),
    'lateral_speed': ((.028,.034),(.038,.044),(.047,.053)),
    'yaw_angle': ((.110,.125),(.136,.150),(.157,.172)),
}
R1_TRAIN = (0,2,3,4,5,6,9,10,14,15,16,17,18,20,23)
BACKGROUND = {'abs_vy_m_s':(.002,.0075),'abs_yaw_rad':(.001,.0055)}


def _require(ok,why):
    if not ok:
        raise ValueError(why)


def _dumps(value):
    return json.dumps(value,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode('utf-8')


def _rng(i,channel):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([SEED,i,channel])))


def _material(seed):
    # Same first four draws as w61.material.coupons.conditions(specimen, family).
    return np.random.Generator(np.random.PCG64(seed)).uniform(-.65,.65,4)


def _row(i,low,high):
    batch,slot=divmod(i,24)
    quartet,col=divmod(slot,4)
    cell=col^(0,3,1)[batch]
    tier=TIERS[(quartet+(0,1,3,4)[col]+2*batch)%6]
    combo=tier=='combination_holdout'
    # Cross the signs with both direction and terrain across blocks. All signed
    # challenges have 2 positive and 2 negative values in every 24-parent block.
    signs=((-1)**(cell%2+batch),(-1)**(cell//2+batch),(-1)**(cell%2+cell//2+batch))
    sy,sv,sm=signs[batch:]+signs[:batch]
    g=_rng(i,0)
    vy=float(sv*g.uniform(*BACKGROUND['abs_vy_m_s']))
    yaw=float(sy*g.uniform(*BACKGROUND['abs_yaw_rad']))
    mu=.5
    mass=0.
    lever=[0.,0.,0.]
    levels={}
    for j,factor in enumerate(MARGINS):
        if tier!=factor and not combo:
            continue
        # Rotate the severity per route/medium independently of outcomes.
        # The two diagonal cells include all-high challenges. The other two
        # cells mix severity across factors. Each factor has four draws/band.
        shifts=((0,0,0,0),(2,0,1,2),(1,0,2,1),(1,1,1,1))
        level=(batch+shifts[cell][j])%3 if combo else (batch+cell+j)%3
        levels[factor]=level+1
        rng=_rng(i,j+1)
        value=float(rng.uniform(*MARGINS[factor][level]))
        if factor=='low_friction':
            mu=value
        elif factor=='eccentric_load':
            mass=value
            lever=[float(rng.uniform(.045,.085)),float(sm*rng.uniform(.060,.090)),.03]
        elif factor=='lateral_speed':
            vy=sv*value
        elif factor=='yaw_angle':
            yaw=sy*value
    specimen=logs=None
    if combo:
        # Disjoint seed ranges. Screen only by the prior input envelope, never by rollout.
        for slot_id in _rng(i,5).permutation(256):
            candidate=3_100_000+256*i+int(slot_id)
            value=_material(candidate)
            if np.all((value>low)&(value<high)):
                specimen=candidate
                logs=value.tolist()
                break
        _require(specimen is not None,'no material draw in R1 marginal envelope')
    return dict(parent=i,id=f'{PROTOCOL}-{i:02d}',source_group=f'XDR-{i:02d}',
                batch=batch+1,quartet=i//4+1,tier=tier,levels=levels,
                case='A',route='reverse' if cell//2 else 'forward',
                medium='all_patch' if cell%2 else 'rigid',entry='in_swing',
                yaw_rad=yaw,vy_m_s=vy,load_kg=mass,load_offset_body_m=lever,
                hard_mu=mu,soft_mu=mu,specimen=specimen,material_log_multipliers=logs,
                random_key=[SEED,i],reserved_combination=combo,
                material_source='fresh_TM02' if combo else 'reference_TM02')


def validate(rows):
    _require(len(rows)==COUNT and [r['parent'] for r in rows]==list(range(COUNT)),'roster')
    _require(len({r['source_group'] for r in rows})==COUNT,'duplicate assigned source')
    _require(len({(np.float32(r['yaw_rad']),np.float32(r['vy_m_s'])) for r in rows})==COUNT,
             'repeated initial state after float32 logging')
    _require(all(len({(r['route'],r['medium']) for r in rows[i:i+4]})==4 for i in range(0,COUNT,4)),
             'route/medium quartet')
    _require(all(Counter(r['tier'] for r in rows[i:i+12])==Counter({k:2 for k in TIERS})
                 for i in range(0,COUNT,12)),'tier balance')
    for b in range(3):
        wave=rows[24*b:24*(b+1)]
        for tier in TIERS:
            group=[r for r in wave if r['tier']==tier]
            _require(len(group)==len({(r['route'],r['medium']) for r in group})==4,'cell balance')
            _require(sum(r['yaw_rad']>0 for r in group)==sum(r['vy_m_s']>0 for r in group)==2,'initial signs')
            if tier in ('eccentric_load','combination_holdout'):
                _require(sum(r['load_offset_body_m'][1]>0 for r in group)==2,'lever side')
    combos=[r for r in rows if r['reserved_combination']]
    _require(len(combos)==len({r['specimen'] for r in combos})==12 and
             all(_material(r['specimen']).tolist()==r['material_log_multipliers'] for r in combos),
             'material identity')
    hardest=[r for r in combos if set(r['levels'].values())=={3}]
    _require({(r['route'],r['medium']) for r in hardest}=={('forward','rigid'),('reverse','all_patch')},'corner coverage')
    for name in MARGINS:
        for group in (combos,[r for r in rows if r['tier']==name]):
            _require(Counter(r['levels'][name] for r in group)==Counter({1:4,2:4,3:4}),'severity balance')
    _require(all(r['hard_mu']==r['soft_mu'] and len(r['load_offset_body_m'])==3 for r in rows),
             'physical assignment')


@lru_cache(maxsize=1)
def _panel():
    material=np.array([_material(801100+i) for i in R1_TRAIN])
    low,high=material.min(0),material.max(0)
    rows=[_row(i,low,high) for i in range(COUNT)]
    validate(rows)
    return dict(schema='P04-XDR-v1',seed=SEED,positions=COUNT,planned_branches=COUNT*4,
                arms=list(ARMS),cards=CARDS,after_ticks=2000,feedback_dt_s=.002,physics_dt_s=.0002,
                batches=3,parents_per_batch=24,tiers=list(TIERS),policy_seed=6201,force_seed=7651,
                background=BACKGROUND,bands=MARGINS,log_envelope=dict(low=low.tolist(),high=high.tolist()),
                rules=dict(
                    pairing='One eligible physical parent, four branches, each arm short then long. No replacement of failed or blocked entries.',
                    initial='All parents have distinct randomized support-start conditions. World Y velocity in m/s and yaw angle in radians are set at reset. No yaw-rate intervention. Measure actual entry separately after approach.',
                    control='Nominal physics uses the reference TM02 material, 0.5 friction and no added load. Mild A-range start variation remains in every non-extreme initial channel.',
                    changes='Single extremes change one factor family on the nominal background. The combination block changes all four and takes a fresh TM02 sample from the R1 marginal log-parameter envelope. No screening on outcome.',
                    physics='Same coefficient on rigid and compliant contacts. Offset force and body-frame lever induce a gravity wrench after standing, with inertia unchanged. Fixed controller and observer settings.',
                    exposure='Mask at entry is not an entire-trajectory designation. Check actual loaded exposure and contact effects, support state hashes and branch prefixes.',
                    statistics='Parent-level paired differences. Cluster both durations and both arms by parent. Report acquisition and intervention failures against the 72-parent and 288-branch plan. Combination rows are reserved development stress tests, not independent confirmation.'),
                parents=rows)


def generate():
    return copy.deepcopy(_panel())


def get(i):
    _require(isinstance(i,(int,np.integer)) and not isinstance(i,bool) and 0<=i<COUNT,'XDR index')
    panel=_panel()
    i=int(i)
    d=copy.deepcopy(panel['parents'][i])
    return dict(group='XDR',protocol=PROTOCOL,parent=i,seed=SEED,specimen=d['specimen'],case=d['case'],
                route=d['route'],entry=d['entry'],medium=d['medium'],domain=d,
                load_kg=d['load_kg'],load_offset_body_m=d['load_offset_body_m'].copy(),
                bias_rad=0.,pre_ticks=100,hold_test_ticks=101,require_moving_prior=True,reference=None,
                arms=list(ARMS),cards=dict(CARDS),after_ticks=2000,planned=4,
                policy_seed=6201,model_seed=7651,method='student',
                panel_sha256=hashlib.sha256(_dumps(panel)).hexdigest(),
                generator_sha256=hashlib.sha256(Path(__file__).read_bytes().replace(b'\r\n',b'\n')).hexdigest(),
                action='Frozen PPO vertical-force input and differential preparation, original B0 and WBC.',
                autonomy='B0 permission required at every swing, original force gate, no extra veto.')


if __name__=='__main__':
    print(_dumps(generate()).decode('utf-8'))
