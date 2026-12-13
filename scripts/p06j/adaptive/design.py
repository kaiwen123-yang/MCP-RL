"""Pre-declared native adaptive panel. No use of route ID or release schedule in the law."""
import hashlib,json
from pathlib import Path
import numpy as np
from p06j.impact.design import ANCHORS,ROOT
from p06j import plan
from p04.xdr_plan import _material

SEED=61213631
ORDER=[5,49,*range(92,104)]
CARDS=('short_brake','hidden_hold')
# Ground-change gate, learned modulation, feedback on costs, transfer modulation, descent modulation.
METHODS={
    'base':(False,False,False,False,False),
    'fixed':(False,False,False,False,True),
    'transition':(True,True,True,True,True),
    'continuous':(False,True,True,True,True),
    'no_transfer':(False,True,True,False,True),
    'no_brake':(False,True,True,True,False),
    'no_cost':(False,True,False,True,True),
    'no_network_gain':(False,False,True,True,True)}
FIXED=ROOT/'MCP-RL-p04-f29777866d3d/work/p04'
def name(i):return f'P04-dev-J6A-{i:02d}'
def spec(i):
    assert i in ORDER
    cfg=plan.spec('panel',i if i in ANCHORS else 73)
    d=cfg['domain']
    variants=['transition','continuous']
    if i in ANCHORS:
        cfg['reference']=ANCHORS[i].as_posix()
    else:
        u=i-92;block=u//4;cell=u%4
        rng=np.random.default_rng(np.random.SeedSequence([SEED,i]))
        mu=float(rng.uniform(*[(.43,.51),(.3,.38),(.34,.47)][block]))
        mass=float(rng.uniform(*[(.70,.86),(.65,.83),(.45,.78)][block]))
        sign=1 if (cell+block)%2==1 else -1
        offset=[float(rng.uniform(.045,.086)),float(sign*rng.uniform(.05,.09)),.03]
        seed=6513600+i
        d.update(tier=['eccentric','low_mu_eccentric','mixed'][block],source_group='J6A-%02d'%i,case='A',
            medium='all_patch' if cell%2==0 else 'rigid',route='forward' if cell<2 else 'reverse',
            yaw_rad=float(rng.uniform(.014,.17)*(-1)**(cell//2+block)),
            vy_m_s=float(-sign*rng.uniform(.012,.053)),hard_mu=mu,soft_mu=mu,
            load_kg=mass,load_offset_body_m=offset,specimen=seed,material_log_multipliers=_material(seed).tolist(),
            random_key=[SEED,i],material_source='new_TM02',reserved_combination=True,batch=block+1,quartet=block+1,levels={})
        cfg['reference']=None;cfg['seed']=SEED
        variants=['base','transition','continuous','fixed']
    if i in (5,49,92,93,98,99):variants+=['no_transfer','no_brake','no_cost','no_network_gain']
    # Only the order of scoring changes, never the controller information.
    order=list(reversed(CARDS)) if i==49 else list(CARDS)
    d.update(id=name(i),parent=i)
    for k in ('medium','route','specimen','load_kg','load_offset_body_m'):cfg[k]=d[k]
    cfg.update(group='J6A',protocol='P04-dev-J6A',stage='adaptive',domain=d,parent=i,arms=variants,
        batches=[(arm,order.copy()) for arm in variants],planned=len(variants)*2,strict_before_write=True,
        force_model='X5 both-7661',action='Only bounded WBC references; no new permissions')
    return cfg
def encoded():
    cases=[spec(i) for i in ORDER]
    assert sum(z['planned'] for z in cases)==152
    return json.dumps(dict(seed=SEED,methods=METHODS,parents=cases,registered=160,new=152,archived=8,
        model='frozen 72679405 parameter LF65 both-7661 + PPO 6201. No joint retraining.',
        controls='base: existing later; fixed: existing combined. 05/49 reuse both archived controls.',
        outcome='Task and fourth confirmation, raw peak, maximum 4ms/20ms vertical impulse, excess impulse above nominal BW, slip, absolute joint work, net progress. Unsuccessful or incomplete records are never counted as improvements.',
        scope='05 and 49 development probes. Fresh held-out simulation conditions 92-103. The native current surface bit is available to controller and is a simulation privilege.'),
        sort_keys=True,allow_nan=False,separators=(',',':')).encode()
