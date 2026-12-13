"""XDR 05/49 are development anchors. All other start conditions are frozen before launch."""
import json,hashlib
from pathlib import Path
import numpy as np
from p06j import plan
from p04.xdr_plan import _material

SEED=61213514
ROOT=Path('/root/autodl-tmp')
ANCHORS={5:ROOT/'MCP-RL-p04-20933f08877e/work/p04/P04-dev-J6-panel-05',
         49:ROOT/'MCP-RL-p04-3612c374f0e4/work/p04/P04-dev-J6-rest-49'}
ORDER=[5,49,*range(80,92)]
REMAIN=[5,49,*range(81,92)]
PREV=ROOT/'MCP-RL-p04-dde88ba24cc5/work/p04'
PINS={5:'87e8158134093709d6d5ec0f78edec1636ef38e1ea380527fd97ea80f926ffa3',
      49:'3f3a8734932519f00095ee8d0c6b1b44eff744373d53d39ddf15f88b9e9e741e'}
# X and Y are the two coordinates of the horizontal tangent.
ARMS={'base':(False,False,False),'normal':(True,False,False),'tangent':(False,True,False),
      'combined':(True,True,False),'blind':(True,True,True)}
CARDS=['short_brake','hidden_hold']
def name(i):return f'P04-dev-J6I-r1-{i:02d}'
def spec(i):
    assert i in ORDER
    cfg=plan.spec('panel',i if i in ANCHORS else 73)
    d=cfg['domain']
    if i in ANCHORS:
        cfg['reference']=ANCHORS[i].as_posix()
        arms=['normal','combined','tangent','blind']
    else:
        j=i-80;cell=j%4;block=j//4
        rng=np.random.default_rng(np.random.SeedSequence([SEED,i]))
        side=-1 if (cell+block)%2==0 else 1
        mu=float(rng.uniform(*[(.43,.51),(.29,.38),(.32,.44)][block]))
        load=float(rng.uniform(*[(.74,.90),(.65,.85),(.46,.75)][block]))
        off=[float(rng.uniform(.05,.09)),side*float(rng.uniform(.06,.095)),.03]
        vy=-side*float(rng.uniform(.013,.055))
        yaw=float(rng.uniform(.01,.17))*(1 if (cell//2+block)%2==0 else -1)
        sample=9102600+i
        d.update(parent=i,case='A',source_group=f'J6I-{i}',tier=['load','low_mu_load','mixed'][block],
          medium='all_patch' if cell%2==0 else 'rigid',route='forward' if cell<2 else 'reverse',
          yaw_rad=yaw,vy_m_s=vy,load_kg=load,load_offset_body_m=off,hard_mu=mu,soft_mu=mu,
          specimen=sample,material_log_multipliers=_material(sample).tolist(),
          random_key=[SEED,i],material_source='fresh_TM02',reserved_combination=True,batch=block+1,quartet=block+1,levels={})
        cfg['reference']=None;cfg['seed']=SEED
        arms=['base','normal','combined','tangent','blind']
    d['id']=name(i)
    for k in ('medium','route','specimen','load_kg','load_offset_body_m'):cfg[k]=d[k]
    cfg.update(group='J6I',parent=i,protocol='P04-dev-J6I',stage='impact',arms=arms,
               batches=[(a,CARDS.copy()) for a in arms],planned=2*len(arms),domain=d,
               force_model='LF65 both-7661',preserve='native hard limits, existing 1% post-transfer adjustment, original timing and landing',
               strict_before_write=True)
    cfg.update(protocol='P04-dev-J6I-r1')
    if i in ANCHORS:
        cfg['batches']=[('combined',CARDS.copy()),('tangent',CARDS.copy()),('normal',['hidden_hold']),('blind',CARDS.copy())]
        cfg['planned']=7
        cfg['from_original']='short_brake-normal'
    return cfg
def validate(i):
    if i not in REMAIN:raise ValueError('excluded position')
    old=PREV/f'P04-dev-J6I-{i:02d}'
    f=ROOT/'MCP-RL-w61-joint/work/w61/pool/jobs'/(old.name+'.json')
    if i not in PINS:
        if f.exists() or old.exists() or (PREV/(old.name+'.issued')).exists():raise ValueError('assigned original position')
        return
    r=json.loads((old/'result.json').read_bytes());j=json.loads(f.read_bytes())
    assert j['state']=='ended' and j['exit_code']==0 and j['runtime']==str(PREV.parents[1])
    assert hashlib.sha256((old/'result.json').read_bytes()).hexdigest()==PINS[i]
    assert set(r['rows'])=={'short_brake-normal'} and r['blocked'] and r['unissued']==7
    assert (old/'short_brake-normal.error').read_text().strip().endswith('ValueError: WBC edit not applied')
    assert json.loads((old/'short_brake-normal/raw-result.json').read_bytes())['steps']==22500
    for arm,cards in spec(i)['batches']:
        for c in cards:
            label=c+'-'+arm
            assert label!='short_brake-normal' and not (old/label).exists() and not (old/(label+'.error')).exists()
def encoded():
    rows=[spec(i) for i in REMAIN]
    assert sum(x['planned'] for x in rows)==124
    return json.dumps(dict(seed=SEED,scope='development anchors 05 and 49 plus 12 independent fresh starts',
        registered=140,remaining=124,earlier=12,reused=4,arms=ARMS,positions=rows,
        endpoints='Paired raw peak vertical force over full branch, fourth bilateral 40ms confirmation, all-branch task and hard gate. Report incomplete separately. No peak clipping.',
        controls='No timer, episode id, future material state or force truth in the damping law. Primary applies on current rigid mask after four preceding switches. Blind has neither mask nor fourth constraint.'),
        sort_keys=True,allow_nan=False,separators=(',',':')).encode()
