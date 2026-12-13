"""Sealed causal parent and branch assignments. No sampling based on outcomes."""
from pathlib import Path
import json,hashlib,copy
import numpy as np
from p04 import xdr_plan
SEED=6121306
ARMS={'pd9':('pd9','clean',False),'lf':('lf','clean',False),'student':('student','clean',False),
      'later':('lf','clean',True),'wirepd':('pd9','wire',False),'wirelf':('lf','wire',False),
      'wirestudent':('student','wire',False),'wireblend':('fused','wire',False)}
CARDS={'short_brake':250,'hidden_hold':750}
ARCHIVE=Path('/root/autodl-tmp/MCP-RL-p04-2acbe84bb84e/work/p04')
PINS={5:'b2c779872cbac02f42a2da069129a63d2931d6550b945747b63317fbbeefa52c',
      49:'b394f296e39fc778c3b642a8c14af772c9a0d8807ea5138db559a299c274fe2b'}
ORDER=[('cal',72),('panel',5),('panel',49),('panel',72)]+[('panel',i) for i in range(73,80)]
def key(stage,i):return f'P04-dev-J6-{stage}-{i:02d}'
def spec(stage,i):
    assert (stage,i) in ORDER
    job=key(stage,i)
    cfg=xdr_plan.get(i if i in PINS else 0)
    d=cfg['domain']
    ref=None
    if i in PINS:
        ref=(ARCHIVE/f'P04-dev-XDR-{i:02d}').as_posix()
    else:
        rng=np.random.default_rng([SEED,i]);m=i-72;stress=m>=4
        mu=float(rng.uniform(.32,.405)) if stress else .5
        amp=float(rng.uniform(.58,.84)) if stress else 0.
        side=-1 if m%2 else 1
        sample=61213060+i if stress else None
        d.update(parent=i,source_group=f'J6-{i}',case='A',tier='heldout_combo' if stress else 'heldout_nominal',
          medium='all_patch' if m%2 else 'rigid',route='reverse' if m%4>=2 else 'forward',
          yaw_rad=float(rng.uniform(.09,.16)*side if stress else rng.uniform(-.006,.006)),
          vy_m_s=float(rng.uniform(.024,.047)*-side if stress else rng.uniform(-.007,.007)),
          hard_mu=mu,soft_mu=mu,load_kg=amp,load_offset_body_m=[.065,side*.078,.03] if stress else [0.,0.,0.],
          specimen=sample,material_log_multipliers=xdr_plan._material(sample).tolist() if stress else None,
          random_key=[SEED,i],material_source='fresh_TM02' if stress else 'reference_TM02',
          reserved_combination=stress,batch=1 if not stress else 2,quartet=1 if not stress else 2,levels={})
        if i==72 and stage=='panel':ref='pilot'
        cfg['seed']=SEED
    if stage=='cal':
        arms=[('pd9',['short_brake']),('lf',['short_brake'])]
    else:
        arms=[]
        for arm in ARMS:
            if i in PINS and arm in ('pd9','student'):continue
            cards=['hidden_hold'] if i==72 and arm in ('pd9','lf') else list(CARDS)
            arms.append((arm,cards))
    d['id']=job
    for k in ('medium','route','specimen','load_kg','load_offset_body_m'):cfg[k]=d[k]
    for k in ('panel_sha256','generator_sha256'):cfg.pop(k,None)
    cfg.update(group='J6',parent=i,protocol='P04-dev-J6-'+stage,stage=stage,reference=ref,domain=d,
               policy_seed=6201,model_seed=7661,student_seed=7651,arms=[a for a,b in arms],
               cards=CARDS,batches=arms,planned=sum(len(b)for a,b in arms),method='both-7661',
               authorization='Original B0 ownership and true force gates, same PPO, no extra veto, no direct position edit.')
    return cfg
def plan():
    panel=[spec(*k) for k in ORDER]
    assert sum(x['planned']for x in panel)==152
    return dict(seed=SEED,parents=10,new_parents=8,positions=160,new_branches=152,reused=8,
                causal_clocks='acquired packet k-1, included command k-2; extra transport age logged in ticks',
                models=ARMS,specs=panel)
def encoded():return json.dumps(plan(),sort_keys=True,separators=(',',':'),allow_nan=False).encode()
if __name__=='__main__':print(encoded().decode())
