"""T9: cross-fit a paired conditional return, followed by an event-policy update.

The archived six actions are an audit tree. Fitters see default and two random
alternatives. Assignment is identical across learned variants for each seed.
"""
from .common import *
from . import t9_motion as sim,r9_learn as base,q8_learn as q,o8_learn as old,b4_table as bt,b5_learn as event
from p09.reward import scoped
from types import SimpleNamespace
import numpy as np

def unpack(group,folder):
    item=base.unpack(group,folder)
    if item is None:return
    # Keep the zero/nonzero endpoint unchanged. Explicitly train on the amount
    # over budget and the tail of the last handover, not the host wall clock.
    for j in range(3):
        actual=[x for x in group['rows'] if x['variant'].startswith(f'p{j}_')]
        if len(actual)==1:actual=actual*6
        for k,a in enumerate(actual):
            if not a['qualified']:continue
            loss=.24*np.clip((a['slip_command']-.03)/.045,0.,1.)
            loss+=.12*min(1.,a['zone2_slip']/.24)
            item['U'][j,k]=max(.115,(1.-loss)*item['U'][j,k])
    return item

def dataset(out,ids,reader,phase):
    fn=scoped(base.dataset,sim=sim,unpack=unpack)
    t,v=fn(out,ids,reader,phase)
    eligible=t['q_valid'][...,None]
    success=t['original']>0;mask=t['keep']
    split=eligible & (mask&success).any(-1) & (mask&~success).any(-1)
    v.update(discordant=int(split.sum()),discordant_parents=int(split.any((1,2)).sum()),
             sampled_labels=int(9*t['q_valid'].sum()),audit_slots=int(18*t['q_valid'].sum()))
    return t,v

def inclusion(u,seed,k):
    check(k==2,'two alternative draws')
    x=np.random.default_rng(seed).random(u[...,1:].shape).argsort(axis=-1).argsort(axis=-1)<k
    return np.concatenate([np.ones_like(x[...,:1]),x],axis=-1)

def adjusted(pred,u,mask):
    check(mask[...,0].all() and np.all(mask.sum(-1)==3),'anchor assignment')
    return pred+np.where(mask,(u-pred)*np.array([1.,2.5,2.5,2.5,2.5,2.5]),0.)
sampling=SimpleNamespace(inclusion=inclusion,adjusted=adjusted,available=bt.available)

def train_actor(observed,values,allow,risk,kind,blind,seed,device,updates):
    # Shared weights see legal full packets and masked input during fitting.
    x=observed['X']
    sl=np.random.default_rng(seed+137).permutation(len(x))[:max(1,len(x)//3)]
    mask=x[sl].copy();mask[...,100:196]=0.
    extend=lambda u:np.concatenate((u,u[sl]))
    return event.actor(dict(X=np.concatenate((x,mask))),extend(values),extend(allow),extend(risk),
                       kind,blind,seed,device,updates)

def train(out,t,k,s,device='cuda',steps=275,updates=350):
    data=dict(t,q_pass=t['original']>0,t9=True)
    if k=='baseline':data['U']=t['prior']
    if k=='aligned':data['X']=sim.q.old.align(t['X'])
    variant={'direct':'paired','blind':'hidden'}.get(k,'physical')
    trainer=scoped(old.train,bt=sampling,event=SimpleNamespace(actor=train_actor))
    info=trainer(out,data,variant,s,device=device,steps=steps,updates=updates)
    return dict(info,view=k,calibration='default + two of five')

def permissions(t,models):
    # Same common budget. Use conservative information from paired OOF predictions.
    gates=scoped(q.gates,bt=sampling)
    init=scoped(base.permissions,prev=SimpleNamespace(gates=gates))
    pack,stats=init(dict(t,t9=True),models)
    pack['value_tnet']=pack.pop('value_rnet')
    return pack,stats

def assemble(out,t,getter):
    packed={};forecasts=[]
    for seed in sim.CFG['seeds']:
        rows={k:getter(k,seed)for k in sim.CFG['methods']}
        for k,w in rows.items():
            check(np.array_equal(w['selection'],inclusion(t['U'],seed,2)),'same assignment')
            methods={'q_'+k:dict(direct='paired',blind='hidden').get(k,'physical')}
            if k=='baseline':methods={'q_base':'physical'}
            if k=='world':methods.update(q_uncorr='uncorrected',q_ips='ips')
            for alias,name in methods.items():
                for side in ('pre_','post_'):packed.setdefault(side+alias,[]).append(w[side+name])
        forecasts.append((rows['world'],rows['blind']))
    policies={k:np.stack(a).astype('f8')for k,a in packed.items()}
    gate,detail=permissions(t,forecasts)
    check(all(np.isfinite(a).all()for a in policies.values()),'finite policy')
    f=out/'t9-policy.npz';np.savez_compressed(f,**policies,**gate)
    return dict(enabled=True,weights=sha(f),parents=t['parents'].tolist(),keys=sorted(policies),
                gates=detail,formal=False)

def validate(t,p,enabled):
    if not enabled:return base.validate(t,{},False)
    # Preserve pre/post screening parity with the R9 diagnostic and additionally
    # score T9's actual cost-penalized rank (same 0.10 / 0.025 as deployment).
    scores,diag=base.validate(t,dict(p,value_rnet=p['value_tnet']),True)
    for key,actor in [('t9','q_world'),('ips','q_ips'),('direct_guard','q_direct')]:
        rows=[]
        for n,h in zip(*np.where(t['q_valid'])):
            x=t['X'][n,h];pre=int(q.deploy.neural(p['pre_'+actor],x[0,:100],3).argmax())
            j=pre if not pre or q.sim.old.probabilities(x[0],p['value_tnet'])[pre]>=.55 else 0
            logits=q.deploy.neural(p['post_'+actor],x[j],6)
            valid=t['keep'][n,h,j];risk=t['risk'][n,h,j]
            b=int(np.where(valid,logits-4.*risk,-np.inf).argmax())
            passed=t['original'][n,h,j]>0
            rows.append(dict(parent=int(t['parents'][n]),field=int(h),method=key,requested=pre,
                        probe=j,post=b,menu=int(valid.sum()),qualified=bool(passed[b]),post0=bool(passed[0]),
                        correct_pre=bool((valid&passed).any()),utility=float(t['original'][n,h,j,b])))
        scores.extend(rows)
        diag[key]=dict(n=len(rows),qualified=sum(r['qualified']for r in rows),
                       gained=sum(r['qualified']and not r['post0']for r in rows),
                       damaged=sum(r['post0']and not r['qualified']for r in rows))
    return scores,diag
