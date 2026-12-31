"""R9 training. New development branches only. No closed-loop or audit labels enter fitting."""
from .common import *
from . import q8_learn as prev,r9_motion as sim
from p09.reward import scoped
import numpy as np

def unpack(group,folder):
    v=prev.unpack(group,folder)
    if v is None:return
    # Repeated transfer debt, command rank and excessive slip all matter; a
    # default action pays no change cost. Do not look up a withheld counterfactual.
    for j in range(3):
        arms=[r for r in group['rows']if r['variant'].startswith('p'+str(j)+'_')]
        if len(arms)==1:arms=arms*6
        for h,r in enumerate(arms):
            f=folder/(r['variant']+'-r9.npz')
            check(sha(f)==r['r9_trace'],'intervention identity')
            with np.load(f)as raw:
                z=raw['prep']
            check(len(z)==r['ticks'],'response samples')
            t=max(0,r['decision'])
            # A time integral over measured physical seconds, not repeated event labels.
            exposure=.002*np.clip(-z[t:,6]/.10,0.,1.).sum()
            if v['original'][j,h]>0:
                factor=1.-.06*min(1.,exposure/.30)-.025*(h!=0)-.05*(not r['low_slip'])
                v['U'][j,h]*=factor
            else:
                v['U'][j,h]*=.75
    return v

def opportunity(t,reader):
    valid=t['q_valid'];legal=t['keep'];passed=t['original']>0
    # All counts are collapsed at the original entry. Distinguish duplicate
    # controller commands from genuinely different outcomes on the same prefix.
    diverse=set();rescue=set();retention=set();verified=0
    for n,parent in enumerate(t['parents']):
        i=int(parent)
        if not valid[n].any():continue
        info,_=reader(i)
        for h in np.flatnonzero(valid[n]):
            g=info['groups'][h]
            for j in range(3):
                arms=[a for a in g['rows']if a['variant'].startswith('p'+str(j)+'_')]
                if len(arms)!=6:continue
                idx=np.flatnonzero(legal[n,h,j])
                hashes={arms[k]['ctrl_hash'] for k in idx}
                if len(hashes)<2:continue
                diverse.add(i);verified+=1
                ok=passed[n,h,j,idx]
                if not ok[0] and ok.any():rescue.add(i)
                if ok[0] and not ok.all():retention.add(i)
    p=(legal&passed).any((2,3))
    return dict(reached_parents=int(valid.any(1).sum()),diverse=len(diverse),rescue=len(rescue),
        retention=len(retention),different_menus=verified,passed_if_known=int((valid&p).sum()),
        screened_out=int((valid&~p&passed.any((2,3))).sum()),
        none_pass=int((valid&~passed.any((2,3))).sum()),default=int((valid&passed[:,:,0,0]).sum()),
        only_one=int((legal[valid].sum(-1)==1).sum()),condition_count=int(valid.sum()))

def dataset(out,ids,reader,phase):
    create=scoped(prev.dataset,sim=sim,unpack=unpack)
    t,meta=create(out,ids,reader,phase=='validation')
    o=opportunity(t,reader);meta['opportunity']=o
    if phase!='validation':
        minima=sim.CFG['coverage'][phase]
        reasons=[k for k,v in minima.items()if o[k]<v]
        if meta['invalid'] or meta['legal']<.85:reasons.append('numerical or clock')
        if phase=='train' and not meta['enabled']:reasons.append('original Q8 gate')
        meta.update(enabled=not reasons,failed_gate=reasons)
    return t,meta

def train(out,t,k,s):
    return prev.train(out,t,k,s,steps=240,updates=320)

def permissions(t,models):
    # Combine two *pre*-observation regressions in their common normalized
    # basis. A lack of alternatives charges an extra 0.04 in return units.
    p,details=prev.gates(t,models)
    net=p['value_net'];menu=p['value_qmenu']
    check(np.array_equal(net[:200],menu[:200]),'shared opportunity inputs')
    out=net.copy()
    w=out[200:].reshape(3,101);u=menu[200:].reshape(3,101)
    # menu_logit = 8*(predicted_share - .55) + logit(.55)
    w[1:]+=.04*u[1:]
    w[1:,-1]-=.04*(8*.45+np.log(.55/.45))
    p['value_rnet']=out
    details['preservation_charge']=.04
    return p,details

def assemble(out,t,getter):
    init=scoped(prev.assemble,sim=sim,gates=permissions)
    result=init(out,t,getter)
    source=out/'q8-policy.npz';dest=out/'r9-policy.npz'
    source.rename(dest)
    return result

def validate(t,p,enabled):
    # k=0 is always the protected fallback. Use the exact masks of the new
    # response menu; do not treat a Q8 policy as trained on R9 actions.
    rows=[];counts={}
    for n,parent in enumerate(t['parents']):
        for h in np.flatnonzero(t['q_valid'][n]):
            x=t['X'][n,h];allow=t['keep'][n,h];passed=t['original'][n,h]>0
            for key in (['rnet','net','q_world','q_direct','q_uncorr','q_base','q_aligned','qmenu','info','mech']if enabled else [])+['default']:
                j=b=requested=0
                if key!='default':
                    gated='value_'+key in p;name='q_world' if gated else key
                    features=prev.sim.old.align(x) if key=='q_aligned'else x
                    requested=j=int(prev.deploy.neural(p['pre_'+name],features[0,:100],3).argmax())
                    if gated and j and prev.sim.old.probabilities(x[0],p['value_'+key])[j]<.55:j=0
                    logits=prev.deploy.neural(p['post_'+name],features[j],6)
                    b=int(np.where(allow[j],logits,-np.inf).argmax())
                r=dict(parent=int(parent),field=int(h),method=key,requested=requested,probe=j,post=b,
                    menu=int(allow[j].sum()),physical=bool(passed.any()),feasible=bool((passed&allow).any()),
                    correct_pre=bool((passed[j]&allow[j]).any()),post0=bool(passed[j,0]),
                    qualified=bool(passed[j,b]),utility=float(t['original'][n,h,j,b]))
                rows.append(r)
                d=counts.setdefault(key,dict(n=0,qualified=0,gained=0,damaged=0))
                d['n']+=1;d['qualified']+=int(r['qualified'])
                d['gained']+=int(r['qualified']and not r['post0'])
                d['damaged']+=int(r['post0']and not r['qualified'])
    return rows,counts
