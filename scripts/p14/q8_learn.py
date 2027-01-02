"""Training views use measured branches from the new training parents only."""
from .common import *
from . import q8_motion as sim,p8_learn as prior,o8_learn as old,b4_table as bt,z5_policy as deploy
import numpy as np

def unpack(g,folder):
    z=prior.unpack(g,folder)
    if z is None:return
    base=z['U'].copy()
    # Delay after the scheduled transfer until both next feet pass the independent
    # three-sample check; missing contact is right-censored at termination.
    for j in range(3):
        arms=[v for v in g['rows']if v['variant'].startswith('p'+str(j)+'_')]
        if len(arms)==1:arms=arms*6
        for k,a in enumerate(arms):
            f=folder/(a['variant']+'-q8.npz')
            check(sha(f)==a['q8_trace'],'handover targets')
            with np.load(f)as v:turns=v['transfers']
            debt=turns[:,5].clip(0.,.12)
            z['U'][j,k]*=1.-.20*min(1.,a['early_debt_s']/.060)
            if not a['qualified']:
                # Even an all-failed fork may teach which choice gives the other pair
                # time to take load. This bounded training target is never a pass.
                punctual=float(np.sum(turns[:4,7]))/4.
                survival=np.clip((a['actual_T']-.002*max(0,a['decision']))/1.2,0.,1.)
                z['U'][j,k]=.08*punctual+.02*survival
            # Replace the depth auxiliary slot with normalized transfer delay.
            for slot,end in enumerate([1,2,4,8,13,len(debt)]):
                z['Y'][j,k,slot,9]=.015*float(np.max(debt[:end],initial=0.))/.12
    z['prior']=base
    return z

def dataset(out,ids,reader,validation=False):
    ids=list(ids)
    shapes={'X':(3,199),'Y':(3,6,6,10),'U':(3,6),'original':(3,6),'prior':(3,6),'keep':(3,6),'risk':(3,6),'L':(3,)}
    t={k:np.zeros((len(ids),4,*shape),dtype=bool if k in ['L','keep']else 'f8')for k,shape in shapes.items()}
    t['keep'][...,0]=True
    valid=np.zeros((len(ids),4),bool);phase=np.zeros_like(valid,dtype=int)
    states=[];missing=[];absent=[];bad=0;turns=0;physical=0;hist=[]
    for n,i in enumerate(ids):
        info,path=reader(i)
        if not info['entered']:absent.append(i);continue
        check(info['state']==sha(path/'integration.npz')and info['state']not in states,'independent branch parent')
        states.append(info['state'])
        for h,g in enumerate(info['groups']):
            check(g['parent']==i and g['field']==h,'assignment')
            physical+=g['physical'];bad+=sum(not a['numerical_ok']for a in g['rows'])
            z=unpack(g,path/('field-'+str(h)))
            if z is None:
                missing.append([i,h,g['rows'][0]['stop']]);continue
            valid[n,h]=True;phase[n,h]=g['mission']['phase']
            turns+=int(g['mission']['route']==1)
            a=g['rows'][0]
            hist.append([i,h,a['watch'],a['phase'],a['bend'],a['trigger_window'],a['armed_tick'],a['event']])
            for k in shapes:t[k][n,h]=z[k]
    t.update(parents=np.array(ids),q_valid=valid,phase=phase)
    legal=t['L'][valid];eligible=valid[...,None]&t['L']
    # Decide whether it is worth fitting using the old score only.
    u=t['prior'];free=t['keep']
    check(np.isfinite(t['U']).all()and np.all(t['U'][t['original']==0.]<=.10000001)
          and np.all(t['U'][t['original']>0.]>.10),'credit cannot outrank success')
    check(np.isfinite(u).all()and np.isfinite(t['Y']).all()and np.array_equal(u>0,t['original']>0),'label check')
    delta=np.where(free,u,-1.).max(-1)-np.where(free,u,2.).min(-1)
    spread=float(delta[eligible].mean())if eligible.any()else 0.
    sides=[int((t['X'][valid][:,0,99]==k).sum())for k in [0,1]]
    margin=float(legal.mean())if len(legal)else 0.
    g=sim.CFG['eligibility'];parents=int(valid.any(1).sum())
    enabled=bool(not bad and parents>=g['minimum_parents']and min(sides)>=g['min_each_diagonal']
                  and margin>=g['legal']and spread>=g['spread']and turns>=g['min_turn'])
    file=out/'set.npz';np.savez_compressed(file,**t)
    v=dict(enabled=enabled if not validation else None,formal=False,digest=sha(file),states=states,parents=ids,
        reached_parents=parents,assigned=int(valid.size),observed=int(valid.sum()),active_sides=sides,turn_conditions=turns,
        labels_assigned=int(6*valid.sum()),legal=margin,branches=physical,invalid=bad,missing=missing,no_entry=absent,
        mean_legal_spread=spread,events=hist)
    return t,v

def train(out,t,key,seed,device='cuda',steps=210,updates=280):
    # In every arm the assignment sampler has the same seed and two-of-six budget.
    data=dict(t,q_pass=t['original']>0)
    if key=='baseline':data['U']=t['prior']
    if key=='aligned':data['X']=sim.old.align(t['X'])
    variant={'direct':'paired','blind':'hidden'}.get(key,'physical')
    return dict(old.train(out,data,variant,seed,device=device,steps=steps,updates=updates),view=key)

def gates(t,models):
    """OOF action values, with labels corrected only on sampled actions.
    No realized response or actual feasible menu appears in gate inputs."""
    valid=t['q_valid'];x=sim.old.align(t['X'][valid][:,0,:100])
    y=t['U'][valid];allowed=t['keep'][valid]
    off=[];masked=[]
    for exposed,blind in models:
        selected=exposed['selection'][valid]
        check(np.array_equal(selected,blind['selection'][valid])and np.array_equal(exposed['folds'],blind['folds']),'paired folds')
        visible=exposed['prediction'][valid];hidden=blind['prediction'][valid]
        check(np.all(selected.sum(-1)==(3 if t.get('t9',False) else 2)),'logged support')
        adjusted=bt.adjusted(visible,np.where(selected,y,0.),selected)
        def pick(pred):
            b=np.where(allowed,pred,-1.).argmax(-1)
            return np.take_along_axis(adjusted,b[...,None],-1)[...,0]
        off.append(pick(visible));masked.append(pick(hidden))
    extra=np.mean(np.asarray(off)-np.asarray(masked),axis=0)
    mechanical=np.mean(masked,axis=0)
    info=extra-extra[:,:1];mech=mechanical-mechanical[:,:1]
    price=np.asarray(sim.CFG['probe_prices'])
    usable=((allowed.sum(-1)>1)&t['L'][valid]).astype(float)
    mu=x.mean(0);sd=x.std(0).clip(.0002)
    z=np.column_stack([np.clip((x-mu)/sd,-5.,5.),np.ones(len(x))])
    ridge=z.T@z+np.diag(np.r_[np.full(100,32.),.01])
    def fit(y):
        return np.linalg.solve(ridge,z.T@y).T
    # Encode the utility threshold as a logit for the shared 503-parameter ABI.
    # This is a score, not a calibrated probability. A score of .55 breaks even.
    offset=np.log(.55/.45)
    out={};details={}
    for name,series in [('info',info),('mech',mech),('net',info+mech),('qmenu',usable)]:
        coef=fit(series)
        estimate=z@coef.T
        if name=='qmenu':
            score=estimate-.55;bias=np.full(3,.55)
        else:
            score=estimate-price;bias=price
        coef[:,-1]-=bias
        coef*=8.;coef[:,-1]+=offset
        w=np.r_[mu,sd,coef.ravel()]
        check(np.isfinite(w).all() and np.allclose(sim.old.probabilities(x[0],w),
             1./(1.+np.exp(-np.clip(score[0]*8.+offset,-30.,30.)))),'gate packing')
        out['value_'+name]=w
        details[name]=dict(training_mean=series.mean(0).tolist(),accepted=(score>=0).sum(0).tolist())
    return out,details

def assemble(out,t,getter):
    packed={};forecasts=[]
    for seed in sim.CFG['seeds']:
        rows={k:getter(k,seed)for k in sim.CFG['methods']}
        for key,w in rows.items():
            check(np.array_equal(w['selection'],bt.inclusion(t['U'],seed,2)),'same assignment budget')
            names={'q_'+key:dict(direct='paired',blind='hidden').get(key,'physical')}
            if key=='baseline':names={'q_base':'physical'}
            if key=='world':names.update(q_visible='seen',q_uncorr='uncorrected')
            for alias,orig in names.items():
                for slot in ['pre_','post_']:
                    packed.setdefault(slot+alias,[]).append(w[slot+orig])
        forecasts.append((rows['world'],rows['blind']))
    pack={k:np.stack(v).astype('f8')for k,v in packed.items()}
    check(len(pack)==14 and all(len(v)==6 and np.isfinite(v).all()for v in pack.values()),'all actor files')
    permissions,diag=gates(t,forecasts)
    file=out/'q8-policy.npz';np.savez_compressed(file,**pack,**permissions)
    return dict(enabled=True,weights=sha(file),keys=sorted(pack),parents=t['parents'].tolist(),gates=diag,formal=False)

def validate(t,p,enabled):
    out=[]
    names=['later','q_world','q_direct','q_aligned','q_uncorr','q_base','net','mech','info','qmenu']if enabled else ['later']
    for n,i in enumerate(t['parents']):
        for h in range(4):
            if not t['q_valid'][n,h]:continue
            x=t['X'][n,h];u=t['U'][n,h];allow=t['keep'][n,h]
            for k in names:
                gated='value_'+k in p;policy='q_world'if gated else k
                obs=sim.old.align(x)if k=='q_aligned'else x
                j=int(deploy.neural(p['pre_'+policy],obs[0,:100],3).argmax())
                request=j
                if gated and j and sim.old.probabilities(x[0],p['value_'+k])[j]<.55:j=0
                logits=deploy.neural(p['post_'+policy],obs[j],6)
                b=int(np.where(allow[j],logits,-np.inf).argmax())
                out.append(dict(parent=int(i),field=h,method=k,requested=request,selected=b,probe=j,
                   legal=bool(t['L'][n,h,j]),watch=int(x[0,99]),qualified=bool(t['original'][n,h,j,b]>0),utility=float(t['original'][n,h,j,b]),training_score=float(u[j,b]),
                   regret=float(u[j,allow[j]].max()-u[j,b])))
    return out
