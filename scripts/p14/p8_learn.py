"""P8. Retain one training condition per source state and world. No validation fitting."""
from .common import *
from . import p8_motion as sim,o8_learn as old,b4_table as bt,z5_policy
import numpy as np

def unpack(g,path):
    """A closed menu is observed once. It supplies no comparison among six post-actions."""
    f=path/'trace.npz';check(sha(f)==g['digest'],'branch file')
    if not g['reached']:return None
    with np.load(f)as z:x,y=z['events'],z['y']
    rows=g['rows']
    out={k:[] for k in ('X','Y','U','L','keep','risk','original')}
    for j in range(3):
        ix=[k for k,a in enumerate(rows)if a['variant'].startswith('p'+str(j)+'_')]
        first=ix[0];r=x[first];opening=bool(r[252])
        check(len(ix)==(6 if opening else 1)and int(r[250])==sim.plant.core.PRE[j],'branch slots')
        if opening:check(x[ix,254].tolist()==list(range(6)),'post label')
        else:ix=ix*6
        vals=np.asarray([rows[k]['utility']for k in ix])
        slip=np.asarray([rows[k]['slip_per_m']for k in ix])
        joint=np.asarray([rows[k]['joint_margin']for k in ix])
        pen=.16*np.clip((slip-.03)/.07,0.,1.)+.10*np.clip((.07-joint)/.07,0.,1.)
        screen=r[200:248].reshape(6,8)
        keep=screen[:,6]>.5;keep[0]=True
        if not opening:keep[1:]=False
        for key,v in zip(out,[r[:199],y[ix],vals*(1.-pen),opening,keep,screen[:,7],vals]):out[key].append(v)
    z={k:np.stack(v)for k,v in out.items()}
    check(np.all(z['X'][:,:100]==z['X'][0,:100]),'menu information before pulse')
    return z

def predictor(t):
    """Estimate P(two or more actions available | pre-pulse packet, proposed pulse)."""
    x=sim.align(t['X'][:,:,0,:100]).reshape(-1,100).astype(float)
    y=((t['keep'].sum(-1)>1)&t['L']).reshape(-1,3).astype(float)
    def solve(u):
        mu=x[u].mean(0);sd=x[u].std(0).clip(.0002)
        z=np.column_stack([np.clip((x-mu)/sd,-5.,5.),np.ones(len(x))])
        design=z[u];coef=[];predict=[]
        for label in y.T:
            b=np.zeros(101)
            for _ in range(18):
                p=1./(1.+np.exp(-np.clip(design@b,-30.,30.)))
                reg=np.r_[np.full(100,4.),.2]
                h=design.T@((p*(1.-p))[:,None]*design)+np.diag(reg)
                delta=np.linalg.solve(h,design.T@(p-label[u])+reg*b)
                b-=delta
                if abs(delta).max()<1.e-8:break
            coef.extend(b);predict.append(1./(1.+np.exp(-np.clip(z@b,-30.,30.))))
        return np.r_[mu,sd,coef],np.array(predict).T
    groups=np.repeat(np.random.default_rng(1229071).permutation(len(t['parents']))%4,4)
    oof=np.zeros_like(y)
    for k in range(4):
        _,p=solve(groups!=k);oof[groups==k]=p[groups==k]
    w,p=solve(np.ones(len(x),bool))
    check(np.isfinite(w).all()and np.isfinite(oof).all()and w.shape==(503,),'gate calibration')
    check(np.allclose(sim.probabilities(x[0],w),p[0]),'deployment gate')
    retain=oof>=sim.CFG['gate_threshold']
    return w,dict(open_counts=y.sum(0).tolist(),oof_brier=((oof-y)**2).mean(0).tolist(),
                  rejected= (~retain).sum(0).tolist(),false_reject=((~retain)&(y>0)).sum(0).tolist(),
                  missed_lock=(retain&(y==0)).sum(0).tolist(),events=len(x))

def dataset(out,ids,getfield,validation=False):
    t=sim.oldset()
    prior=sim.prior('gate')[0]
    keyset=('X','U','Y','L','keep','risk','original')
    if validation:
        t={k:np.zeros((len(ids),*t[k].shape[1:]),dtype=t[k].dtype)for k in keyset}
        t['parents']=np.asarray(ids)
    mask=np.zeros((len(ids),4),bool);count=0;seen=[];invalid=0;absent=[];missing=[];actual=0
    for n,i in enumerate(ids):
        if not validation and i not in sim.LATE:continue
        a,path=getfield(i)
        if not a['entered']:
            check(validation,'training source');absent.append(i);continue
        if validation:check(a['state']not in prior['states'],'train-validation disjoint')
        else:check(prior['states'][n]==a['state']and t['parents'][n]==i,'donor order')
        check(a['state'] not in seen and len(a['groups'])==4,'independent parent')
        seen.append(a['state'])
        for h,g in enumerate(a['groups']):
            check(g['parent']==i and g['field']==h and g['skip']==sim.skip(i),'source assignment')
            actual+=g['physical'];invalid+=sum(not r['numerical_ok']for r in g['rows'])
            u=unpack(g,path/('field-'+str(h)))
            if u is None:
                missing.append([i,h,g['rows'][0]['stop']]);continue
            mask[n,h]=True
            for key in keyset:t[key][n,h]=u[key]
            count+=1
    check(all(np.isfinite(v).all()for v in t.values())and np.array_equal(t['U']>0,t['original']>0),'dataset audit')
    # Missing late train cells keep their own signed first event. Held-out misses stay missing.
    t['new_state']=mask
    watch=t['X'][:,:,0,99].astype(int)
    valid=t['L'][mask]
    leg=float(valid.mean())if valid.size else 0.
    viable=t['keep']&t['L'][...,None]
    spread=np.maximum(0,np.where(viable,t['U'],-1.).max(-1)-np.where(viable,t['U'],2.).min(-1))
    span=float(spread[mask].mean())if count else 0.
    count_side=[int((watch[mask]==j).sum())for j in [0,1]]
    a=sim.CFG['requirements']
    enabled=bool(not invalid and int(mask.any(1).sum())>=a['min_later_parents'] and
                 min(count_side)>=a['min_each_watch']and leg>=a['min_legality']and span>=a['mean_legal_spread'])
    info=dict(validation=validation,enabled=enabled if not validation else None,parents=list(map(int,ids)),states=seen,
              targeted=len(seen)*4,observed=count,missing=missing,no_entry=absent,actual_branches=actual,invalid=invalid,
              new_watch=count_side,late_parents=int(mask.any(1).sum()),legal=leg,mean_legal_spread=span,formal=False)
    if not validation:
        t['opportunity'],info['opportunity']=predictor(t)
        check(len(t['parents'])==96 and len(seen)==len(sim.LATE),'paired donor count')
    f=out/'set.npz';np.savez_compressed(f,**t)
    info['digest']=sha(f)
    return t,info

def train(out,t,key,seed,device='cuda',steps=210,updates=280):
    # The unchanged first/raw corner is the verified O8 physical actor, not another fit.
    data=sim.oldset()if key=='mirror'else dict(t)
    if key!='later':data['X']=sim.align(data['X'])
    algorithm={'direct8':'paired','masked8':'hidden'}.get(key,'physical')
    result=old.train(out,data,algorithm,seed,device=device,steps=steps,updates=updates)
    result.update(training_view=key,canonical=key!='later',coverage=key!='mirror')
    return result

def assemble(out,t,getter):
    packed={}
    for seed in sim.CFG['seeds']:
        for key in sim.CFG['variants']:
            w=getter(key,seed)
            check(np.array_equal(w['selection'],bt.inclusion(t['U'],seed,2)),'same label indices')
            base={'direct8':'paired','masked8':'hidden'}.get(key,'physical')
            arms={key:base}
            if key=='unified':arms.update(uncorr8='uncorrected',visible8='seen')
            for name,kind in arms.items():
                for stage in ['pre_','post_']:
                    packed.setdefault(stage+name,[]).append(w[stage+kind])
    data={k:np.stack(v).astype('f8')for k,v in packed.items()}
    check(len(data)==14 and all(len(w)==6 and np.isfinite(w).all()for w in data.values()),'paired fit')
    f=out/'policy.npz';np.savez_compressed(f,opportunity=t['opportunity'],**data)
    return dict(enabled=True,weights=sha(f),formal=False,keys=sorted(data),source=sim.ORIGIN,parents=t['parents'].tolist())

def score(t,pack,enabled):
    rows=[]
    for n,i in enumerate(t['parents']):
        for h in range(4):
            if not t['new_state'][n,h]:continue
            for name in (['physical','mirror','later','unified','direct8','uncorr8','gated'] if enabled else ['physical']):
                model='unified' if name=='gated'else name
                x=t['X'][n,h]
                canon=name not in ('physical','later')
                features=sim.align(x)if canon else x
                prob=sim.probabilities(x[0],pack['opportunity'])
                logits=z5_policy.neural(pack['pre_'+model],features[0,:100],3)
                j=int(logits.argmax())
                if name=='gated' and j and prob[j]<sim.CFG['gate_threshold']:j=0
                y=z5_policy.neural(pack['post_'+model],features[j],6)
                allow=t['keep'][n,h,j]
                u=t['U'][n,h,j]
                sel=int(np.where(allow,y,-np.inf).argmax())
                target=(t['keep'][n,h].sum(1)>1)&t['L'][n,h]
                rows.append(dict(parent=int(i),field=h,method=name,watch=int(x[0,99]),probe=j,selected=sel,
                      can_choose=bool(target[j]),brier=float(np.mean((prob-target)**2)),legal=bool(t['L'][n,h,j]),
                      qualified=bool(u[sel]>0),utility=float(u[sel]),regret=float(u[allow].max()-u[sel])))
    return rows
