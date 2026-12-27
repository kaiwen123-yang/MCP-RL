"""Decision value under a finite information structure, for the frozen J4 action tree.

All calculations here use the table *after* simulation. They never enter the policy,
the training gate or admission. Different parents can have different oracle rules.
"""
from itertools import product
from functools import lru_cache
import numpy as np
import json,csv
from pathlib import Path


def check(ok,why):
    if not ok:raise ValueError(why)


def partition(rows):
    """Group exact inputs before model normalization. Do not round or split signed zero."""
    a=np.asarray(rows)
    check(a.ndim==2 and len(a)>0 and np.isfinite(a).all(),'channel')
    _,idx=np.unique(a,axis=0,return_inverse=True)
    return [np.flatnonzero(idx==k)for k in range(idx.max()+1)]


def allowed(mask):
    choices=tuple(map(int,np.flatnonzero(mask)))
    return choices or (0,)


def integer_costs(risk):
    """Risk entries are binary64. Map them exactly to a common positive integer unit."""
    cells=[[float(x).as_integer_ratio() for x in row]for row in risk]
    factor=max(b for row in cells for a,b in row)
    return tuple(tuple(a*(factor//b)for a,b in row)for row in cells)


def feasible(actions,menus,costs):
    """Can shared real scores, minus the given costs, realize these winners?

    Ties use the lowest action ID, so a sufficiently small perturbation of the
    common scores suffices to get strict comparisons everywhere. With K actions
    multiply integral weights by K and add one per edge. A nonnegative cycle
    in the original strict system becomes a positive cycle, and every negative
    simple cycle remains nonpositive. No numerical tolerance is needed.
    """
    k=len(costs[0])
    edges={}
    for a,F,r in zip(actions,menus,costs):
        if a not in F:return False
        for b in F:
            if b==a:continue
            e=(b,a);w=k*(r[a]-r[b])+1
            if e not in edges or edges[e]<w:edges[e]=w
    score=[0]*k
    for _ in range(k):
        changed=False
        for (b,a),w in edges.items():
            if score[b]+w>score[a]:
                score[a]=score[b]+w
                changed=True
        if not changed:return True
    return False


@lru_cache(maxsize=512)
def possible(menus,costs):
    # Worlds with the same menu and relative risk must agree, even with ties.
    keys=[(m,tuple(r[a]-r[m[0]]for a in m)) for m,r in zip(menus,costs)]
    unique=list(dict.fromkeys(keys))
    ids=[unique.index(q)for q in keys]
    first=[keys.index(key)for key in unique]
    if len(first)==1:return tuple((a,)*len(keys)for a in menus[0])
    fm=[menus[j]for j in first];fc=[costs[j]for j in first]
    out=[]
    for trial in product(*fm):
        if feasible(trial,fm,fc):
            out.append(tuple(trial[j]for j in ids))
    check(out,'empty menu product')
    return tuple(out)


def optima(u,mask,risk):
    """Per-output unnormalized maxima under one shared vector of action scores."""
    menus=tuple(allowed(m)for m in mask)
    blind=u.sum(0).max(0)
    perfect=u.max(1).sum(0)
    constrained=sum(u[i,list(m)].max(0)for i,m in enumerate(menus))
    zero=tuple((0,)*u.shape[1]for _ in menus)
    def ceiling(costs):
        choices=np.asarray(possible(menus,costs),dtype=int)
        return u[np.arange(len(u)),choices].sum(1).max(0)
    screen=ceiling(zero)
    graded=ceiling(integer_costs(risk))
    tol=1.e-12
    check(np.all(screen<=graded+tol) and np.all(graded<=constrained+tol)
          and np.all(constrained<=perfect+tol) and np.all(blind<=perfect+tol),'response bound')
    return dict(packet=blind,screen=screen,feedback=graded,allowed=constrained,perfect=perfect)


def parent_values(x,u,v):
    """x: hidden world x prior action x feature; u: world x prior x post x target."""
    n,p,k,d=u.shape
    check(x.shape[:2]==(n,p) and x.shape[2]>=100 and v.shape==(n,p,k,8),'menu')
    check(np.isfinite(u).all()and np.isfinite(v).all()and np.isfinite(x).all(),'finite')
    check(np.all(x[:,:,:100]==x[:,0:1,:100]),'information before probe')
    pre=partition(x[:,0,:100])
    totals=[];measures=['post0','old','packet','perfect','screen','feedback','allowed','both_known']
    for g in pre:
        rows=[]
        for a in range(p):
            local=u[g,a]
            choices=dict(post0=local[:,0].sum(0),old=local.sum(0).max(0))
            for part in partition(x[g,a]):
                subset=g[part]
                best=optima(u[subset,a],v[subset,a,:,6]>.5,v[subset,a,:,7])
                for key,w in best.items():choices[key]=choices.get(key,0)+w
            choices['both_known']=choices['perfect']
            rows.append(choices)
        optimal={name:np.max([r[name]for r in rows],axis=0)for name in measures}
        optimal['both_known']=u[g].max((1,2)).sum(0)
        totals.append(rows+[optimal])
    results=[]
    for j in range(p+1):
        out={name:sum(t[j][name]for t in totals)/n for name in measures}
        out['constant']=(u.mean(0)[j].max(0)if j<p else u.mean(0).max((0,1)))
        out['prior_value']=out['old']-out['constant']
        for chain in [('constant','old'),('post0','old','packet','perfect','both_known'),('screen','feedback','allowed','perfect')]:
            for a,b in zip(chain,chain[1:]):check(np.all(out[a]<=out[b]+1e-12),'information order')
        for name,a,b in [('fresh_value','packet','old'),('remaining','perfect','packet'),
                ('all_new_information','perfect','old'),('risk_value','feedback','screen'),
                ('screen_exclusion','perfect','allowed'),('scoring_gap','allowed','feedback'),
                ('pre_gap','both_known','perfect')]:
            out[name]=out[a]-out[b]
        results.append(out)
    return results


def reduced(x,v,u):
    # Equivalence classes suffice: the bound uses no distance or material name.
    old=np.unique(x[:,0,:100],axis=0,return_inverse=True)[1]
    new=np.stack([np.unique(ch,axis=0,return_inverse=True)[1]for ch in x.transpose(1,0,2)],axis=1)
    return dict(prefix=old.tolist(),packets=new.tolist(),mask=(v[...,6]>.5).astype(int).tolist(),
                risk=v[...,7].tolist(),utility=u.tolist())


def replay(data):
    u=np.array(data['utility'],dtype='f8')
    n,p,k=u.shape
    x=np.zeros((n,p,101));x[:,:,0]=np.asarray(data['prefix'])[:,None]
    x[:,:,100]=data['packets']
    v=np.zeros((n,p,k,8))
    v[...,6]=data['mask'];v[...,7]=data['risk']
    return parent_values(x,np.stack(((u>0).astype(float),u),axis=-1),v)


def recheck(dir):
    for group in ('train','validation'):
        with (dir/(group+'-opportunity.csv')).open(encoding='utf8',newline='')as f:
            table={(int(r['parent']),r['pre'],r['metric']):r for r in csv.DictReader(f)}
        seen=set()
        with (dir/(group+'-minimal.jsonl')).open(encoding='utf8')as f:
            for line in f:
                row=json.loads(line)
                for pre,ans in zip(('natural','normal','traction','choose'),replay(row)):
                    for j,metric in enumerate(('qualified','utility')):
                        key=(row['parent'],pre,metric)
                        check(key not in seen,'duplicate parent')
                        seen.add(key)
                        check(all(abs(float(table[key][name])-z[j])<1e-12 for name,z in ans.items()),'replay')
        check(seen==set(table),'parent keys')
        print(group,len(seen)//8,'verified by compressed information structure')


def analyze(i,load_tree,ledger=None):
    records,tensors=zip(*(load_tree(i,h)for h in range(4)))
    x,y,v,u,legal,_=(np.stack(q) for q in zip(*tensors))
    check(x.shape==(4,3,199)and u.shape==(4,3,6),'J4 panel')
    for h in range(4):
        for j in range(3):
            if not legal[h,j]:check(np.ptp(u[h,j])==0.,'invalid branch')
    strict=(u>0).astype(float)
    data=np.stack((strict,u),-1)
    optimal=parent_values(x,data,v)
    if ledger is not None:
        packet=reduced(x,v,u)
        agnostic=replay(packet)
        check(all(np.allclose(agnostic[t][k],val,atol=1e-14,rtol=0.)for t,ans in enumerate(optimal)
                  for k,val in ans.items()),'lossless reduction')
        ledger.append(dict(parent=i,**packet))
    old=len(partition(x[:,0,:100]))
    effects=[];panel=[]
    for j,name in enumerate(['natural','normal','traction','choose']):
        q=optimal[j]
        for t,endpoint in enumerate(['qualified','utility']):
            effects.append(dict(parent=i,speed=records[0][0]['speed'],pre=name,metric=endpoint,
                             **{key:float(val[t])for key,val in q.items()}))
        if j==3:continue
        r=[t[6*j]for t in records]
        new=len(partition(x[:,j]))
        seen=v[:,j,:,6]>.5
        panel.append(dict(parent=i,speed=r[0]['speed'],pre=name,old_classes=old,new_classes=new,
                     more_classes=new>old,exposed=sum(bool(t.get('contact_on_strip'))for t in r),
                     eligible=int(legal[:,j].sum()),all_blocked=int((legal[:,j]&~seen.any(1)).sum()),
                     pulse=sum(int(t.get('stimulated_ticks',0))for t in r),
                     unchanged_world_action=int((np.ptp(strict[:,j],axis=-1)==0).sum()),
                     changed_before_lift=sum(int(t['distinct_before_release'])for z in records for t in z[6*j:6*j+6]),
                     on_time=sum(int(t['timed_action'])for z in records for t in z[6*j:6*j+6]),
                     count=4))
    return effects,panel

def estimates(effects):
    from .motion_stats import paired_values
    rows=[]
    for phase,measure in product(['natural','normal','traction','choose'],['qualified','utility']):
        panel=[q for q in effects if q['pre']==phase and q['metric']==measure]
        check(len(panel)==len(set(q['parent']for q in panel)),'repeated parent')
        base={q['parent']:q for q in effects if q['pre']=='natural' and q['metric']==measure}
        for key,rel in [('prior_value','constant'),('fresh_value','old'),('remaining','packet'),
                        ('risk_value','screen'),('screen_exclusion','allowed'),('scoring_gap','feedback'),
                        ('pre_gap','perfect'),('all_new_information','old')]:
            dif={q['parent']:[q[key]]for q in panel}
            rows.append(paired_values(dif,len(dif),key,phase,rel,measure))
        if phase!='natural':
            for key in ['fresh_value','packet','old','screen','feedback']:
                dif={q['parent']:[q[key]-base[q['parent']][key]]for q in panel}
                rows.append(paired_values(dif,len(dif),key,phase,'natural',measure))
    return rows


def report():
    from . import b4_table as tab
    from .motion_export import owner,write,OUT
    m,_,get=owner('j4')
    summary=get(m.END)
    for label,ids in [('train',m.TRAIN),('validation',m.VAL)]:
        effect=[];signal=[];ledger=[]
        for i in ids:
            if not get(m.entry(i))['entered']:continue
            e,s=analyze(i,tab.read_tree,ledger)
            ledger[-1]['tree_sha256']=[get(m.job(i,h))['digest']for h in range(4)]
            effect.extend(e);signal.extend(s)
        n=len(effect)//8
        check(n==summary[label]['parents'],'J4 denominator')
        if not n:continue
        for j,name in enumerate(['natural','normal','traction']):
            for metric in ['qualified','utility']:
                ref=summary[label][metric]
                rows=[v for v in effect if v['pre']==name and v['metric']==metric]
                for k,b in [('perfect','perfect'),('constant','parent')]:
                    check(abs(np.mean([v[k]for v in rows])-ref[b][j])<1.e-10,'J4 independent replay')
        write('j4/'+label+'-opportunity.csv',effect)
        write('j4/'+label+'-signatures.csv',signal)
        write('j4/'+label+'-value-pairs.csv',estimates(effect))
        with (OUT/'j4'/(label+'-minimal.jsonl')).open('w',encoding='utf8')as f:
            for rec in ledger:f.write(json.dumps(rec,separators=(',',':'),allow_nan=False)+'\n')
        print(label,n,'parent trees verified')


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--recheck',type=Path,help='run offline with a J4 results folder and NumPy')
    flags=p.parse_args()
    if flags.recheck:recheck(flags.recheck)
    else:report()
