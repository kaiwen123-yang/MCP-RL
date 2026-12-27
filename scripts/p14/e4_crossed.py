"""Crossed resampling diagnostic for E4. Three seeds do not give a calibrated training distribution."""
from .common import check
from .motion_export import OUT,write
import numpy as np,csv,itertools
from collections import defaultdict


def joined(x,R=20000,base=20261227):
    """Rows index paired seeds, columns index physical parents, cells already average over terrain."""
    s,p=x.shape
    check(np.isfinite(x).all()and s>=2 and p>=2,'paired matrix')
    mean=float(x.mean())
    a=x.mean(1)-mean;b=x.mean(0)-mean
    c=x-mean-a[:,None]-b[None,:]
    check(np.allclose(c.sum(0),0.)and np.allclose(c.sum(1),0.),'centering')
    var_s=float((a@a)/s**2)
    var_p=float((b@b)/p**2)
    var_x=float(np.sum(c**2)/(s*p)**2)
    rng=np.random.default_rng(base)
    si=rng.integers(s,size=(R,s));pi=rng.integers(p,size=(R,p))
    estimates=[];fixed=[]
    for j in range(0,R,1000):
        r=slice(j,j+1000)
        estimates.extend(x[si[r,:,None],pi[r,None,:]].mean((1,2)))
        fixed.extend(x[:,pi[r]].mean((0,2)))
    lo,hi=map(float,np.quantile(estimates,[.025,.975]))
    p0,p1=map(float,np.quantile(fixed,[.025,.975]))
    return dict(mean=mean,parent_low=p0,parent_high=p1,crossed_low=lo,crossed_high=hi,
                share_parent_se=var_p**.5,share_seed_se=var_s**.5,share_interaction_se=var_x**.5,
                crossed_se_exact=(var_s+var_p+var_x)**.5,crossed_se_sample=float(np.std(estimates)),
                seed_means=x.mean(1).tolist(),parents=p,seeds=s,draws=R)


def group(rows,variant,reference,metric):
    cells=defaultdict(dict)
    for r in rows:
        if r['variant']!=variant or r['mode']not in ['forecast',reference]:continue
        k=tuple(r[k]for k in ['parent','slot','seed','source_sha256'])
        check(r['mode']not in cells[k]and r[metric]!='','identity')
        cells[k][r['mode']]=float(r[metric])
    buckets=defaultdict(list)
    for (i,slot,seed,sha),pair in cells.items():
        check(len(pair)==2,'paired intervention')
        buckets[seed,i].append(pair['forecast']-pair[reference])
    si=sorted({s for s,p in buckets})
    ids=sorted({p for s,p in buckets})
    check(len(ids)==32 and len(si)==3 and len(buckets)==96 and
          all(len(w)==12 for w in buckets.values()),'design')
    x=np.array([[np.mean(buckets[s,p]) for p in ids]for s in si])
    return dict(controller=variant,reference=reference,metric=metric,seed_ids=si,**joined(x))


def main():
    with (OUT/'e4/transfer.csv').open()as f:rows=list(csv.DictReader(f))
    with (OUT/'e4/paired.csv').open()as f:
        prior={(p['block'],p['reference'],p['metric']):float(p['mean']) for p in
               csv.DictReader(f)if p['arm']=='forecast'}
    out=[]
    for v,q in itertools.product(['no_veto','archive'],['history','instant','shuffle','grouped','rigid']):
        metrics=['load_pred','v_pred','z_pred','brier']
        if q in ['shuffle','grouped','rigid']:metrics+=['load20_rmse','slip80_log_rmse']
        for k in metrics:
            r=group(rows,v,q,k)
            check(abs(prior[v+'/all',q,k]-r['mean'])<1.e-10,'original estimate')
            out.append(r)
    write('e4/crossed.csv',out)
    print('paired across parent and seed',len(out))


if __name__=='__main__':main()
