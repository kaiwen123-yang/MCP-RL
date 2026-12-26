"""Exact loss identities for the deployed Z action on its complete finite Z2 table."""
from .report_round import *
def split(U,choice,outcome):
    if U.ndim!=4 or not np.isfinite(U).all() or U.min()<0 or U.max()>1:raise ValueError('unit table')
    n,w,m,k=U.shape
    if not (outcome.shape==choice.shape==(n,w)):raise ValueError('axis')
    if not np.array_equal(choice,np.broadcast_to(choice[:,:1],choice.shape)):raise ValueError('unequal pre-contact choice')
    if choice.min()<0 or choice.max()>=m or outcome.min()<0 or outcome.max()>=k:raise ValueError('invalid choice')
    rows=np.arange(n)[:,None];cols=np.arange(w)[None,:]
    actual=U[rows,cols,choice,outcome]
    best_actual_pre=U[rows,cols,choice].max(-1)
    oracle=U.max(axis=(2,3))
    full=oracle.mean(1)
    after=U.max(-1).mean(1).max(1)
    known=U.mean(1).max((1,2))
    current=best_actual_pre.mean(1);score=actual.mean(1)
    gap=dict(all_candidates=1-full,prior_information=full-after,
        pre_optimization=after-current,continuation=current-score)
    if min(float(t.min())for t in gap.values())<-1.e-10:raise ValueError('non-nested choices')
    np.testing.assert_allclose(sum(gap.values()),1-score,atol=1.e-12)
    return dict(value=score,actual_pre_ceiling=current,after_ceiling=after,before_ceiling=full,
                known_parent=known,value_of_packet=after-known,**gap)
def run():
    d=DEST/'z2'
    rows=list(csv.DictReader((DEST/'z'/'trials.csv').open()))
    arms=list(csv.DictReader((d/'trials.csv').open()))
    idx=lambda r:(int(r['parent']),int(r['field']),int(r['pre']),int(r['post']))
    bank={idx(a):a for a in arms}
    check(len(bank)==len(arms)==1728,'bank')
    table=np.array([float(bank[k]['utility'])for k in sorted(bank)]).reshape(24,4,3,6)
    report={};details=[]
    for mode in ('M','fixed','ips','constant','direct','first','multi','screen','return'):
        selected=sorted([a for a in rows if a['name']==mode],key=idx)
        check(len(selected)==96 and len(set(idx(a)[:2]for a in selected))==96,'coverage')
        for a in selected:
            ref=bank[idx(a)]
            check(a['valid_slot']=='True'and all(a[k]==ref[k]for k in ('ctrl_hash','qualified','utility','decision_prefix','ticks')),'same realized branch')
        prep=np.array([int(a['pre'])for a in selected]).reshape(24,4)
        action=np.array([int(a['post'])for a in selected]).reshape(24,4)
        for label,x in [('strict',(table>0).astype(float)),('utility',table)]:
            stats=split(x,prep,action)
            report[mode+'_'+label]={k:dict(total_in_96=float(u.sum()*4),parent_delta=difference(u))for k,u in stats.items()}
            for j in range(24):
                details.append(dict(parent=16424+j,method=mode,metric=label,
                      **{name:float(v[j])*4 for name,v in stats.items()}))
    write(d/'gap.json',report);save_csv(d/'gap_by_parent.csv',details)
    for label in ('M','fixed','multi','screen','return'):
        print(label,[(k,round(v['total_in_96'],3))for k,v in report[label+'_strict'].items() if k in ('value','all_candidates','prior_information','pre_optimization','continuation')])
if __name__=='__main__':run()
