"""Read original W2 and W3 releases. Diagnose which load sample failed before an issued release."""
from .common import *
from . import motion_export as folder, d4, w2, w3
import numpy as np
from collections import Counter


def profile(owner,i,key):
    lane=owner.LABEL[-2:]
    row=d4.signed(lane,key)
    hits=[];summary=[]
    for r in row['rows']:
        if owner is w3 and i not in w3.TEST:continue
        path=d4.path(lane)/key/(r['key']+'.npz')
        check(sha(path)==r['trajectory_sha256'],'trajectory hash')
        with np.load(path)as z:
            load=z['loads'].astype('f8');lifts=z['lifts'];s=z['history'];a=z['estimate'];event=z['events']
        times=lifts[:,0].astype(int)
        if not len(times):
            summary.append(dict(panel=lane,parent=i,job=key,variant=r['variant'],key=r['key'],n=0,bad=0))
            continue
        f=lifts[:,1].astype(int)
        check(np.array_equal(f,s[times,2])and np.array_equal(times,np.flatnonzero(event[:,1])),'diag')
        hist=times[:,None]-np.array([2,1,0])
        pair=np.c_[f,3-f]
        arr=load[hist[:,:,None],pair[:,None,:]]
        estimated=a[hist[:,:,None],4+pair[:,None,:]].astype('f8')
        actual=arr.min(2)>=.1*149.17486248
        total=arr[:,-1,:].sum(1)>=.65*149.17486248
        y=actual.all(1)&total;bad=~y
        check(np.array_equal(y,lifts[:,7])and int(bad.sum())==r['unverified_lifts'],'truth')
        network=int(s[0,0])==4
        v=s[hist,4+f[:,None]]
        threshold=s[times,1][:,None]
        # Extra persistence is a local counterfactual rejection only. It does not
        # describe future sensor data or authorize an early/late release.
        older=np.any(v[:,:2]<threshold,axis=1) if network else np.zeros(len(y),bool)
        prev=(v[:,1]<threshold[:,0]) if network else np.zeros(len(y),bool)
        now=actual[:,-1]&total
        crit=np.any(arr.min(2)==0,axis=1)
        diag=dict(panel=lane,job=key,parent=i,variant=r['variant'],key=r['key'],speed=r['speed'],
                  surface=r.get('profile',r.get('setting')),network=network)
        summary.append(dict(**diag,n=len(y),bad=int(bad.sum()),earlier_only=int(sum(now&bad)),
           now_bad=int((~now).sum()),zero=int(sum(crit&bad)),pair_sum_bad=int((~total).sum()),
           lag1_harm=int(sum(y&prev)),lag1_caught=int(sum(bad&prev)),
           lag2_harm=int(sum(y&older)),lag2_caught=int(sum(bad&older))))
        for h in np.flatnonzero(bad):
            hits.append(dict(**diag,tick=int(times[h]),kept=pair[h].tolist(),
                forces=arr[h].round(6).tolist(),estimated=estimated[h].round(6).tolist(),
                history_score=v[h].astype(float).round(7).tolist()if network else None,
                failed_samples=(~actual[h]).tolist(),combined=bool(total[h]),
                earlier_only=bool(now[h]),zero=bool(crit[h]),previous_low=bool(prev[h])))
    return hits,summary


def main():
    rows=[];answers=[]
    for m,ids in [(w2,w2.IDS),(w3,list(w3.TEST))]:
        for i in ids:
            for key in ([m.job(i,k)for k in range(2)]if m==w2 else [m.job(i)]):
                a,b=profile(m,i,key);rows.extend(a);answers.extend(b)
    check(len(answers)==6528,'all evaluation paths')
    summary=[]
    for lane,arm in sorted(set((r['panel'],r['variant'])for r in answers)):
        q=[r for r in answers if r['panel']==lane and r['variant']==arm]
        summary.append(dict(lane=lane,arm=arm,parents=len({x['parent']for x in q}),routes=len(q),
             **{k:sum(r.get(k,0)for r in q) for k in 'n bad earlier_only now_bad zero pair_sum_bad lag1_harm lag1_caught lag2_harm lag2_caught'.split()}))
    folder.write('gait/releases.csv',answers)
    folder.write('gait/missed.csv',rows)
    folder.write('gait/missed-summary.csv',summary)
    print(sum(r['n']for r in summary),len(rows),len(answers))


if __name__=='__main__':main()
