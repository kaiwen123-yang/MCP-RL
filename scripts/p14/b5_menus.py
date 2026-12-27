"""A diagnostic on the first sixteen U5 training parents, fixed before B5. No fitting."""
from .common import check,sha
from . import b5_learn,c6,u5,information_bounds as info
from .motion_export import write
import numpy as np


def compare(i):
    k=u5.panel(i)
    q=c6.signed(k)
    check(q['entered']and q['state']==sha(c6.UP/k/'integration.npz'),'training start')
    for h,g in enumerate(q['groups']):
        rows,arrays=u5.block_reader(c6.UP,i,h,g)
        x,y,original,u,legal,r=arrays
        mask,cost=b5_learn.conditional(original,legal)
        for j in range(3):
            ok=u[j]>0
            old=list(info.allowed(original[j,:,6]>.5)) if legal[j]else [0]
            new=list(map(int,np.flatnonzero(mask[j])))
            v=cost[j,new];p=np.exp(-(v-v.min())*4);p/=p.sum()
            check(set(old)<=set(new),'containment')
            row=rows[j*6]
            yield dict(parent=i,source=k,state=q['state'],arm=row['pre'],surface=row['profile'],
                event_digest=g['digest'],valid=bool(legal[j]),at_material=row.get('contact_on_strip',False),
                old=old,conditional=new,passes=int(ok.sum()),old_excludes_all=bool(ok.any()and not ok[old].any()),
                revised_excludes_all=bool(ok.any()and not ok[new].any()),
                cost_spread=float(np.ptp(v)),prior_distance_to_uniform=float(np.sum(abs(p-1./len(p)))*.5),
                best=float(u[j].max()),best_old=float(u[j,old].max()),best_conditional=float(u[j,new].max()))


def audit():
    rows=[r for i in list(u5.TRAIN)[:16]for r in compare(i)]
    check(len(rows)==192 and len(set(v['state']for v in rows))==16,'panel')
    write('u5/early/first16-menus.csv',rows)
    print('legal',sum(r['valid']for r in rows),'possible',sum(r['passes']>0 for r in rows))
    for tag in ['old_excludes_all','revised_excludes_all','at_material']:
        n=[r for r in rows if r[tag]]
        print(tag,len(n),len(set(r['parent']for r in n)))
    for gate in ['old','conditional']:
        print(gate,np.bincount([len(r[gate])for r in rows]))
    for k in ['cost_spread','prior_distance_to_uniform']:
        v=np.array([r[k]for r in rows]);print(k,(v>1.e-6).sum(),np.quantile(v,[0,.5,.95,1]))
    print('means',*[round(np.mean([r[k]for r in rows]),7)for k in ['best','best_old','best_conditional']])


if __name__=='__main__':audit()
