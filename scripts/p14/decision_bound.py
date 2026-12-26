"""Decompose finite-table opportunity. No decision maker sees a held-out table."""
from .common import ROOT
from .report_round import DEST,difference,write,save_csv
from pathlib import Path
import csv,numpy as np
from collections import Counter
def decompose(y):
    if y.ndim!=4 or min(y.shape)<1 or not np.isfinite(y).all():
        raise ValueError("expected finite [parent,field,pre,post] tensor")
    # Observational upper bounds at *different* points in the control loop
    common=float(np.max(y.mean(axis=(0,1))))
    root=y.mean(axis=1).max(axis=(1,2))
    signal=y.max(axis=3).mean(axis=1).max(axis=1)
    full=y.max(axis=(2,3)).mean(axis=1)
    assert np.all(signal+1e-12>=root) and np.all(full+1e-12>=signal)
    return dict(fixed=common,root=float(np.mean(root)),signal=float(np.mean(signal)),omniscient=float(np.mean(full)),
         net_packet=difference(np.where(abs(signal-root)<1e-12,0.,signal-root)),
         knows_before=difference(np.where(abs(full-signal)<1.e-12,0.,full-signal)),
         best_fixed_pair=[int(k)for k in np.unravel_index(y.mean(axis=(0,1)).argmax(),y.shape[2:])])
def run():
    d=DEST/'p3'
    r=sorted(csv.DictReader((d/'trials.csv').open()),key=lambda m:tuple(int(m[k])for k in ('parent','field','pre','post')))
    assert len(r)==2880 and all(z['eligible']=='True'and z['paired_prefix']=='True'for z in r)
    assert len({(z['parent'],z['field'],z['pre'],z['post'])for z in r})==len(r)
    u=np.array([float(a['utility'])for a in r]).reshape(40,4,3,6)
    ok=(u>0).astype(float)
    table=[];front=[]
    for i in range(len(u)):
        for c in range(4):
            block=r[72*i+18*c:72*i+18*(c+1)]
            assert len({k['control_to_slot_sha256']for k in block[:6]})==1
            rows=ok[i,c]
            failure=Counter(k['stop']or ('strict'if k['qualified']=='True'else 'tracking')for k in block)
            table.append(dict(parent=int(block[0]['parent']),field=c,possible=int(rows.sum()),neutral=int(rows[0,0]),
               fixed=int(rows[2,2]),best_utility=float(u[i,c].max()),
               min_next_switch_ms=min([2*(int(a['first_unloading'])-int(a['event'])) for a in block if int(a['first_unloading'])>=0]or[-1]),
               no_next_switch=sum(int(a['first_unloading'])<0 for a in block),fall=failure['physical_fall/nonfoot'],
               knee_or_other_joint=failure['joint_range'],tracker=failure['tracking'],
               nontrivial_changes=sum(a['changed_by_slot']=='True'for a in block)))
        a=ok[i].mean(axis=0).max()
        b=ok[i].max(axis=2).mean(axis=0).max()
        c=ok[i].max(axis=(1,2)).mean()
        front.append(dict(parent=16384+i,known_parent=int(4*a),known_after_probe=int(4*b),known_before_probe=int(4*c)))
    save_csv(d/'menus.csv',table)
    save_csv(d/'bounds.csv',front)
    summary=dict(qualified=decompose(ok),utility=decompose(u),no_success=(ok.max((2,3))==0).sum(0).tolist(),
               all_success=(ok.min((2,3))==1).sum(0).tolist(),M=ok[:,:,0,0].sum(0).tolist(),
               alternative=ok[:,:,2,2].sum(0).tolist(),additional_information_parents=[k['parent']for k in front if k['known_parent']<k['known_after_probe']])
    write(d/'bounds.json',summary)
    print(summary)
if __name__=='__main__':run()
