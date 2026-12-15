"""Pre-write checks for new J6 branches; never edit or clip a candidate."""
import numpy as np

REJECT='j6_input_rejected'
def violation(candidate,box):
    q=np.asarray(candidate)
    if q.shape!=(12,) or box.shape!=(12,2) or not np.isfinite(q).all() or not np.isfinite(box).all():
        raise ValueError('invalid actuator input or bounds')
    margin=np.minimum(q-box[:,0],box[:,1]-q)
    bad=np.flatnonzero(margin<0.)
    if not len(bad):return None
    return dict(columns=bad.tolist(),raw=q.tolist(),ranges=box.tolist(),minimum_rad=float(margin.min()))

def accept(w,command):
    row=violation(command,w.model.actuator_ctrlrange)
    if row is None:return True
    from w62.motion.world import save
    row.update(tick=w.ticks,seconds=float(w.data.time),previous=w.data.ctrl.copy(),write_performed=False)
    save(w.out/'strict-rejection.json',row)
    w.stop=REJECT
    w.error='Rejected before ctrl assignment and before any substep for the rejected candidate'
    return False

def verify(folder,doc,model,ctrl):
    from p04.native_review import packet,check,read,sha
    f=folder/'strict-rejection.json'
    check((doc['stop']==REJECT)==f.is_file(),'unexpected rejection ledger')
    box=model.actuator_ctrlrange
    check(np.isfinite(ctrl).all() and np.all((ctrl>=box[:,0])&(ctrl<=box[:,1])),'bad written command')
    if not f.exists():return None
    e=read(f)
    ts,mapped=packet(folder/'w55-f','control-*.npz',['time','mapped_u'])
    n=len(ctrl)
    check(len(mapped)==n+1 and doc['steps']==10*n and e['tick']==doc['window'][0]+n and
          round(500*ts[-1])==e['tick'] and np.array_equal(mapped[:-1],ctrl) and
          np.array_equal(mapped[-1],e['raw']) and not e['write_performed'],'rejected command identity')
    if n:check(np.array_equal(ctrl[-1],e['previous']),'prior command')
    evidence=violation(mapped[-1],box)
    check(evidence is not None and all(e[k]==v for k,v in evidence.items()),'rejection integrity')
    return dict(tick=e['tick'],min_rad=e['minimum_rad'],columns=e['columns'],sha=sha(f),
                mapped_candidates=n+1,actual_commands=n,unapplied=1)
