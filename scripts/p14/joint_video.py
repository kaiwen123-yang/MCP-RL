"""Paired execution on Z: both a gain and a loss, and both directions of physical survival."""
from .evidence_video import *
from . import z
Z='e1e86e2fb6b42995d02743ba537e63c209324eb4'
def match(i,h):
    job=z.job(i)
    path=BASE/('MCP-RL-p04-'+Z[:12])/'work/p04'/job
    data=read(path/'data.json')
    only=i!=16441
    names=['screen'if only else 'M','return']
    tracks=[case(path,f'c{h}_{name}',route=data['spec']['route'],speed=.9)for name in names]
    streams=[]
    for c in tracks:
        a=c['row'];check(a['parent']==i and a['field']==h and c['source']==Z,'condition')
        with np.load(path/(a['key']+'.npz'))as f:streams.append(f['command'])
    n=min(map(len,streams))
    changed=np.flatnonzero(np.any(streams[0][:n]!=streams[1][:n],axis=1))
    check(len(changed)>0,'command equality')
    first=int(changed[0])
    for c in tracks:c['first_difference']=first
    a,b=[c['row']for c in tracks]
    check(a['event']==b['event']and a['consumed']==b['consumed'],'time')
    if only:
        check(b['contrasts']['screen']['first_change']==first and a['proposal']==b['proposal'] and
              a['decision_prefix']==b['decision_prefix']and not(a['qualified']or b['qualified'])and a['success']!=b['success'],'screen control')
    else:
        check(not b['contrasts']['screen']['changed']and a['success']and b['success']and a['qualified']!=b['qualified'],'tracking reversal')
    return tracks,data['x0'],data['spec']['length'],first
def main():
    dest=ROOT/'work/joint_media';dest.mkdir(exist_ok=True)
    clips=[]
    for key,title,i,h in [
       ('traction-16441','01    Same start   /   reduced traction',16441,1),
       ('bearing-16441','02    Same start   /   yielding ground',16441,2),
       ('completion-16434','03    Whole-body feedback   /   motion restored',16434,3),
       ('regression-16427','04    Whole-body feedback   /   motion lost',16427,3)]:
        status=dest/(key+'.json')
        if status.exists():
            record=read(status)
            check(sha(dest/(key+'.mp4'))==record['sha256'],'completed clip')
            clips.append(record);continue
        pair,x0,width,first=match(i,h)
        a,b=[c['row']for c in pair]
        labels=['A    M baseline'if i==16441 else 'A    Screening only','B    Joint policy'if i==16441 else 'B    Feasibility feedback']
        if i==16441:
            text=f"Tracking RMSE    {a['rmse']:.3f} vs {b['rmse']:.3f} m/s    |    limit 0.090    |    Joint and screening commands match. Extra loading differs from M."
        else:
            text=f"Both miss strict qualification.  First different command {2*(first-a['consumed'])} ms after commit.  Motion completion and tracking are scored separately."
        rec=draw_pair(dest,key,title,pair,labels,x0,width,seconds=6.,review=text)
        rec.update(first_difference_tick=first,comparison=text)
        put(status,rec);clips.append(rec);print(now(),key,rec['bytes'],flush=True)
    put(dest/'joint-evidence.json',dict(source=revision(),at=now(),simulation_only=True,clips=clips,
            selection="Outcome-selected examples. Same parent reversal, both directions of screen versus feedback change in motion completion. No new training or physics."))
if __name__=='__main__':main()
