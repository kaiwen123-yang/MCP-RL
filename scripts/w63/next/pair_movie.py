"""Render each measured B1 branch, keeping the original common FR release interval."""
from pathlib import Path
import sys, json
import mujoco,numpy as np
from w63.media import STORE,read,save,field,collapse,sequence,plan_events,input_set,sha

def render(job):
    base=STORE/job;out=STORE/('video-'+job)
    out.mkdir(exist_ok=True,parents=True)
    movies=[];missing=[]
    for history in ('loaded','fresh'):
        rp=base/(history+'-0')/'result.json'
        if not rp.exists() or not (rp.parent/'trajectory.npz').exists():
            missing.append(history);continue
        r=read(rp);prefix,pub,xml,paths=input_set(base,rp)
        paths.insert(1,base/'common')
        frames=collapse([field(p) for p in paths])
        t=frames['t'].astype(float)
        if not np.all(np.diff(np.rint(t/.002))==1):raise ValueError('Discontinuous branch clock')
        split=read(base/'split.json')
        history_rows=list(r['history'].get('events',[]))+[dict(t=split['fork_s'],event='fork_'+history)]
        rec=sequence(mujoco.MjModel.from_xml_path(str(xml)),frames,out/(history+'.mp4'),
            pub['observed_footprint'],r['registered_target'],r['events'],history_rows,plan_events(paths),[],
            r['reason'],job+' / '+history)
        rec.update(history=history,source_sha256=sha(rp),traces=[sha(p/'trajectory.npz') for p in paths],
                   terminal_s=r['query_end_s'],route_complete=r['success'])
        movies.append(rec)
    save(out/'receipt.json',dict(id=out.name,parent=job,parent_sha256=sha(base/'receipt.json'),movies=movies,
        missing=missing,physics_steps=0,training_updates=0,deadline=None,wall_deadline_enabled=False,kill_on_conversation_end=False))
if __name__=='__main__':render(sys.argv[1])
