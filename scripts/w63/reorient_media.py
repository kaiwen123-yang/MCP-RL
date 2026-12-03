"""Render only named real branches, after their physics jobs release their leases."""
import json
from pathlib import Path
import sys

import mujoco
from w63.media import STORE,field,collapse,input_set,plan_events,sequence,native_movie,sha,read,save

PARENTS={'perf-reorient-e30-queue-nominal-a-profile':('native',),
         'perf-reorient-matched-e30-queue-nominal-a':('native',),
         'reorient-C-directed-shuttle-A':('nominal','directed'),
         'reorient-C-directed-shuttle-B':('nominal','directed'),
         'rv3-value-m630801-s63091-A':('loaded-0','fresh-0','loaded-2')}

def jobs(root):
    return [dict(id='video-'+parent,lane='video',slots=1,cores=1.3,ram_gib=3,gpu_mib=1250,
             scratch_gib=.5,deps=[parent],argv=[sys.executable,'-m','w63.reorient_media',parent]) for parent in PARENTS]

def main(parent):
    base=STORE/parent;out=STORE/('video-'+parent);out.mkdir(exist_ok=True,parents=True)
    receipt=read(base/'receipt.json');movies=[];unavailable=[]
    for branch in PARENTS[parent]:
        if branch=='native':
            if receipt.get('physics_steps',0)>0:movies.append(native_movie(receipt,out/'native-E30.mp4'))
            else:unavailable.append(dict(branch=branch,reason=receipt.get('reason')))
            continue
        path=base/branch/'result.json'
        if not path.is_file() or not (path.parent/'trajectory.npz').is_file():
            unavailable.append(dict(branch=branch,reason=receipt.get('status','original unavailable')));continue
        r=read(path);prefix,reg,xml,paths=input_set(base,path)
        # The oracle intervention takes place after a shared continuation from native source registration.
        if parent.startswith('rv3-'):paths.insert(1,base/'common')
        frames=collapse([field(p) for p in paths])
        import numpy as np
        if np.max(np.diff(frames['t']),initial=0.)>.0021:raise ValueError('Incomplete full-motion clock')
        decisions=[dict(t=x['at'],selected=x['chosen']) for x in (r.get('directed_route') or {}).get('phase_choices',{}).values()]
        opts=r.get('events',[]);history=r.get('history',{}).get('events',[])
        if parent.startswith('rv3-'):
            split=read(base/'split.json')
            history=sorted(split['common_events']+[x for x in history if x['t']>split['fork_s']],key=lambda x:x['t'])
            history.append(dict(t=split['fork_s'],event='treated_'+branch))
        rec=sequence(mujoco.MjModel.from_xml_path(str(xml)),frames,out/(branch+'.mp4'),
             reg['observed_footprint'],r.get('registered_target'),opts,history,plan_events(paths),decisions,r['reason'],parent+' / '+branch)
        rec.update(source_sha256=sha(path),native_traces=[dict(path=str(p/'trajectory.npz'),sha256=sha(p/'trajectory.npz')) for p in paths],
                   post_integration_terminal_s=r['query_end_s'],task_completed=r['success'])
        movies.append(rec)
    save(out/'receipt.json',dict(id=out.name,parent=parent,source_receipt_sha256=sha(base/'receipt.json'),movies=movies,
             unavailable=unavailable,physics_steps=0,formal_used=0,deadline=None,wall_deadline_enabled=False,kill_on_conversation_end=False))
if __name__=='__main__':main(sys.argv[1])
