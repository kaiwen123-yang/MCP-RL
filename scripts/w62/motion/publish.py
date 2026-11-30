"""Publish closed W62 motion trajectories, PTS-verified video and mechanism evidence from D57."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'scripts'))
import publish_s1_w59 as pub
from w61.mpc.video import render
from w62.motion.history import FootprintEvents
from w62.motion.world import PROTOCOL,read,save

OWNER=Path('/root/autodl-tmp/MCP-RL-w62-motion')
WORK=OWNER/'work/w62/motion'
POOL=Path('/root/autodl-tmp/MCP-RL-w61-joint/work/w61/pool/jobs')
COMPACT=OWNER/'results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w62/motion'
TAG='w62-research'


def configure():
    (COMPACT/'delivery').mkdir(parents=True,exist_ok=True)
    (COMPACT/'observations').mkdir(exist_ok=True)
    pub.STATE=COMPACT;pub.WORK=WORK;pub.TAG=TAG
    pub.release.SMALL=COMPACT;pub.release.ROOT=OWNER;pub.release.TAG=TAG
    if not (COMPACT/'release.json').exists():
        rel=json.loads(pub.github('api',f'repos/{pub.release.REPO}/releases/tags/{TAG}'))
        save(COMPACT/'release.json',dict(databaseId=rel['id'],url=rel['html_url'],tagName=TAG,
                                          targetCommitish=rel['target_commitish']))


def video(case,outcome):
    media=case/'media'
    media.mkdir(exist_ok=True)
    if (media/'evidence.json').is_file():return read(media/'evidence.json')
    parts=[]
    for sub in ('support','query'):
        datafile=case/sub/'trajectory.npz'
        if datafile.exists():
            with np.load(datafile) as f:parts.append(f['control'][:,:38])
    if not parts or not sum(map(len,parts)):
        return None
    states=np.concatenate([a for a in parts if len(a)])
    with tempfile.TemporaryDirectory(dir=WORK) as tmp:
        staging=Path(tmp)
        np.savez(staging/'trajectory.npz',time=states[:,0],qpos=states[:,1:20],qvel=states[:,20:38])
        save(staging/'result.json',dict(physical_s=float(states[-1,0]+.002),role='W62',case=outcome.get('case')))
        result=render(staging,media/'complete.mp4',label='W62 | '+case.name[:45])
    history=outcome.get('history',{})
    fps=25
    result['event_PTS']=[dict(event=id,time_s=pair[k],pts_s=round(pair[k]*fps)/fps,
        frame=round(pair[k]*fps)) for pair in history.get('pairs',[]) for id,k in (
            ('source','source_s'),('release','release_s'),('reload','target_s'))]
    save(media/'evidence.json',result)
    return result


def entries():
    for d in sorted(WORK.glob('w62-b0-dev-v1-?')):
        if d.is_dir(): yield d,d.name,d.name
    for matrix in sorted(WORK.glob('matrix-*')):
        rev=matrix.name[7:]
        for d in sorted(matrix.glob('*')):
            if d.is_dir():
                job=f'w62-motion-{rev}-{d.name}'
                yield d,job,job


def report(case,name,lease):
    file=case/'outcome.json'
    if not file.exists():
        file=case/'query/result.json'
    error=case/'execution-error.json';support=case/'support/support-result.json'
    if not file.exists() and not error.exists() and not support.exists():return
    out=read(file) if file.exists() else dict(reason='technical_interruption',error=read(error) if error.exists()
                                  else read(support),query_steps=0)
    marker=COMPACT/'delivery'/(name+'.json')
    obj=COMPACT/'observations'/(name+'.json')
    if marker.exists() and read(marker).get('status')=='verified' and obj.exists():return
    q=out.get('history',{});both={}
    if q.get('world_events'):
        ledger=FootprintEvents(q['target_key']);ledger.records=q['world_events']
        for regime in ('short','recovered'):
            scores=ledger.score(out['query_start_s'],out['query_end_s'],regime,read(PROTOCOL))
            both[regime]={k:v for k,v in scores.items() if k!='world_events'}
    clip=video(case,out)
    parents=[('support',case/'support'),('query',case/'query')]
    parents+=[(p.name,p) for p in (file,error,case/'planner-install.json',case/'media'/'evidence.json') if p.exists()
              and p.parent not in (case/'query',case/'support')]
    paths=[(k,p) for k,p in parents if p.exists()]
    pub.publish(name,paths,case/'media/complete.mp4' if clip else None)
    receipt=read(marker)
    if receipt['status']!='verified':raise ValueError(f'Incomplete release receipt {name}')
    slim={k:v for k,v in out.items() if k not in ('history','cpu_affinity','controller')}
    save(obj,dict(result=slim,paired_scores_same_physical_window=both,support=read(support) if support.exists() else None,
         video=clip,lease=lease,originals=str(case),delivery=receipt))
    files=[str(p.relative_to(OWNER)) for p in (obj,marker,COMPACT/'release.json')]
    subprocess.run(['git','add','--',*files],cwd=OWNER,check=True)
    if subprocess.run(['git','diff','--quiet','HEAD','--',*files],cwd=OWNER).returncode:
        subprocess.run(['git','commit','--only','-m','Publish verified W62 motion evidence '+name,'--',*files],cwd=OWNER,check=True)


def main():
    configure()
    with (WORK/'publish.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            for d,label,job in entries():
                path=POOL/(job+'.json')
                if path.exists():
                    lease=read(path)
                    if lease.get('slots_released_unix') is not None:report(d,label,lease)
            matrices=list(WORK.glob('matrix-*/queue.json'))
            if matrices and all(read(p)['gate']=='blocked_common_E60' or read(p)['retired']==read(p)['planned']
                                for p in matrices) and all((COMPACT/'delivery'/(d.name+'.json')).exists()
                            for d in WORK.glob('w62-b0-dev-v1-?') if d.is_dir()):return
            time.sleep(30)


if __name__=='__main__':main()
