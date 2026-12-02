"""D57-only delivery of closed material and F records; physics leases are returned before video production."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np
import publish_s1_w59 as pub
from w62.release_volumes import TransportFailure
from w61.mpc.video import render
from w61.lease import POOL
from s1_w59_learner_critic import atomic_json

BASE=Path('/root/autodl-tmp/MCP-RL-w62')
WORK=BASE/'work/w62'
OUT=BASE/'results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w62'
TAG='w62-research'


def read(p):return json.loads(p.read_text())


def configure(lane):
    state=OUT/lane
    (state/'delivery').mkdir(exist_ok=True,parents=True)
    pub.STATE=state;pub.WORK=WORK;pub.TAG=TAG
    pub.release.SMALL=state;pub.release.ROOT=BASE;pub.release.TAG=TAG
    p=state/'release.json'
    if not p.exists():
        d=json.loads(pub.github('api',f'repos/{pub.release.REPO}/releases/tags/{TAG}'))
        atomic_json(p,dict(databaseId=d['id'],url=d['html_url'],tagName=TAG,targetCommitish=d['target_commitish']))
    return state


def send(state,name,paths):
    p=state/'delivery'/(name+'.json')
    if p.is_file() and read(p)['status']=='verified':return
    pub.publish(name,paths)


def f_movie(path):
    meta=path/'video.json'
    if meta.exists():return read(meta)
    res=read(path/'result.json')
    video=path/'full-trajectory.mp4'
    with tempfile.TemporaryDirectory(dir='/dev/shm') as temp:
        tmp=Path(temp)
        with np.load(path/'trajectory.npz') as d:s=d['control']
        if not len(s):return None
        t=s[:,0].astype(float)-res['query_start_s']
        t[0]=0
        np.savez(tmp/'trajectory.npz',time=t,qpos=s[:,1:20],qvel=s[:,20:38])
        atomic_json(tmp/'result.json',dict(physical_s=res['query_end_s']-res['query_start_s']))
        record=render(tmp,video,label='W62 F | '+res['reason'])
    record.update(absolute_plant_start_s=res['query_start_s'],absolute_plant_stop_s=res['query_end_s'],
        material_event_pts=[dict(source_pts=p['source_s']-res['query_start_s'],release_pts=p['release_s']-res['query_start_s'],
            reload_pts=p['target_s']-res['query_start_s'],overlap_m2=p['overlap_m2']) for p in res['history']['pairs']])
    atomic_json(meta,record)
    return record


def publish_closed():
    a=configure('material')
    cp=WORK/'response-a2-v1/a2-6247.pt'
    if cp.is_file():
        send(a,'w62-A2-short-6247-fit',[('model.pt',cp),('method.py',BASE/'scripts/w62/material/short_response.py')])
    metric=a/'short-response.json'
    if metric.is_file() and read(metric)['heldout_status']=='completed':
        paths=[(p.name,p) for p in sorted((WORK/'response-a2-v1').glob('w62-a2-response-case-b-*')) if p.is_dir()]
        send(a,'w62-A2-paired-B-development',paths+[('metrics.json',metric)])
    f=configure('joint')
    for outcome in sorted(WORK.glob('w62-f16-world-response-v*/*/*/*/outcome.json')):
        d=read(outcome);root=outcome.parents[3];version=root.name.rsplit('-',1)[-1]
        stage=d['phase'];arm=d['arm'];seed=d['seed'];idx=d['index']
        name=f'w62-f16-{version}-{stage}-{arm}-{seed}-{idx:02d}'
        lease=POOL/'jobs'/(name+'.json')
        if not lease.is_file() or read(lease)['state']!='ended':continue
        receipt=f/'delivery'/(name+'.json')
        if receipt.exists() and read(receipt)['status']=='verified':continue
        case=outcome.parent
        clips={k:f_movie(case/k) for k in d.get('query_names',[]) if (case/k/'result.json').exists()}
        compact=f/'observations'/version/arm/str(seed)/outcome.parent.name/'outcome.json'
        atomic_json(compact,dict(**d,video=clips,lease=read(lease),raw=str(case)))
        send(f,name,[('physical',case),('optimizer.json',outcome),('sources.json',root/'runtime.json')])
    # Preserve development interruptions, including support-only trials if the query was never entered.
    for root in sorted(WORK.glob('w62-f16-world-response-v*')):
        for outcome in sorted((root/'logs').glob('*.log')):
            job=outcome.stem;lease=POOL/'jobs'/(job+'.json')
            if not lease.exists():continue
            meta=read(lease)
            if meta['state']!='ended' or meta['exit_code']==0:continue
            cmd=meta['command'];phase,arm,seed,ordinal=cmd[-4:]
            case=root/arm/seed/f'{phase}-{int(ordinal):02d}'
            paths=[('error.log',outcome),('lease.json',lease)]
            if case.is_dir():paths.append(('raw',case))
            send(f,job+'-interruption',paths)


def main():
    with (WORK/'material-joint-delivery.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            try:
                publish_closed()
            except TransportFailure as error:
                print('GitHub Release connection interrupted:', error, flush=True)
            time.sleep(32)


if __name__=='__main__':main()
