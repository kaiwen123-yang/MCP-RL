"""Replay complete recorded D streams across the three FP64 observer implementations on one CPU."""
import ctypes
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np

from s1_w57_material import W57MaterialObserver

ROOT=Path(__file__).resolve().parents[3]
OLD=Path('/root/autodl-tmp/MCP-RL-w61-learning/work/w61/learning/cpu-exact-v1/build/exact-material.so')
BUILD=ROOT/'work/w62/control-performance/m1-build'
DEST=ROOT/'results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w62/control/performance'
DYN=('e','q','stress','loaded','ever_loaded','last_owner','last_load_event_id','last_release','last_area','last_normal')
OUTPUT=('published_bottom','last_forces','last_prior_forces','last_correction')


def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def save(p,data):
    p.parent.mkdir(exist_ok=True,parents=True);t=p.with_suffix('.writing');t.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n');t.replace(p)


def observer(path,params,weights):
    o=W57MaterialObserver(params,weights,mode='M1')
    if path:
        lib=ctypes.CDLL(str(path))
        if hasattr(lib,'w61_column_workers'):
            lib.w61_column_workers.argtypes=[ctypes.c_int];lib.w61_column_workers(1)
        for name in ('w60_step','w60_recovery','w60_packet','w57_packet'):
            fn=getattr(lib,name);old=getattr(o.native if name=='w57_packet' else o.ground.law.lib,name)
            fn.argtypes=old.argtypes;fn.restype=old.restype
        o.native=o.ground.law.lib=lib
    return o


def measure(folder):
    params=json.loads((ROOT/'experiments/tm02/r2-multihistory.json').read_text())['reference_material']['parameters']
    weights=ROOT/'work/assets/B_random1000--ideal-potentials.npz'
    obs=[observer(lib,params,weights) for lib in (None,OLD,BUILD/'persistent.so')]
    seconds=np.zeros(3);native=np.zeros(3);mismatch=[0,0];first=[None,None];ticks=0;packets=0; sources={}
    start=time.monotonic()
    for p in sorted(folder.glob('material-[0-9][0-9][0-9][0-9].npz')):
        with np.load(p) as z:data=z['foot']
        sources[p.name]=digest(p)
        for row in data:
            ticks+=1;xyz=row[6:18].reshape(4,3);v=row[18:30].reshape(4,3);force=row[32:42:3]
            for o in obs:o.completed(row[0],row[1],xyz,v,force)
            if ticks%10:continue
            for j in [(packets+i)%3 for i in range(3)]:
                t=time.perf_counter();obs[j].observe(row[1],xyz,v);seconds[j]+=time.perf_counter()-t
            packets+=1
            for j,o in enumerate(obs[1:]):
                a=obs[0]
                unequal=[key for key in DYN if getattr(a.ground,key).tobytes()!=getattr(o.ground,key).tobytes()]
                unequal.extend(key for key in OUTPUT if getattr(a,key).tobytes()!=getattr(o,key).tobytes())
                if a.ground.ids!=o.ground.ids or a.last_packet_events!=o.last_packet_events or a.ground.event_serial!=o.ground.event_serial:
                    unequal.append('ownership_or_events')
                if unequal:
                    mismatch[j]+=1
                    if first[j] is None:first[j]=dict(time_s=float(row[1]),fields=unequal)
    return dict(raw=str(folder),completed_M1_packets=packets,recorded_substeps=ticks,input_sha256=sources,
        integrated_column_steps=obs[0].integration_column_steps,world_cells=len(obs[0].ground.ids),events=obs[0].ground.event_serial,
        original_packet_warm_wall_s=seconds[0],W61_exact_wall_s=seconds[1],cross_packet_memo_wall_s=seconds[2],
        original_over_new=float(seconds[0]/seconds[2]),W61_over_new=float(seconds[1]/seconds[2]),
        nonidentical_publications_W61_and_new=mismatch,first_bit_or_ownership_difference=first,
        total_replay_wall_s=time.monotonic()-start,pinned_cpu=sorted(os.sched_getaffinity(0)),new_robot_steps=0)


def main():
    raw=ROOT/'work/w62/runtime-c15c774e7709/work/w62-results'
    case=next(raw.glob('w62-d-base-load-*/raw/*-b-e30'))
    paths=[case]
    for resolved in sorted(raw.glob('w62-d-*/episodes/*-e60.json'),key=lambda p:p.stat().st_mtime,reverse=True):
        r=json.loads(resolved.read_text());d=resolved.parent.parent/'raw'/resolved.stem
        if r.get('stage_status')=='passed' and len(list(d.glob('material-[0-9][0-9][0-9][0-9].npz')))>=59:
            paths.append(d);break
    result=dict(registered_sources=[str(p) for p in paths],model='M1, fixed weights, natural controller publications at 2 ms on real 5 kHz inputs',
        implementations=dict(W62=digest(ROOT/'work/w57-m/material.so'),W61=digest(OLD),candidate=digest(BUILD/'persistent.so')),
        applied_to_formal_runs=False,cases=[])
    for p in paths:
        row=measure(p);result['cases'].append(row)
        save(DEST/'M1-recorded-cpu.json',result)
        print(p.name,row['completed_M1_packets'],row['nonidentical_publications_W61_and_new'],row['original_over_new'],flush=True)


if __name__=='__main__':main()
