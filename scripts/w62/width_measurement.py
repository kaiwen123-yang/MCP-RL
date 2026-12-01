"""Measure completed physical-clock increments at the requested concurrency on the D57 pool."""
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import statistics
import time

from w62.pool_workload import BASE, job_family

WORK=BASE/'work/w62/dedicated-gpu'
SAMPLES=WORK/'clocks.jsonl'


def latest_rows(path,seconds=1800):
    # Each row includes paths for every collector. Limit I/O to the recent part on long runs.
    end=time.time()
    rows=[]
    with path.open('rb') as f:
        f.seek(0,2)
        pos=f.tell();tail=b'';last_block=True
        while pos>0:
            size=min(pos,262144);pos-=size;f.seek(pos)
            lines=(f.read(size)+tail).split(b'\n')
            if last_block:
                lines.pop()  # consume only records with a terminating newline
                last_block=False
            tail=lines.pop(0) if lines else b''
            for line in reversed(lines):
                if not line:continue
                row=json.loads(line)
                if row['wall']<end-seconds:return with_sealed_clocks(list(reversed(rows)))
                rows.append(row)
        if tail:
            row=json.loads(tail)
            if row['wall']>=end-seconds:rows.append(row)
    return with_sealed_clocks(list(reversed(rows)))


def with_sealed_clocks(rows):
    path=WORK/'initial-native-clocks.json'
    data=json.loads(path.read_bytes()) if path.is_file() else dict(last_wall=0,jobs={})
    physical_paths={}
    for row in rows:
        owners=set(row['slots'].values())
        for job,record in data['jobs'].items():
            key=record['path']
            if row['wall']>data['last_wall'] or job not in owners or key in row['streams']:continue
            matches=[c for c in record['chunks'] if c[0]<=row['wall']]
            if matches:
                t,position,_=matches[-1]
                row['streams'][key]=dict(job=job,family=record['family'],sim_s=position,written=t)
        distinct={}
        for source,info in row['streams'].items():
            if source not in physical_paths:physical_paths[source]=os.path.realpath(source)
            key=physical_paths[source]
            if key not in distinct or info['written']>=distinct[key]['written']:distinct[key]=info
        row['streams']=distinct
    return rows


def window(rows,width,since=0.,until=float('inf')):
    seconds=0.; work=Counter(); slot_seconds=Counter(); path_work=Counter(); path_elapsed=Counter()
    resource_sums=Counter(); covered_s=0.; occupied_s=0.;first=last=None
    for left,right in zip(rows,rows[1:]):
        elapsed=right['wall']-left['wall']
        if not (0<elapsed<=35 and left['wall']>=since and right['wall']<=until):continue
        if any(r['target']!=width or len(r['slots'])!=width for r in (left,right)):continue
        if first is None:first=left['wall']
        last=right['wall'];seconds+=elapsed;occupied_s+=width*elapsed
        # A finished branch may still have a live.json file while the next signed
        # branch is being simulated. Count only actual simulation-clock changes.
        left_streams,right_streams=left['streams'],right['streams']
        coverage=Counter()
        for path in left_streams.keys() & right_streams.keys():
            a,b=left_streams[path],right_streams[path]
            if a['job']!=b['job']:continue
            family=b['family'];dt=b['written']-a['written'];delta=b['sim_s']-a['sim_s']
            if right['wall']-b['written']<42:coverage[b['job']]+=1
            if dt<=0 or delta<=0:continue
            work[family]+=delta;path_work[path]+=delta;path_elapsed[path]+=dt
        for job,count in Counter(left['slots'].values()).items():
            slot_seconds[job_family(job)]+=elapsed*count
            covered_s+=elapsed*min(count,coverage[job])
        for k,v in left['resources'].items():
            if isinstance(v,(int,float)):resource_sums[k]+=elapsed*v
    return dict(width=width,measured_wall_s=seconds,first_unix=first,last_unix=last,
        physical_s_by_family=dict(work),slot_seconds_by_family=dict(slot_seconds),
        physical_s_per_wall_s=sum(work.values())/seconds if seconds else None,
        clock_slot_coverage=covered_s/occupied_s if occupied_s else 0.,
        active_stream_rates={p:path_work[p]/n for p,n in path_elapsed.items() if n>=24},
        resource_means={k:v/seconds for k,v in resource_sums.items()} if seconds else {})


def compare(ref,trial):
    seconds=trial['measured_wall_s']
    if not ref['measured_wall_s'] or not seconds:return {}
    common={}
    for family,n in ref['slot_seconds_by_family'].items():
        n2=trial['slot_seconds_by_family'].get(family,0.)
        a,b=ref['physical_s_by_family'].get(family,0.),trial['physical_s_by_family'].get(family,0.)
        if min(n,n2)>=45 and min(a,b)>0:
            common[family]=dict(ref=a/n,trial=b/n2,weight=min(n/ref['measured_wall_s'],n2/seconds))
    overlap=sum(v['weight'] for v in common.values())
    normalized=None
    if overlap:
        # Standardize the per-slot speed to the common mixture, then multiply by
        # actual full occupancy. Raw total and comparability coverage are separate.
        normalized=trial['width']/ref['width']*sum(v['weight']*v['trial']/v['ref'] for v in common.values())/overlap
    a,b=ref['active_stream_rates'],trial['active_stream_rates']
    ratios=[b[p]/a[p] for p in a.keys()&b.keys() if a[p]>0]
    r=ref['physical_s_per_wall_s']
    return dict(raw_rate_ratio=trial['physical_s_per_wall_s']/r if r else None,
        same_mix_capacity_ratio=normalized,common_mix_fraction=overlap/min(ref['width'],trial['width']),
        matched_streams=len(ratios),matched_stream_speed_ratio=statistics.median(ratios) if ratios else None,
        family_rates=common,ref_wall_s=ref['measured_wall_s'],trial_wall_s=seconds)


def summary(w):
    return {k:v for k,v in w.items() if k!='active_stream_rates'}


if __name__=='__main__':
    samples=latest_rows(SAMPLES)
    widths=sorted(set(r['target'] for r in samples))
    windows={w:window(samples,w) for w in widths}
    print(json.dumps(dict(windows={k:summary(v) for k,v in windows.items()},
        adjacent=[compare(windows[a],windows[b]) for a,b in zip(widths,widths[1:])]),indent=2))
