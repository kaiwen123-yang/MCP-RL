"""Freeze a hash-verifiable prefix of the actual scaling experiment and its training/episode receipts."""
import gzip,hashlib,json,os
from collections import defaultdict,Counter
from datetime import datetime
from pathlib import Path
from statistics import mean
from pool_width_observer import E,RUN,OUT,WORK,SAMPLES,POOL,read,save
from pool_width_policy import frozen_rates
from pool_width_metrics import measured,realized,compare
def witnessed(segment,width):
    best=None
    for end,b in enumerate(segment):
        if b['occupied']!=width or len(b['streams'])!=width:continue
        for a in reversed(segment[max(0,end-12):end]):
            if a['jobs']!=b['jobs'] or a['streams'].keys()!=b['streams'].keys() or a['occupied']!=width:break
            dt=b['time']-a['time']
            if dt<23:continue
            progressing={n:round(b['streams'][n]['physical_s']-s['physical_s'],6) for n,s in a['streams'].items()
                         if b['streams'][n]['physical_s']>s['physical_s']}
            row=dict(start=a['shanghai'],end=b['shanghai'],seconds=dt,positive_stream_clocks=len(progressing),
                     jobs=b['jobs'],actual_simulated_seconds_by_stream=progressing)
            if best is None or (len(progressing),dt)>(best['positive_stream_clocks'],best['seconds']):best=row
            if len(progressing)==width:return row
    return best
def timing(row):
    return (datetime.fromisoformat(row['ended'])-datetime.fromisoformat(row['started'])).total_seconds()
def capture():
    raw=SAMPLES.read_bytes();raw=raw[:raw.rfind(b'\n')+1];rows=[json.loads(l) for l in raw.splitlines()]
    rates=frozen_rates();stages=[]
    for r in rows:
        if not stages or stages[-1][-1]['target']!=r['target']:stages.append([])
        stages[-1].append(r)
    result=[]
    for seg in stages:
        width=seg[0]['target'];full=measured(seg,width,rates);whole=realized(seg,width,rates)
        if not whole['seconds']:continue
        old=max((r for r in result if r['target']<width and r['full']['seconds']>=100),key=lambda r:(r['target'],r['last']),default=None)
        comp=compare(old['full'],full) if old and full['seconds'] else None
        result.append(dict(target=width,first=seg[0]['shanghai'],last=seg[-1]['shanghai'],whole=whole,full=full,
             peak_occupied=max(r['occupied'] for r in seg),common_comparison_to_previous_tier=comp,concurrent_workers=witnessed(seg,width)))
    z=read(OUT/'registration.json');start=datetime.fromisoformat(z['registered']).timestamp()
    recs=[]
    for f in E.glob('*-s*/train-[0-9][0-9][0-9].json'):
        a=read(f)
        if a.get('status')!='updated':continue
        head=f.parent.name;v=a['version'];name=f'w61-e61-hybrid-m1-01-{head}-train-v{v:03d}'
        j=read(POOL/'jobs'/(name+'.json'));leases=[j]
        if a.get('numerical_continuation'):leases.append(read(POOL/'jobs'/(a['numerical_continuation']['continuation_job']+'.json')))
        if any(l['state']!='ended' for l in leases):continue
        end=datetime.fromisoformat(leases[-1]['ended']).timestamp()
        if end<start or end>rows[-1]['time']:continue
        ids=read(RUN/head/f'used-{v:03d}.json')['event_ids']
        h=hashlib.sha256('\n'.join(ids).encode()).hexdigest()
        if len(set(ids))!=len(ids) or len(ids)!=256 or h!=a['data_hash']:raise ValueError('Original scientific event ledger differs')
        membership=Counter()
        labels={l['job'] for l in leases}
        for obs in rows:
            if obs['time']<=end and obs['jobs'].keys()&labels:membership[obs['occupied']]+=1
        recs.append(dict(head=head,case_input_version=v,used_after_update=a['used'],distinct_real=len(ids),data_hash=h,
            checkpoint_sha256=a['updated_checkpoint_sha256'],role='ablation' if head.startswith('e-fisher-') else 'formal',
            ended=leases[-1]['ended'],pair_wall_s=sum(timing(l) for l in leases),observed_occupancies=membership,admission_slots=j['slots']))
    prior=[]
    for j in z['active_original_leases']:
        now=read(POOL/'jobs'/(j['job']+'.json'))
        if j['pid']!=now.get('pid') or j['owner_pid']!=now['owner_pid'] or j['started']!=now.get('started'):raise ValueError('Pre-existing physical job identity changed')
        prior.append(dict(job=j['job'],same_child_pid=j['pid'],same_owner_pid=j['owner_pid'],original_started=j['started'],current_state=now['state'],exit=now.get('exit_code')))
    counts=Counter(r['role'] for r in recs)
    package=OUT/'recorded-physical-clocks.jsonl.gz'
    compressed=gzip.compress(raw,compresslevel=6,mtime=0);tmp=package.with_suffix('.pending');tmp.write_bytes(compressed);tmp.replace(package)
    out=dict(study='W61 actual pool-width experiment',as_of=rows[-1]['shanghai'],raw_clock_rows=len(rows),raw_bytes=len(raw),
       raw_sha256=hashlib.sha256(raw).hexdigest(),compressed_path=package.name,compressed_bytes=len(compressed),compressed_sha256=hashlib.sha256(compressed).hexdigest(),
       fixed_reference_rates=rates,stages=result,current_admission=read(POOL/'capacity-target.json'),latest=rows[-1],original_jobs=prior,
       actual_closed_updates=sorted(recs,key=lambda r:r['ended']),updates_by_role=counts,
       sampler='Only physically advancing recorded streams enter the raw clock deltas. Whole-stage progress includes waiting and partial occupancy. No events from this observer enter a loss.')
    save(OUT/'observed-experiment.json',out)
    print(out['as_of'],out['raw_clock_rows'],out['compressed_bytes'],counts,[(s['target'],s['peak_occupied'],round(s['whole']['seconds']),round(s['whole']['sim_s_per_wall_s'],3),s['concurrent_workers'] and s['concurrent_workers']['positive_stream_clocks']) for s in result],flush=True)
if __name__=='__main__':capture()
