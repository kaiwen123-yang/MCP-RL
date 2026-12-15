"""Read-only PPO clocks. Separate whole rounds with a constant GPU lease mix."""
from pathlib import Path
from datetime import datetime
from statistics import median
from collections import Counter,defaultdict
import json
B=Path('/root/autodl-tmp')
J=B/'MCP-RL-w61-joint/work/w61/pool/jobs'
W=B/'MCP-RL-p04-cb4921852235/work/p04'
D=B/'P08-priority-20261215'
CUT='2026-12-15T18:56:35+08:00'
def read(p):return json.loads(p.read_bytes())
def ts(s):return datetime.fromisoformat(s).timestamp()
def rows(p):return [json.loads(v) for v in p.read_bytes().splitlines(keepends=True) if v.endswith(b'\n')]
def report():
    jobs=[];clocks={};excluded=0
    for f in sorted(J.glob('P04-dev-P8-*.json')):
        rec=read(f)
        if not rec.get('started') or not rec['demand']['gpu_mib']:continue
        job=rec['job'];kind=job.split('-')[3]
        if kind.startswith('g') and kind[1:].isdigit():kind='probe'
        a=ts(rec['started']);b=ts(rec['ended']) if rec.get('ended')else float('inf')
        jobs.append((a,b,kind))
        if kind=='fit' and job.endswith('-8011'):
            clocks[job]=rows(W/job/'progress.jsonl')
    assert len(clocks)==4
    stats=defaultdict(list);latest={}
    for job,log in clocks.items():
        for r in log:
            assert r['optimizer_steps']==32*r['update'] and r['policy_decisions']==16384*r['update']
            # Timestamps have 1 s resolution. Reject mixed rounds near any W61 start or exit.
            end=ts(r['at']);start=end-r['last_update_s']
            side='before' if end<ts(CUT) else 'after'
            if (start<ts(CUT)<=end or any(start-1<=p<=end+1 for a,b,k in jobs for p in (a,b))):
                excluded+=1;continue
            mix=Counter(k for a,b,k in jobs if a<=start and end<=b)
            if mix['fit']!=4:continue
            key=side+' '+','.join(f'{k}={mix[k]}'for k in sorted(mix))
            stats[key].append((job,r['at'],r['last_update_s'],r['update']))
        latest[job]={k:log[-1][k]for k in ('update','at','optimizer_steps','last_update_s')}
    out={}
    for k,g in stats.items():
        by={j:median(t[2]for t in g if t[0]==j)for j in sorted(set(t[0]for t in g))}
        out[k]=dict(rounds=len(g),start=min(t[1]for t in g),last=max(t[1]for t in g),
             median_s=median(t[2]for t in g),median_by_job=by,
             combined_decisions_per_second=sum(16384/v for v in by.values())if len(by)==4 else None)
    comparison={}
    before=out.get('before fit=4,probe=6,r=5,rank=1,wide=1',{})
    after=out.get('after fit=4,r=5,rank=1,wide=1',{})
    if before.get('combined_decisions_per_second') and after.get('combined_decisions_per_second'):
        speed=after['combined_decisions_per_second']/before['combined_decisions_per_second']
        comparison=dict(reference_rounds=before['rounds'],current_rounds=after['rounds'],
            reference_s=before['median_s'],current_s=after['median_s'],
            median_time_saved_fraction=1-after['median_s']/before['median_s'],
            reference_decisions_s=before['combined_decisions_per_second'],
            current_decisions_s=after['combined_decisions_per_second'],throughput_ratio=speed,
            per_actor_time_ratio={k:after['median_by_job'][k]/v for k,v in before['median_by_job'].items()},
            same_load_hours_to_weights={k:max(0,512-v['update'])*after['median_by_job'][k]/3600 for k,v in latest.items()})
    return dict(comparison=comparison,at=datetime.now().astimezone().isoformat(timespec='seconds'),priority_since=CUT,
        algorithm='Fixed lease counts across each entire PPO round with one second margin. Sum of per-job rates at median time. Lease time is a proxy for CUDA activity. No independent seed or end-to-end gain claim.',
        rejected_crossings=excluded,windows=out,latest=latest,markers=read(D/'latest.json'))
if __name__=='__main__':print(json.dumps(report(),indent=2,allow_nan=False))
