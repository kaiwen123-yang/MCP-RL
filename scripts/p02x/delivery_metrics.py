"""Measure completed D57 transfers, distinguishing existing receipts from new uploads."""
from collections import Counter
from datetime import datetime
from pathlib import Path
import json,time
from .resident import ROOT,PLAN,DATA,read
from .storage import now,check
from .publish import public

G=2**30
def stamp(x):return datetime.fromisoformat(x).timestamp()
def local(t):return datetime.fromtimestamp(t,datetime.fromisoformat(now()).tzinfo).isoformat(timespec='seconds')
def report(roots,baseline_end):
    prior=[];events=[];status={};started=[];plans=[]
    for n,d in roots.items():
        if n in ('publisher','ship5'):
            for ln in (d/'delivery.log').read_text().splitlines():
                if ' verified new volume ' not in ln:continue
                ts,_,_,_,label,length=ln.split()
                prior.append(dict(unix=stamp(ts),size=int(length),name=label))
            continue
        cfg=read(d/'outbox/launch.json');started.append(cfg['started'])
        lines=(d/'transfers.jsonl').read_bytes().split(b'\n')[:-1]
        history=[json.loads(a) for a in lines]
        rows=[a for a in history if a['kind']=='verified']
        events.extend(rows)
        live=read(d/'outbox/live.json')
        plans.extend(a for a in history if a['kind']=='planned')
        status[n]=dict(source=cfg['source'],started=cfg['at'],measurement=live['at'],active=len(live['active']),
            links=live['connected'],pending_payload_bytes=live['remaining_bytes'],outstanding=live['jobs'],
            errors=dict(Counter(a.get('reason') for a in history if a['kind']=='pending')),
            uploaded_by_link=dict(Counter(r['link'] for r in rows if r['action']=='uploaded')),
            aliases=[dict(expected=r['name'],actual=r['remote'],asset_id=r['asset_id'],sha256=r['sha256'],size=r['size'],
                retained_starter_ids=r['starter_ids']) for r in rows if r['starter_ids']])
    check(len({e['asset_id'] for e in events})==len(events),'double-counted remote ID')
    end=time.time()
    uploads=[e for e in events if e['action']=='uploaded']
    def rate(rows,a,b):
        sample=[x for x in rows if a<=x['unix']<b]
        total=sum(x['size'] for x in sample)
        return dict(start=local(a),end=local(b),seconds=b-a,volumes=len(sample),verified_bytes=total,
                    GiB_per_hour=total/G*3600/(b-a),large_volumes=sum(x['size']>128*2**20 for x in sample))
    before=stamp(baseline_end)
    after=min(started)
    result=dict(at=now(),scope='TAR bytes confirmed by GitHub upload and separate ID, length and SHA-256 readback. Recovered existing objects excluded from speed. Counted by completion time.',
      baseline_900s=rate(prior,before-900,before),pooled_since_start=rate(uploads,after,end),
      uploads=len(uploads),reconciled=len(events)-len(uploads),queues=status,
      unverified_payload_bytes=sum(x['pending_payload_bytes'] for x in status.values()),
      scan_payload_bytes=sum(x['pending_bytes'] for x in plans),sealed_groups_scanned=len(plans))
    for delta in (300,600,900):
        if end-max(started)<delta:continue
        pre=rate(prior,before-delta,before)
        post=rate(uploads,end-delta,end)
        result[f'matched_{delta}s']=dict(before=pre,after=post,ratio=post['verified_bytes']/pre['verified_bytes'] if pre['verified_bytes'] else None)
    return public(result)

if __name__=='__main__':
    sources={n:Path((DATA/(n+'-root')).read_text().strip())/'work/p02x' for n in ('publisher','ship5','fast','fastbase')}
    sample=report(sources,'2026-12-11T18:33:21+08:00')
    print(json.dumps(sample,allow_nan=False,ensure_ascii=False,indent=2))
