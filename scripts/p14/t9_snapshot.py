"""Read-only T9 live snapshot. Signed jobs and unclosed fields are separate."""
from .common import BASE,POOL,PUB,read,sha,check
from . import t9 as plan
import json,re
from collections import Counter,defaultdict
from datetime import datetime
from pathlib import Path

def snapshot():
    [d]=BASE.glob('MCP-RL-p04-*/work/p04/P14T9/boundary.json')
    d=d.parent;root=d.parent;fixed=read(d/'boundary.json')
    st=read(d/'status.json');live=read(d/'latest.json')
    rows,sig=plan.load()
    rev=fixed['source'];tasks=st['tasks']
    check(st['source']==live['source']==rev and sig==st['registry']==fixed['registry']
          and set(rows)==set(tasks),'source/graph mismatch')
    check(all(s['deadline'] is None and not s['wall_deadline_enabled'] and
              not s['kill_on_conversation_end'] for s in (st,fixed,live)),'run bounds')
    counts=Counter();which=defaultdict(Counter);receipts=[];unsettled=[];recorded=0;sent=[]
    total_bytes=0;measured=defaultdict(list);samples=[]
    for k,s in tasks.items():
        row=rows[k];lane=row['args'][0];stage=s['stage']
        counts[stage]+=1;which[lane][stage]+=1
        if stage=='done':
            recorded+=s.get('physical') or 0
            a=read(root/k/'result.json')
            check(a['source']==rev and a['id']==k and not a['blocked']and sha(root/k/'result.json')==s['result'],'worker')
            measured[lane].append((a['wall_s'],a['physical'],s['output_bytes']))
            total_bytes+=s['output_bytes']
            if lane=='forecast':
                z=read(root/k/'data.json');mem=read(root/k/'memory.json')
                check(sha(root/k/'forecast.pt')==z['weights']and mem['cuda_allocated_bytes']>0,'new CUDA weights')
                samples.append(dict(method=z['method'],seed=z['seed'],steps=z['updates'],validation=z['test_n'],
                        peak_cuda_MiB=round(mem['cuda_allocated_bytes']/2**20,2),weights=z['weights']))
        elif stage in ('waiting','running','submitted'):
            path=root/k
            partial=list(path.glob('field-*/sealed-field.json'))
            ls=POOL/(k+'.json')
            lease=read(ls) if ls.is_file() else {}
            total=0;nb=0
            for file in partial:
                q=read(file)
                check(sha(file.parent/'trace.npz')==q['digest'],'sealed field')
                total+=q['physical'];nb+=sum(p.stat().st_size for p in file.parent.glob('*')if p.is_file())
            unsettled.append(dict(job=k,kind=lane,state=stage,started=lease.get('started'),fields=len(partial),
                sealed_only=total,bytes=nb,latest=read(path/'live.json')if (path/'live.json').exists()else {}))
        if s.get('assets'):
            r=read(PUB/'complete'/(k+'.json'))
            check(r['source']==rev and r['job']==k and [v['id']for v in r['assets']]==s['assets'],'asset links')
            receipts.extend(dict(id=u['id'],name=u['name'],size=u['size'],sha256=u['sha256'],at=u['at'])for u in r['assets'])
    for line in (d/'controller.log').read_text().splitlines():
        x=re.search(r' submitted (P04-dev-PX14T9-[^ ]+)',line)
        if x:sent.append(x[1])
    check(len(sent)==len(set(sent))and set(sent)<=set(rows),'duplicate job')
    source=read(root/plan.SOURCE/'data.json') if tasks[plan.SOURCE]['stage']=='done'else {}
    prior=read(root/plan.SENSORS/'data.json')if tasks[plan.SENSORS]['stage']=='done'else {}
    sizes={k:dict(jobs=len(v),worker_seconds=round(sum(a[0]for a in v),1),positions=sum(a[1]for a in v),
                  bytes=sum(a[2]for a in v))for k,v in measured.items()}
    return dict(at=st['at'],phase=live['phase'],live_at=live['at'],source=rev,registry=sig,kernel=fixed['kernel'],
        tasks=len(tasks),counts=dict(counts),stages=dict(which),sent=len(sent),duplicate_submissions=0,
        distinct_prior=len(source.get('states',[])),forecast_train=prior.get('train'),forecast_validation=prior.get('validation'),
        positions=fixed['positions'],physical=recorded,partial_positions=sum(x['sealed_only']for x in unsettled),
        unfinished=unsettled,measured=sizes,outputs_bytes=total_bytes,published=len(receipts),
        uploaded_bytes=sum(v['size']for v in receipts),assets=receipts,models=samples,holds=live['holds'],
        pending=live['awaiting_upload'],backlog_GiB=live['upload_backlog_gib'],free_GiB=live['free_gib'],
        errors=list(live['issues']),upload_issues=list(live['upload_issues']),load=live['load'],
        deadline=None,wall_deadline_enabled=False,kill_on_conversation_end=False,
        worker_peak=read(d/'collection.json').get('high_water')if (d/'collection.json').exists()else None)
if __name__=='__main__':print(json.dumps(snapshot(),ensure_ascii=False,indent=1))
