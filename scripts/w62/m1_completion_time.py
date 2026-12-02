"""Estimate the remaining registered W62 work from naturally completed cached A/B batches."""
from collections import Counter, defaultdict
from datetime import datetime, timedelta
import heapq
import json
from pathlib import Path
from statistics import median

from w61.lease import POOL,write
from w62.record_m1_sampling import OUT,REG,ROOT,REL,STUDY,read
from w62.frozen_stage_timing import ORIGINAL_SECONDS, WINDOW_SECONDS, case_weighted_costs, native_stage_costs


def timestamp(text):
    return datetime.fromisoformat(text).timestamp()


def minutes(job):
    return (timestamp(job['ended'])-timestamp(job['started']))/60


def percentile(values,q):
    s=sorted(values)
    return s[int((len(s)-1)*q)]


def estimate():
    now=datetime.now().astimezone()
    at=lambda m:(now+timedelta(minutes=m)).isoformat(timespec='minutes')
    registration=read(REG);runtime=Path(registration['runtime'])
    ledger=runtime/REL/'learning'/STUDY
    jobs=[read(p) for p in (POOL/'jobs').glob('w62*.json')]
    complete=[j for j in jobs if j['state']=='ended' and j.get('exit_code')==0]
    training={j['job']:j for j in jobs if j['job'].startswith('w62-e-streams-')}
    old=defaultdict(list);fast=defaultdict(list);credit=defaultdict(list)
    used=Counter();updates=[];blocked=[];examples=[]
    for j in training.values():
        method,seed,v=j['command'][-3:];v=int(v)
        p=ledger/(method.lower()+'-s'+seed)/f'train-{v:03d}.json'
        if p.is_file():
            r=read(p)
            if r['status']!='updated':blocked.append((method,seed,v,r['status']));continue
            used[method,seed]+=r['new_used']
            updates.append((p.stat().st_mtime,r['new_used']))
        if j['state']!='ended' or j.get('exit_code')!=0:continue
        measured=minutes(j)
        if j.get('w62_m1_execution'):
            fast[method].append(measured)
            examples.append(dict(lease=j['job'],service_min=measured,used=read(p)['new_used'] if p.is_file() else 0))
        else:old[method].append(measured)
        if p.is_file() and now.timestamp()-p.stat().st_mtime<8*3600:
            credit[method].append(max(0.,p.stat().st_mtime-timestamp(j['ended']))/60)
    pooled=sum(fast.values(),[])
    if not pooled:raise ValueError('An actual completed cache-enabled collection is required for this estimate')
    first=read(OUT/'first-credited-batch.json')
    # Four existing registrations can still carry the original unbatched GPU writer.
    # Estimate their remaining physical work from their own two native clocks.
    live_path=ROOT/'work/w62/dedicated-gpu/current-e-collectors.json'
    live=read(live_path) if live_path.is_file() else {}
    measured_serial={}
    for name, pair in live.get('live_pairs',{}).items():
        j=training.get(name)
        implementation=(j or {}).get('w62_m1_execution') or {}
        if not implementation.get('gpu_material_writer') or implementation.get('deflate_components'):
            continue
        arms=list(pair['cases'].values())
        if len(arms)!=2 or any(not a['episode'].endswith('-ep000') for a in arms):
            continue
        behind=min(a['closed'] for a in arms)
        if not 32<=behind<=128:
            continue
        elapsed=(live['wall']-timestamp(j['started']))/60
        measured_serial[name]=elapsed*128/behind
    def schedule(collectors,q):
        resources=[0.]*(collectors//2);ready=[];overrides={};finished={}
        def service(m,s,v):
            ticket=training.get(f'w62-e-streams-{m.lower()}-s{s}-v{v:03d}-93c793039076')
            cached=bool(ticket.get('w62_m1_execution')) if ticket else v>=registration['first_new_training_version'][m.lower()+'-s'+s]
            if not cached:return percentile(old[m],q)
            implementation=(ticket or {}).get('w62_m1_execution') or {}
            if implementation.get('gpu_material_writer') and not implementation.get('deflate_components') and measured_serial:
                return measured_serial.get(ticket['job'],percentile(measured_serial.values(),q))
            vals=fast[m] if len(fast.get(m,[]))>=3 else pooled
            value=percentile(vals,q)
            if q>.5 and len(vals)<3:value=max(value,percentile(old[m],q))
            return value
        for (m,s),n in sorted(used.items()):
            v=n//256
            if v>=32 or any(b[:2]==(m,s) for b in blocked):continue
            j=training.get(f'w62-e-streams-{m.lower()}-s{s}-v{v:03d}-93c793039076')
            due=0.
            if j and j['state']=='ended' and j.get('exit_code')==0:
                due=max(0.,percentile(credit[m],q)-(now.timestamp()-timestamp(j['ended']))/60);v+=1
                if v==32:finished[m,s]=due;continue
            elif j and j['state']=='running':
                overrides[m,s,v]=max(0.,service(m,s,v)-(now.timestamp()-timestamp(j['started']))/60)
            order=0 if j and j['state']=='running' else timestamp(j['registered']) if j else now.timestamp()
            heapq.heappush(ready,(due,order,m,s,v))
        while ready:
            due,_,m,s,v=heapq.heappop(ready);free=heapq.heappop(resources)
            released=max(due,free)+overrides.get((m,s,v),service(m,s,v))
            heapq.heappush(resources,released)
            credited=released+percentile(credit[m],q)
            if v==31:finished[m,s]=credited
            else:heapq.heappush(ready,(credited,now.timestamp()+credited*60,m,s,v+1))
        return dict(effective_collectors=collectors,service_and_credit_quantile=q,
                    first_earned_8192=at(min(finished.values(),default=0.)),
                    final_eligible_head_8192=at(max(finished.values(),default=0.)),
                    remaining_h=max(finished.values(),default=0.)/60)
    def med(predicate):
        return median(minutes(j) for j in complete if predicate(j['job']))
    native_costs = native_stage_costs(jobs, ledger)
    durations = case_weighted_costs(native_costs, WINDOW_SECONDS)
    original = case_weighted_costs(native_costs, ORIGINAL_SECONDS)
    F=ROOT/'work/w62/w62-f16-world-response-v4'
    count={k:len(list(F.glob('*/*/'+k+'-*/*/candidate.json'))) for k in ('final','factorial')}
    fone=med(lambda n:n.startswith('w62-f16-v4-final-'))
    ff=[minutes(j) for j in complete if j['job'].startswith('w62-f16-v4-factorial-')]
    four=median(ff) if ff else med(lambda n:n.startswith('w62-f16-v4-train-'))*70/38
    hrs=((96-count['final'])*fone+(96-count['factorial'])*four/4)/60.
    recent={str(h):sum(u for t,u in updates if now.timestamp()-t<h*3600)/h for h in (2,4,6,8)}
    return dict(asof_shanghai=now.isoformat(timespec='seconds'),cached_formal_proof=first['job'],
        E_used=sum(used.values()),E_remaining=122880-sum(used.values()),updated_batches=sum(used.values())//256,
        E_finished_8192=sum(n>=8192 for n in used.values()),preexisting_head_blockers=blocked,
        cached_batches=examples,sample_count=len(pooled),cached_service_min_median=median(pooled),
        per_head_cutover=registration['first_new_training_version'],
        E_exec_last8h_completed_to_credit_min_median=(median(credit['E-exec']) if credit['E-exec'] else None),
        E_trailing_credited_used_per_hour=recent,monolithic_job_projected_total_min=measured_serial,training_scenarios=([] if sum(used.values())==122880 else
            [schedule(c,q) for c,q in ((16,.5),(12,.5),(10,.5),(8,.5),(8,.75),(6,.75),(4,.75))]),
        assumptions='Completed real cached collection leases supply timings. Ungraded cached methods use pooled cached service. Existing tickets use their registered implementation. Slow scenarios keep the prior measured upper quartile if there are fewer than three cached samples. Per-method collection-to-update delays use ordinary updates from the preceding eight hours; completed or running parts count once.',
        F_train_pairs=len(list(F.glob('*/*/train-*/outcome.json'))),F_unseen_queries=count['final'],F_factorial_queries=count['factorial'],
        F_remaining_eval_slot_hours=hrs,F_unseen_minutes_per_case=fone,F_factorial_minutes_per_four=four,
        old_mechanism_planned=120,native_mechanism_minutes=durations,learned_mechanism_slot_hours_if_all_eligible=sum(durations.values()),
        conditional_original_minutes=original,original_slot_hours_if_all_advance=30*sum(original.values())/60,
        native_stage_costs_by_case=native_costs,
        remaining_native_slot_hours_if_all_advance=sum(row['remaining_slot_h'] for stages in native_costs.values() for row in stages.values()),
        E600_from_native_X_if_missing=False,
        delivery_explanation='Evaluations begin as heads freeze. Learned full native leases calibrate only their own material and stage. The common physics pool, media, GitHub delivery and H readback share resources. ETA is a scenario, never a deadline.',
        deadline=None)


if __name__=='__main__':
    d=estimate();write(OUT/'completion-estimate.json',d)
    print(d['asof_shanghai'],d['E_used'],d['E_remaining'],d['sample_count'],d['cached_service_min_median'],
          d['training_scenarios'],d['F_unseen_queries'],d['F_factorial_queries'],d['F_remaining_eval_slot_hours'],flush=True)
