"""E/F ITT denominators, exact reused branches, per-seed/material estimates and crossed-cluster intervals."""
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from w63.ef import ARMS, METHODS, LEVELS
from w63.ef_generation import job_path
from w63.ef_cost import JOBS,write
from w63.ef_metrics import matched_work

def read(path):
    return json.loads(path.read_text()) if path.is_file() else None

def receipt(name):
    return read(job_path(name)/'receipt.json') or {}

def available(r):
    return bool(r and r.get('query_steps',0)>0 and r.get('reason')!='technical_interruption')

def metrics(r):
    p=r.get('metrics') or {}
    return dict(completion=float(bool(r['success'])),elapsed_s=r['query_end_s']-r['query_start_s'],
                route_progress_m=r.get('progress_m'),home_error_m=r.get('home_error_m'),work_J=r.get('absolute_work_J'),
                force_tracking_MAE_N=r.get('force_tracking_MAE_N'),slip_m=r.get('slip_m'),
                sinkage_m=p.get('peak_soft_sinkage_m'),matched_load_height_change_m=(p.get('matched_load_recovery') or {}).get('height_difference_m'),reload_gap_s=p.get('achieved_reload_gap_s'),
                impact_peak_p95_N=p.get('impact_peak_p95_N'),impact_impulse_p95_Ns=p.get('impact_impulse_p95_Ns'))

def grouped(rows):
    groups=defaultdict(list)
    for r in rows: groups[r['arm']].append(r)
    def summarize(items):
        observed=[r['r'] for r in items if available(r['r'])]
        present=[r['r'] for r in items if r['r']]
        reasons=Counter(r.get('reason','unrun_predecessor') for r in present)
        wins=sum(bool(r.get('success')) for r in observed)
        return dict(registered=len(items),measured=len(observed),natural_physical_or_task_failure=len(observed)-wins,
                    completed= wins,source_missing_receipts=sum(x.get('source_missing') is True for x in present),
                    technical_or_no_query=len(items)-len(observed),receipt_reasons=dict(reasons),
                    completion_lower_ITT=wins/len(items),completion_upper_if_all_unknown_succeed=(wins+len(items)-len(observed))/len(items))
    return {arm:dict(total=summarize(items),
                     by_seed={str(seed):summarize([r for r in items if r['seed']==seed]) for seed in sorted({r['seed'] for r in items})},
                     by_material={str(m):summarize([r for r in items if r['material']==m]) for m in sorted({r['material'] for r in items})})
            for arm,items in groups.items()}

def uncertainty(data):
    # Resample independently across the two experimental units, preserve paired A/B cases within each cell.
    if not data:return dict(eligible_pairs=0,estimate=None,ci95=None)
    seeds=sorted({d[0] for d in data});mats=sorted({d[1] for d in data})
    value=np.zeros((len(seeds),len(mats)));count=np.zeros_like(value)
    byseed=defaultdict(list);bymat=defaultdict(list)
    for seed,mat,delta in data:
        i,j=seeds.index(seed),mats.index(mat)
        value[i,j]+=delta;count[i,j]+=1;byseed[seed].append(delta);bymat[mat].append(delta)
    rng=np.random.default_rng(630550)
    sw=rng.multinomial(len(seeds),np.ones(len(seeds))/len(seeds),4000)
    mw=rng.multinomial(len(mats),np.ones(len(mats))/len(mats),4000)
    vals=(sw@value*mw).sum(1);ns=(sw@count*mw).sum(1); draws=vals[ns>0]/ns[ns>0]
    resolved=len(seeds)>=2 and len(mats)>=2
    return dict(eligible_pairs=len(data),seed_clusters=len(seeds),material_clusters=len(mats),
        estimate=float(value.sum()/count.sum()),ci95=np.quantile(draws,[.025,.975]).tolist() if resolved else None,
        by_seed={str(s):float(np.mean(a)) for s,a in byseed.items()},
        by_material={str(m):float(np.mean(a)) for m,a in bymat.items()})

def contrast(rows,model,reference):
    lookup={(r['arm'],r['seed'],r['material'],r['case']):r['r'] for r in rows}
    differences=defaultdict(list);attempted=0;changed_context=0
    for (arm,s,m,c),r in lookup.items():
        if arm!=model:continue
        attempted+=1;other=lookup.get((reference,s,m,c))
        if not available(r) or not available(other):continue
        if r.get('source_prefix_sha256')!=other.get('source_prefix_sha256'):
            changed_context+=1;continue
        observed=metrics(r);paired=metrics(other)
        for metric,v in observed.items():
            if v is not None and paired[metric] is not None:differences[metric].append((s,m,v-paired[metric]))
        mw=matched_work(r.get('metrics'),other.get('metrics'))
        if mw is not None:differences['work_per_matched_outward_m_J_m'].append((s,m,mw))
    return dict(reference=reference,paired_order='method minus reference',registered_pairs=attempted,
                prefix_mismatch=changed_context,measures={k:uncertainty(v) for k,v in differences.items()})

def entry(arm,seed,m,c,r):
    return dict(arm=arm,seed=seed,material=m,case=c,r=r)

def learning(job):
    path=JOBS/job
    events=set();qualified=Counter();train_heads={};rows=[];stoch=[];curve=[];total_used=0
    for s in range(6301,6306):
        for method in METHODS:
            head=f'{method}-{s}';observed=0;closed=0;updates=0;extra=0
            for v in range(1,33):
                name=f'E-train-{method}-{s}-{v:02d}';r=receipt(name)
                if not r:continue
                closed+=1;extra+=r.get('extra_response_physics_steps',0)
                if not r.get('used'):continue
                ids=read(job_path(name)/'used-event-ids.json')
                if not ids or len(ids)!=r['used'] or events.intersection(ids) or len(set(ids))!=len(ids):
                    raise ValueError(f'Invalid actual used event ledger {name}')
                events.update(ids);observed+=len(ids);updates+=r.get('policy_updates',0)
            total_used+=observed;train_heads[head]=dict(registered_used=8192,distinct_used=observed,missing=8192-observed,
                                        batch_receipts=closed,policy_updates=updates,additional_response_steps=extra)
            for c in 'AB':
                for v in (8,16,32):
                    curve.append(entry(method+f'-{v*256}',s,630801,c,receipt(f'E-curve-{method}-{s}-{v:02d}-{c}')))
                for m in range(630901,630913):
                    rows.append(entry(method,s,m,c,receipt(f'E-greedy-{method}-{s}-{c}-{m}')))
                for m in range(630801,630805):
                    stoch.append(entry(method,s,m,c,receipt(f'E-stochastic-{method}-{s}-{c}-{m}')))
                for level in LEVELS:
                    r=receipt(f'E-qualify-{method}-{s}-{c}-{level}')
                    qualified[(level,r.get('stage_status') or r.get('status') or 'unrun')]+=1
    totals=grouped(rows)
    out=dict(training_registered=204800,real_used=total_used,heads=train_heads,
             curve_ITT=grouped(curve),stochastic_ITT=grouped(stoch),primary_ITT=totals,
             original_qualification={l:{s:n for (lv,s),n in qualified.items() if lv==l} for l in LEVELS},
             planned_original_upper=200,primary_contrasts={m:contrast(rows,m,'PPO') for m in METHODS if m!='PPO'})
    write(path/'analysis.json',out)
    return dict(status='completed',primary_logical=600,curve_logical=150,stochastic_logical=200,registered_used=204800,real_used=total_used)

def joint(job):
    primary=[];auto=[];factor=[];memory=[];pairs=queries=0;pair_cases=Counter();sources=set()
    for s in range(6381,6386):
        for a in ARMS:
            for i in range(24):
                r=receipt(f'F-pair-{a}-{s}-{i:02d}')
                pairs+=r.get('real_pairs',0);queries+=r.get('real_queries',0)
                if r.get('real_pairs'):pair_cases[(a,s,r['case'])]+=1
            for c in 'AB':
                for m in range(630801,630805):
                    r=receipt(f'F-autonomous-{a}-{s}-{c}-{m}');b=r.get('observations',{})
                    auto.append(entry(a,s,m,c,b.get('A1C1.shared')))
                for m in range(630901,630913):
                    r=receipt(f'F-final-{a}-{s}-{c}-{m}');b=r.get('observations',{})
                    shared=b.get('A1C1.shared')
                    primary.append(entry(a,s,m,c,shared))
                    if a!='simultaneous':continue
                    for n in ('A0C0','A1C0','A0C1','A1C1'):
                        factor.append(entry(n,s,m,c,shared if n=='A1C1' else b.get(n)))
                    for scope in ('planner_only','whole_belief_and_provider'):
                        for v in ('shared','private_per_foot','reset','age_only'):
                            memory.append(entry(scope+'.'+v,s,m,c,shared if v=='shared' else b.get(scope+'.'+v)))
                    if not shared:continue
                    k=r['shared_reuse_key'];aliases=r['reuses']
                    if any(aliases[z]!='A1C1.shared' for z in ('factorial.A1C1','planner_only.shared','whole_belief_and_provider.shared')):
                        raise ValueError('Contradictory reuse targets')
                    for name,branch in b.items():
                        if branch.get('source_prefix_sha256')!=k['source_prefix_sha256'] or branch['query_rng']!=k['query_rng']:
                            raise ValueError('Mismatched common physical support or query RNG')
                    if shared['visibility']!='shared' or shared['scope']!='whole_belief_and_provider':
                        raise ValueError('Unexpected shared comparator')
                    for n,branch in b.items():
                        if n.startswith(('A0','A1')) and n!='A1C1.shared':continue
                        if branch.get('query_steps',0)>0:
                            sid=branch['native_path']
                            if sid in sources:raise ValueError('Duplicate native query across distinct cells')
                            sources.add(sid)
    # Paired A/C interaction contrast on the four frozen configurations.
    g=defaultdict(dict)
    for x in factor:g[(x['seed'],x['material'],x['case'])][x['arm']]=x['r']
    ints=defaultdict(list)
    for (s,m,c),combo in g.items():
        if not all(available(r) for r in combo.values()):continue
        values={k:metrics(v) for k,v in combo.items()}
        for metric in values['A0C0']:
            if all(v[metric] is not None for v in values.values()):
                ints[metric].append((s,m,values['A1C1'][metric]-values['A1C0'][metric]-values['A0C1'][metric]+values['A0C0'][metric]))
    contrasts={a:contrast(primary,a,'independent') for a in ARMS if a!='independent'}
    ablations={scope+'.'+v:contrast(memory,scope+'.'+v,scope+'.shared') for scope in ('planner_only','whole_belief_and_provider') for v in ('reset','age_only','private_per_foot')}
    out=dict(training=dict(planned_pairs=480,real_pairs=pairs,planned_train_queries=960,real_train_queries=queries,
                measured_pairs_by_head_case={'/'.join(map(str,k)):v for k,v in pair_cases.items()}),
             primary_ITT=grouped(primary),autonomous_development_ITT=grouped(auto),factorial_ITT=grouped(factor),
             visibility_ITT=grouped(memory),factorial_interaction={k:uncertainty(v) for k,v in ints.items()},
             primary_contrasts=contrasts,scope_contrasts=ablations,physical_unique_visibility_receipts=len(sources),
             visibility_logical=960,visibility_expected_unique=840,visibility_additional_physical_planned=720,
             factorial_logical=480,factorial_additional_physical_planned=360,shared_from_final_if_exactly_matched=120)
    write(JOBS/job/'analysis.json',out)
    return dict(status='completed',planned_training_pairs=480,real_training_pairs=pairs,real_training_queries=queries,
                primary_logical=480,factorial_logical=480,visibility_logical=960,autonomous_logical=160,
                visibility_unique=len(sources),visibility_planned_unique=840)
