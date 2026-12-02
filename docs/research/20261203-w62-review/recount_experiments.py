"""Read-only W62 experiment recount from individual committed JSON receipts."""
from pathlib import Path
from collections import Counter,defaultdict
import json,statistics,math
import argparse

_parser = argparse.ArgumentParser(description=__doc__)
_parser.add_argument('--repo', type=Path, required=True, help='Absolute path to the repository; read only.')
_parser.add_argument('--out', type=Path, required=True, help='Output directory for new audit files.')
_args = _parser.parse_args()
if not _args.repo.is_absolute():
    _parser.error('--repo must be an absolute repository path')
R = _args.repo.resolve()
O = _args.out.resolve()
if not R.is_dir():
    _parser.error('--repo must name an existing directory')
if O == R or R in O.parents:
    _parser.error('--out must be outside the repository to protect original receipts')
O.mkdir(parents=True, exist_ok=True)

B=R/'results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w62'
E=B/'learning/w62-e-b0-execution-v1/runs/93c793039076'
read_paths=[]
def read(p):
    read_paths.append(str(p.relative_to(R)))
    return json.loads(p.read_text())
def mean(xs):return sum(xs)/len(xs) if xs else None
def rng(xs):return [min(xs),max(xs)] if xs else None

out={'scope':'Repository receipts read only; no live server access, no simulations.'}
train=[]
for d in sorted(E.iterdir()):
    if not d.is_dir() or not d.name.startswith(('ppo-','spo-','e-fisher-','e-nominal-','e-exec-')):continue
    rows=[read(p) for p in sorted(d.glob('train-*.json'))]
    canon=[x for x in rows if x.get('status')=='updated']
    train.append({'head':d.name,'receipts':len(rows),'updated':len(canon),
        'used':sum(x['new_used'] for x in canon),'requested':sum(x['requested'] for x in canon),
        'closed':sum(x['closed'] for x in canon),'excluded':sum(x['excluded'] for x in canon),
        'physical_steps':sum(x['new_physical_steps'] for x in canon),
        'response_steps':sum(x['new_response_physical_steps'] for x in canon),
        'actor_steps':sum(x['algorithm']['accepted_actor_steps'] for x in canon),
        'critic_updates':sum(x['algorithm']['critic_updates'] for x in canon),
        'imagined':sum(x['algorithm']['imagined'] for x in canon),
        'episode_reasons':dict(Counter(z['terminal_kind'] for x in canon for ep in x['episodes'].values() for z in ep)),
        'distinct_batch_event_digests':len(set(x['distinct_event_digest'] for x in canon))})
out['E_heads']=train
out['E_totals']={k:sum(x[k] for x in train) for k in ['updated','used','requested','closed','excluded','physical_steps','response_steps','actor_steps','critic_updates','imagined']}

physical=[]
for p in sorted((E/'final-evaluation').rglob('*-physical.json')):
    x=read(p);x['_path']=str(p.relative_to(R));x['_id']=p.name.removesuffix('-physical.json');physical.append(x)
out['E_native_all']={'n':len(physical),'by_stage':dict(Counter(x['stage']for x in physical)),
    'by_evaluator':dict(Counter(str(x.get('evaluator_identity'))for x in physical)),
    'by_status':dict(Counter(x['stage_status'] for x in physical)),'steps':sum(x['physical_samples']for x in physical)}
learned_native=[x for x in physical if '-v032-'in x['_id'] and x['stage'].startswith('E')]
out['E_learned_original']={'n':len(learned_native),'by_stage':dict(Counter(x['stage']for x in learned_native)),
    'by_status':dict(Counter(x['stage_status']for x in learned_native)),
    'per_head':{h:{x['case']+'/'+x['stage']:x['stage_status']for x in learned_native if x['head']==h}for h in sorted(set(x['head']for x in learned_native))},
    'E600_first_completion_s':rng([x['first_completion_s']for x in learned_native if x['stage']=='E600']),
    'E600_hold_s':rng([x['final_hold_s']for x in learned_native if x['stage']=='E600'])}
for label, xs in [('learned_legacy',[x for x in physical if '-v032-'in x['_id'] and x['stage']in['short','recovered']]),
                  ('control_legacy',[x for x in physical if '-v000-'in x['_id'] and x['stage']in['short','recovered']])]:
    full=[x for x in xs if x['stage_status']=='mechanism_criteria_unmet']
    ts=[t for x in full for t in x['mechanism']['targets']]
    out['E_'+label]={'n':len(xs),'full':len(full),'statuses':dict(Counter(x['stage_status']for x in xs)),
        'steps':sum(x['physical_samples']for x in xs),'physical_s':sum(x['physical_s']for x in xs),
        'full_targets':len(ts),'achieved':sum(t['achieved']for t in ts),
        'no_source':sum(t['source_loads']==0 for t in ts),
        'source_without_pair':sum(t['source_loads']>0 and t['source_target_pairs']==0 for t in ts),
        'pair_without_match':sum(t['source_target_pairs']>0 and not t['achieved']for t in ts),
        'full_body_traversals':dict(Counter(x['mechanism']['body_traversals']for x in full)),
        'full_home_stable':sum(x['mechanism']['home_stable']for x in full),
        'interruptions':[{k:x.get(k)for k in ['_id','stage','physical_s','stage_status','reason','error','raw']}for x in xs if x['stage_status']!='mechanism_criteria_unmet'],
        'by_head':{h:{'n':len(ys:=[x for x in xs if x['head']==h]),'achieved':sum(x['mechanism']['achieved'] for x in ys),'statuses':dict(Counter(x['stage_status'] for x in ys))}for h in sorted(set(x['head']for x in xs))}}
curves=[]
for p in sorted((E/'curve-metrics').rglob('*.json')):
    x=read(p);x['_path']=str(p.relative_to(R));curves.append(x)
out['E_curve_schema']={'n':len(curves),'keys':list(curves[0])if curves else []}
reach=[]
for p in sorted((E/'reachable-evaluation/456c74e8c3e4').glob('*/*.json')):
    x=read(p)
    for arm,a in x['arms'].items():
        reach.append(dict(head=p.parent.name,case=x['case'],arm=arm,path=str(p.relative_to(R)),raw=x['raw'],
            **{k:a[k]for k in ['success','reason','query_steps','progress_m','home_error_m','route_returned','same_state_action_changes']},
            source_opportunities=a['history']['source_opportunities'],pairs=a['history']['released_pairs'],matches=a['history']['matches'],
            gaps=[z['gap_s']for z in a['history']['pairs']]))
out['E_reachable']={'runs':len(reach)//3,'queries':len(reach),'steps':sum(x['query_steps']for x in reach),
    'success':sum(x['success']for x in reach),'route_returned':sum(x['route_returned']for x in reach),
    'source_present':sum(x['source_opportunities']>0 for x in reach),'pair_present':sum(x['pairs']>0 for x in reach),
    'matched':sum(x['matches'] for x in reach),
    'by_arm_case':{a+'/'+c:{'n':len(xs:=[x for x in reach if x['arm']==a and x['case']==c]),'success':sum(x['success'] for x in xs),'source_present':sum(x['source_opportunities']>0 for x in xs),'pair_present':sum(x['pairs']>0 for x in xs),'gaps':[g for x in xs for g in x['gaps']],'action_changes':sum(x['same_state_action_changes']for x in xs)} for a in ['shared','private','reset'] for c in ['A','B']}}

f_runs=[];f_queries=[]
for p in sorted((B/'joint/observations/v4').rglob('outcome.json')):
    x=read(p);r={k:x[k]for k in ['phase','arm','seed','index','specimen','case','gap_regime','support_steps','status','updates_A','updates_C']}
    r['path']=str(p.relative_to(R));r['raw']=x['raw'];r['query_count']=len(x['queries'])
    if x['phase']=='train':
        a,b=x['theta_before'],x['theta_after'];r['delta_A_norm']=sum((v-u)**2 for u,v in zip(a[:6],b[:6]))**.5;r['delta_C_norm']=sum((v-u)**2 for u,v in zip(a[6:],b[6:]))**.5
        r['same_physical_cost']=x['queries'][0]['physical_cost']==x['queries'][1]['physical_cost'];r['no_C_both']=all(q['active_C_decisions']==0 for q in x['queries'])
    f_runs.append(r)
    for name,q in zip(x['query_names'],x['queries']):
        z={**{k:r[k]for k in ['phase','arm','seed','index','specimen','case','gap_regime','path','raw']},'name':name,
            **{k:q.get(k)for k in ['completed','success','reason','query_steps','matches','route_returned','active_C_decisions','source_opportunities','physical_progress_m','physical_cost','calibration_cost','joint_cost']},
            'support_rmse_N':q.get('adaptation',{}).get('calibration_rmse_N'),
            'video':x.get('video',{}).get(name,{})}
        f_queries.append(z)
out['F_raw_runs']=len(f_runs)
out['F_by_phase']={p:{'runs':len(xs:=[x for x in f_runs if x['phase']==p]),'queries':len(qs:=[q for q in f_queries if q['phase']==p]),
    'support_steps':sum(x['support_steps']for x in xs),'query_steps':sum(q['query_steps']for q in qs),
    'complete':sum(q['completed']for q in qs),'success':sum(q['success']for q in qs),'route_returned':sum(q['route_returned']for q in qs),
    'A_updates':sum(x['updates_A']for x in xs),'C_updates':sum(x['updates_C']for x in xs)}for p in ['development','train','final','factorial']}
out['F_final_by_arm']={a:{'n':len(qs:=[q for q in f_queries if q['phase']=='final'and q['arm']==a]),'success':sum(q['success']for q in qs),
    'cost_mean':mean([q['joint_cost']for q in qs]),'physical_cost_mean':mean([q['physical_cost']for q in qs]),
    'progress_mean':mean([q['physical_progress_m']for q in qs]),'rmse_mean':mean([q['support_rmse_N']for q in qs]),
    'C_active_runs':sum(q['active_C_decisions']>0 for q in qs)}for a in ['independent','A_then_C','alternating','simultaneous']}
out['F_by_phase_case']={p+'/'+c:{'n':len(qs:=[q for q in f_queries if q['phase']==p and q['case']==c]),'success':sum(q['success']for q in qs),
    'C_active':sum(q['active_C_decisions']>0 for q in qs),'matches':sum(q['matches']for q in qs),'route_returned':sum(q['route_returned']for q in qs)}for p in ['development','train','final','factorial']for c in ['A','B']}
out['F_updates_by_arm']={a:{'pairs':len(xs:=[x for x in f_runs if x['phase']=='train'and x['arm']==a]),'A_updates':sum(x['updates_A']for x in xs),'C_updates':sum(x['updates_C']for x in xs),
    'nonzero_updates':sum(x['delta_A_norm']>0 or x['delta_C_norm']>0 for x in xs),'no_C_pairs':sum(x['no_C_both']for x in xs),
    'calibration_only_changed_pairs':sum(x['same_physical_cost']and x['no_C_both']and(x['delta_A_norm']>0 or x['delta_C_norm']>0)for x in xs)}for a in ['independent','A_then_C','alternating','simultaneous']}
out['F_gap_video_examples']=[{k:q[k]for k in ['phase','arm','seed','index','case','success','active_C_decisions','path','raw','video']}for q in f_queries if q['phase']in['development','final']and(q['case']=='B'and q['success']or q['arm']=='simultaneous'and q['seed']==6281 and q['index']in[0,1])]

O.mkdir(exist_ok=True)
(O/'experiment_counts.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
(O/'F_query_rows.json').write_text(json.dumps(f_queries,ensure_ascii=False,indent=2)+'\n')
(O/'E_reachable_rows.json').write_text(json.dumps(reach,ensure_ascii=False,indent=2)+'\n')
(O/'read_manifest_experiments.json').write_text(json.dumps({'files':sorted(set(read_paths)),'count':len(set(read_paths))},ensure_ascii=False,indent=2)+'\n')
print(json.dumps({k:v for k,v in out.items() if k not in ['E_learned_original','E_learned_legacy','E_control_legacy','F_gap_video_examples','E_heads']},ensure_ascii=False,indent=2))
