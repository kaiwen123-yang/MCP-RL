"""Read-only recount of committed W61 artifacts; no simulation or training."""
from pathlib import Path
from collections import Counter, defaultdict
import json

ROOT = Path(__file__).resolve().parents[3]
B = ROOT / 'results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w61'
E = B / 'learning/e61-hybrid-m1-01'
OUT = Path(__file__).resolve().with_name('experiment_counts.json')
result = {}
heads = []
for d in sorted(E.iterdir()):
    if not d.is_dir() or not d.name.startswith(('ppo-', 'spo-', 'e-score-', 'e-fisher-')):
        continue
    receipts = list(d.glob('train-*.json'))
    canonical = []
    for p in receipts:
        x = json.loads(p.read_text())
        if x.get('status') == 'updated' and p.stem == f"train-{x['version']:03d}":
            canonical.append(x)
    heads.append({
        'head': d.name, 'raw_receipts': len(receipts),
        'canonical_updated': len(canonical),
        'used': sum(x['algorithm']['distinct_real_used'] for x in canonical),
        'actor_steps': sum(x['algorithm'].get('accepted_actor_steps', 0) for x in canonical),
        'critic_updates': sum(x['algorithm'].get('critic_updates', 0) for x in canonical),
        'imagined': sum(x['algorithm'].get('imagined', 0) for x in canonical),
        'episode_reasons': dict(Counter(z['reason'] for x in canonical for c in x['cases'] for z in c['episodes'])),
    })
result['training_heads'] = heads
for group, selected in [('formal', [x for x in heads if not x['head'].startswith('e-fisher')]), ('fisher', [x for x in heads if x['head'].startswith('e-fisher')])]:
    result[group] = {k: sum(x[k] for x in selected) for k in ['canonical_updated','used','actor_steps','critic_updates','imagined']}

summaries = []
for p in sorted((E / 'final-evaluation').rglob('*-summary.json')):
    x=json.loads(p.read_text())
    x.setdefault('id',p.name.removesuffix('-summary.json'))
    summaries.append(x)
assert len({x['id'] for x in summaries}) == len(summaries)
result['all_summary_count'] = len(summaries)
result['all_summary_statuses'] = dict(Counter(x['stage_status'] for x in summaries))
result['by_stage'] = {}
for stage in sorted(set(x['stage'] for x in summaries)):
    xs = [x for x in summaries if x['stage'] == stage]
    result['by_stage'][stage] = {'n': len(xs), 'statuses': dict(Counter(x['stage_status'] for x in xs)), 'physical_s': sum(x['physical_s'] for x in xs)}
longs = [x for x in summaries if x['stage'] in ['short','recovered']]
for label, xs in [('long_all', longs), ('long_full', [x for x in longs if x['stage_status'] == 'mechanism_criteria_unmet'])]:
    ts = [t for x in xs for t in x['mechanism']['targets']]
    result[label] = {
        'n': len(xs), 'statuses': dict(Counter(x['stage_status'] for x in xs)),
        'physical_s': sum(x['physical_s'] for x in xs),
        'targets': len(ts), 'achieved': sum(t['achieved'] for t in ts),
        'no_source': sum(t['source_loads'] == 0 for t in ts),
        'no_source_target_pairs': sum(t['source_target_pairs'] == 0 for t in ts),
        'body_completed_targets': sum(t['body_completed'] for t in ts),
        'home_stable_runs': sum(x['mechanism']['home_stable'] for x in xs),
        'body_traversals_counts': dict(Counter(x['mechanism']['body_traversals'] for x in xs)),
        'achieved_counts': dict(Counter(x['mechanism']['achieved'] for x in xs)),
    }
result['long_by_head'] = {}
for head in sorted(set(x['head'] for x in longs)):
    xs=[x for x in longs if x['head']==head]
    result['long_by_head'][head] = {'n':len(xs),'status':dict(Counter(x['stage_status'] for x in xs)),'achieved':sum(x['mechanism']['achieved'] for x in xs),'physical_s':sum(x['physical_s'] for x in xs)}

I = Path(__file__).resolve().with_name('interruption_classification.json')
if I.exists():
    raw_interruptions = json.loads(I.read_text())
    result['technical_interruption_raw_root_causes'] = dict(Counter(x['kind'] for x in raw_interruptions))
    result['technical_interruption_physical_height_ranges'] = {'lowest_min_body_height_m':min(x['min_body_height_m'] for x in raw_interruptions),'lowest_final_body_height_m':min(x['final_body_height_m'] for x in raw_interruptions)}

f = json.loads((B/'joint/w61-f-ac-joint-real-v2/result.json').read_text())
result['F_recount'] = {}
for arm, seeds in f['by_arm'].items():
    pairs=[p for ps in seeds.values() for p in ps]
    result['F_recount'][arm] = {'seeds':len(seeds),'pairs':len(pairs),'real_queries':2*len(pairs),'success_queries':sum(sum(p['success_plus_minus']) for p in pairs),'query_substeps':sum(sum(p['physical_steps_plus_minus']) for p in pairs),'support_all_equal':all(p['support_equal'] for p in pairs),'both_heads_changed_pairs':sum(p['A_delta_norm'] != 0 and p['C_delta_norm'] != 0 for p in pairs)}
result['F_recorded_aggregates'] = {k:f[k] for k in ['training_pairs','training_real_queries','training_real_query_substeps','training_physical_s_including_support','summed_rollout_cpu_hours','summed_rollout_wall_s','actual_simultaneous_two_head_updates','matched_unseen','factorial']}
OUT.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({'formal_used':result['formal']['used'],'final_summaries':result['all_summary_count'],'long_full_targets':result['long_full']['targets'],'F_pairs':result['F_recorded_aggregates']['training_pairs']},ensure_ascii=False))
