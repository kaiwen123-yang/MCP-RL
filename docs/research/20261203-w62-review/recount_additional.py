"""Read-only supplementary W62 material, curve, motion and F overlap recounts.

No project module is imported: only committed JSON receipts are read.
"""
from pathlib import Path
from collections import Counter
import json
import math
import statistics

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

B = R/'results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w62'
E = B/'learning/w62-e-b0-execution-v1/runs/93c793039076'
paths = []

def read(p):
    paths.append(str(p.relative_to(R)))
    return json.loads(p.read_text())

def save(name, obj):
    (O/name).write_text(json.dumps(obj, ensure_ascii=False, indent=2)+'\n')

def desc(a):
    a = sorted(a)
    n = len(a)
    if not n:
        return {'n': 0}
    def pct(p):
        x = (n-1)*p
        i = int(x)
        return a[i] + (a[min(n-1, i+1)]-a[i])*(x-i)
    return dict(n=n, min=a[0], q25=pct(.25), median=pct(.5), q75=pct(.75), max=a[-1])

curves = [read(p) for p in sorted((E/'curve-metrics').rglob('*.json'))]
curve_rows = []
for method in sorted({x['method'] for x in curves}):
    for version in sorted({x['version'] for x in curves if x['method'] == method}):
        a = [x for x in curves if x['method'] == method and x['version'] == version]
        curve_rows.append(dict(method=method, version=version, n=len(a),
            success=sum(x['task_success'] for x in a),
            modes=[sum(x['issued_modes'][i] for x in a) for i in range(3)],
            swings=sum(x['actual_swings'] for x in a),
            guided=sum(x['actual_guided_swings'] for x in a),
            steps=sum(x['physical_steps'] for x in a),
            duration=desc([x['deterministic_trajectory_s'] for x in a])))
save('E_curve_recount.json', dict(rows=curve_rows, n=len(curves)))

a = read(B/'material/registered-revisit.json')
windows = a['fixed_controller_windows']
materials = sorted({x['identity']['material'] for x in windows})
metrics = ['conditioned_soft_force_RMSE_N', 'conditioned_bearing_force_RMSE_N',
    'prospective_eight_ms_bearing_RMSE_N', 'empirical_bearing_error_band_coverage',
    'zero_traction_cell_residual_RMSE_mm', 'normal_force_cap_mean_headroom_N']
aggregates = {}
for method in windows[0]['methods']:
    values = {}
    for metric in metrics:
        # Equal material weighting; equal squared errors within each material.
        # Missing residual estimates remain missing, not silently zero.
        by_material = []
        for material in materials:
            xs = [w['methods'][method][metric] for w in windows if w['identity']['material'] == material]
            xs = [x for x in xs if x is not None]
            if xs:
                by_material.append(statistics.mean([x*x for x in xs]) if 'RMSE' in metric else statistics.mean(xs))
        value = statistics.mean(by_material) if by_material else None
        if value is not None and 'RMSE' in metric:
            value = math.sqrt(value)
        ref = a['material_balanced_estimates']['all'][method]['equal_material_then_equal_window'][metric]
        assert (value is None and ref is None) or abs(value-ref)<1e-9, (method, metric, value, ref)
        values[metric] = value
    aggregates[method] = values
same_radius = read(B/'material/registered-reload-basis.json')
save('A_recount.json', dict(materials=materials, windows=len(windows),
    computational_replays=sum(len(w['methods']) for w in windows),
    reused_support_frames=sum(w['actual_support_frames'] for w in windows),
    reused_query_frames=sum(w['actual_query_frames'] for w in windows),
    new_physics=0, aggregates=aggregates,
    per_window=[dict(**w['identity'], methods={k:v['conditioned_soft_force_RMSE_N'] for k,v in w['methods'].items()}) for w in windows],
    same_radius_coverage=same_radius['equally_weighted_four_material_coverage_with_the_same_error_radius']))

motion = []
for p in sorted((B/'motion/observations').glob('*.json')):
    x = read(p)
    r = x['result']
    motion.append(dict(id=p.stem, path=str(p.relative_to(R)), originals=x['originals'],
        result=r, support_steps=x['support']['physical_steps'],
        short=x['paired_scores_same_physical_window'].get('short'),
        recovered=x['paired_scores_same_physical_window'].get('recovered')))
save('B_C_motion_recount.json', dict(n=len(motion), unique_original_paths=len({r['originals'] for r in motion}),
    query_steps=sum(r['result']['query_steps'] for r in motion),
    support_steps=sum(r['support_steps'] for r in motion),
    statuses=dict(Counter(r['result']['reason'] for r in motion)),
    returned=sum(r['result']['route_returned'] for r in motion),
    missing_pair_score_receipts=[r['id'] for r in motion if r['short'] is None],
    short_matches=sum(r['short']['matches'] for r in motion if r['short'] is not None),
    recovered_matches=sum(r['recovered']['matches'] for r in motion if r['recovered'] is not None),
    rows=motion))

f = []
for p in sorted((B/'joint/observations/v4').rglob('outcome.json')):
    x = read(p)
    if x['phase'] != 'final':
        continue
    for name, query in zip(x['query_names'], x['queries']):
        for event in x['video'][name].get('material_event_pts', []):
            gap = event['reload_pts']-event['release_pts']
            valid_gap = 0<gap<3 if x['gap_regime'] == 'short' else 6<=gap<=16
            f.append({k:x[k] for k in ['arm','seed','index','specimen','case','gap_regime']} | dict(
                success=query['success'], path=str(p.relative_to(R)),
                gap_s=gap, overlap_mm2=event['overlap_m2']*1e6,
                source_event_span_ms=(event['release_pts']-event['source_pts'])*1e3,
                matched=bool(valid_gap and event['overlap_m2']>0)))
m = [r for r in f if r['matched']]
assert len(m) == 33
summary = dict(final_queries=96, physical_queries_with_pairs=len({r['path'] for r in f}), pairs=len(f),
    matched_successes=len(m), matched_area_mm2=desc([r['overlap_mm2'] for r in m]),
    matched_source_event_span_ms=desc([r['source_event_span_ms'] for r in m]),
    area_thresholds_mm2={str(t):sum(r['overlap_mm2']<t for r in m) for t in [.01,.1,1,5,10,100]},
    by_case={case:dict(n=len(xs := [r for r in m if r['case']==case]),
        area=desc([r['overlap_mm2'] for r in xs]),
        source_event_span_ms=desc([r['source_event_span_ms'] for r in xs])) for case in ['A','B']},
    scope='Geometry from committed video event ledger; source event to release is not proven full stance or load integral. No source force/impulse in these receipts.')
save('F_final_area_recount.json', dict(summary=summary, pairs=f))

# Mechanical components are retained in the companion per-physical-query report.
# Match its immutable identity, cost and success back to each individual outcome.
detail = read(B/'joint/f16-mixed-results.json')
finals = {}
for identity, result in detail['outcomes'].items():
    if result['phase'] != 'final':
        continue
    receipt = read(B/'joint/observations/v4'/identity/'outcome.json')
    assert len(result['queries']) == len(receipt['queries']) == 1
    query, original = result['queries'][0], receipt['queries'][0]
    assert query['cost'] == original['joint_cost']
    assert query['success'] == original['success']
    assert query['n_steps'] == original['query_steps']
    assert query['prefix_sha256'] == receipt['physical_support_digest']
    finals[identity] = query
breakdown = {}
for arm in ['independent','A_then_C','alternating','simultaneous']:
    selected = [v for k,v in finals.items() if k.startswith(arm+'/')]
    assert len(selected) == 24
    fields = ['cost','physical_cost','calibration_cost','tracking_MAE_N','progress_m',
        'home_error_m','slip_m','max_Fz_N','work_J']
    breakdown[arm] = {field:statistics.mean(q[field] for q in selected) for field in fields}
    breakdown[arm].update(success=sum(q['success'] for q in selected),
        non_history_cost_mean=statistics.mean(q['cost']-10*(not q['success']) for q in selected))
save('F_final_breakdown.json', breakdown)
paired = []
for seed in [6281,6282,6283]:
    pairs = [(finals[f'independent/{seed}/final-{i:02}'],
              finals[f'simultaneous/{seed}/final-{i:02}']) for i in range(8)]
    paired.append(dict(seed=seed, n=8,
        independent_success=sum(i['success'] for i,j in pairs),
        simultaneous_success=sum(j['success'] for i,j in pairs),
        joint_minus_independent_cost=statistics.mean(j['cost']-i['cost'] for i,j in pairs),
        joint_minus_independent_without_history_penalty=statistics.mean(
            j['cost']-i['cost']+10*(int(j['success'])-int(i['success'])) for i,j in pairs)))
discordant = []
for seed in [6281,6282,6283]:
    for i in range(8):
        first = finals[f'independent/{seed}/final-{i:02}']
        second = finals[f'simultaneous/{seed}/final-{i:02}']
        if first['success'] != second['success']:
            discordant.append(dict(seed=seed, index=i, independent=first, simultaneous=second))
save('F_final_paired.json', dict(by_seed=paired, discordant=discordant,
    exploratory_exact_discordant_two_sided_p=1.0 if len(discordant)==1 else None,
    note='3 learning seeds, 8 shared materials; queries and ticks are not independent replicates. No confirmatory superiority claim.'))
save('read_manifest_additional.json', dict(count=len(set(paths)), files=sorted(set(paths))))
print(json.dumps(dict(curves=len(curves), materials=len(materials), A_replays=48,
    motion=len(motion), motion_status=dict(Counter(r['result']['reason'] for r in motion)),
    motion_returned=sum(r['result']['route_returned'] for r in motion),
    motion_short=sum(r['short']['matches'] for r in motion if r['short'] is not None),
    motion_recovered=sum(r['recovered']['matches'] for r in motion if r['recovered'] is not None),
    F_overlap=summary), indent=2))
