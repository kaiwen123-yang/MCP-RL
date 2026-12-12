"""P03 F06 post hoc accounting, on the same covered events at all forecast stages.

A persistent difference means a different closest load-allocation target on
the recorded nominal response. It cannot identify an alternative outcome.
"""
from collections import Counter
from pathlib import Path
import argparse
import json
import os

import numpy as np
from scipy.optimize import linear_sum_assignment

from .cdaudit import put, read, sha, ensure, FLAGS

SOURCE = Path('/root/autodl-tmp/MCP-RL-p03-09f27bc77ce9/work/p03/P03-dev-F06')
DIGESTS = {
    'combined_A_E600-rows.json':'1d5608535b35f3165e19fe146455d8d1ef569805b2db5a3e5b28d9f6398b4afd',
    'delay_bias_B_E600-rows.json':'abef76f5ba00596394a5a85187a023d7175760fdf72c0a6c62f7edf9fc8d9a51',
    'summary.json':'41331ae6c925ef0d7d1016a5b2090e8d0f46934b96187420396e1b0d2aeb0f77',
}
VIEWS = ('available','updated','WBC')
RHOS = (-.05, 0., .05)


def cohort(rows, delta, truth):
    counts = Counter()
    retained = []
    for row in rows:
        a = row['allocation']
        scores = a['scores']
        keys = VIEWS+(truth,)
        if not all(k in scores and scores[k]['winner'] is not None and scores[k]['radius_N']>delta for k in keys):
            continue
        rank = [scores[k]['winner'] for k in keys]
        code = ''.join(str(int(i!=rank[-1])) for i in rank[:-1])
        counts[code] += 1
        retained.append(dict(code=code, id=row['id'], phase=row['phase'], legs=row['legs'],
            lift_tick=row['lift_tick'], prior_tick=row['prior_tick'], application_tick=a['application_tick'],
            next_lift_tick=row['next_lift_tick'], early_empty=row['any_early_empty'],
            rho=[RHOS[i] for i in rank], radius_N=[scores[k]['radius_N'] for k in keys],
            reference_pair_N=scores[truth]['target_pair_N'], before_pair_N=scores['available']['target_pair_N'],
            target_loads_N=a['candidates_N'], same_2ms_and_20ms=scores['hold2']['winner']==scores['hold20']['winner'],
            both_windows_robust=min(scores[k]['radius_N'] for k in ('hold2','hold20'))>delta))
    mismatch = [r for r in retained if r['code']=='111']
    return dict(covered=len(rows), robust_common=len(retained), dropped=len(rows)-len(retained),
            counts=dict(counts), wrong_by_view={k:sum(v for key,v in counts.items() if key[i]=='1') for i,k in enumerate(VIEWS)},
            persistent=len(mismatch), persistent_both_windows=sum(r['same_2ms_and_20ms'] and r['both_windows_robust'] for r in mismatch),
            recovered_after_initial=sum(v for k,v in counts.items() if k[0]=='1' and k[2]=='0'),
            same_initial_wrong_label=sum(len(set(r['rho'][:3]))==1 for r in mismatch),
            by_phase=dict(Counter(r['phase'] for r in mismatch))), retained


def match(selected):
    # Descriptive controls only. Match within trace, diagonal and phase.
    # Match on the published prior vector alone. Solver assigns each
    # recovered control at most once. Do not use future forces in the cost.
    pairs = []
    unpaired = []
    for key in sorted({(x['phase'],tuple(x['legs'])) for x in selected}):
        group = [r for r in selected if (r['phase'],tuple(r['legs']))==key]
        cases = [r for r in group if r['code']=='111']
        controls = [r for r in group if r['code'][0]=='1' and r['code'][2]=='0']
        if not cases:
            continue
        used = set()
        if controls:
            a = np.array([r['before_pair_N'] for r in cases])
            b = np.array([r['before_pair_N'] for r in controls])
            cost = np.linalg.norm(a[:,None,:]-b[None,:,:],axis=2)
            i,j = linear_sum_assignment(cost)
            for x,y in zip(i,j):
                pairs.append(dict(persistent=cases[x], recovered=controls[y], prior_L2_N=float(cost[x,y])))
                used.add(int(x))
        unpaired.extend(v for i,v in enumerate(cases) if i not in used)
    return dict(pairs=pairs,unpaired=unpaired)


def evaluate():
    for file,h in DIGESTS.items():
        ensure(sha(SOURCE/file)==h, 'F06 digest mismatch')
    summary = read(SOURCE/'summary.json')
    ensure(summary['ok'], 'unresolved F06')
    detail, totals = {}, {}
    for name,base in summary['cases'].items():
        allrows = read(SOURCE/(name+'-rows.json'))
        closed = [r for r in allrows if r['stage']=='executed']
        subset = [r for r in closed if 'available' in r['allocation']['scores']]
        ensure(len(closed)==base['closed_successors'], 'missing successors')
        totals[name] = dict(swings=len(allrows), closed=len(closed), omitted_horizon=len(closed)-len(subset),
             extends_past_next_lift=sum(r['allocation']['application_tick']+100>r['next_lift_tick'] for r in subset))
        for truth in ('hold2','hold20'):
            for delta in (0,1,3,5):
                block, retained = cohort(subset, delta, truth)
                totals[name][truth+'_'+str(delta)+'N'] = block
                if truth=='hold2' and delta==1:
                    detail[name] = match(retained)
                    block['matched'] = len(detail[name]['pairs'])
                    ensure(block['matched']+len(detail[name]['unpaired'])==block['persistent'], 'pairing coverage')
    return dict(cases=totals, scope='descriptive, repeated nominal trajectories; no observed signed branch outcomes',
                levels='0, 1, 3, 5 N per foot independently, strict distance to a closest-target tie plane',
                order=['prior strictly before request','latest plan at activation','WBC solution','actual nominal load'],
                code='1 if different closest target from final nominal force window, 0 if same',
                source=str(SOURCE), digests=DIGESTS, ok=True, passed=False, new_physics=0, **FLAGS),detail


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out',required=True,type=Path)
    args = p.parse_args()
    ensure(os.environ.get('CODEX_HOOK')=='0' and os.environ.get('W61_SLOTS'), 'shared W61 lease required')
    stats, detail = evaluate()
    args.out.mkdir(parents=True,exist_ok=True)
    put(args.out/'controls.json',detail,True)
    put(args.out/'summary.json',stats,True)
    print(json.dumps(stats,allow_nan=False))
