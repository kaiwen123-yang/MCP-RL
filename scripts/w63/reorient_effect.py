"""Evaluate the preregistered restricted policies on disjoint material folds."""
import itertools
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy.stats import t

from w63.reorient_oracle import CONFIG, NAMES, STORE, read
from w63.reorient_task import MaterialWeights, fixed_decision

JOB = 'rv3-paired-physical-endpoint-v1'
HISTORIES = ('loaded', 'fresh')
FEATURES = {
    'age_only': ('age_s',),
    'public': ('age_s', 'sole_speed_l2', 'target_distance', 'current_force'),
    'oracle': ('age_s', 'sole_speed_l2', 'target_distance', 'current_force', 'residual_m')
}

def jobs(root):
    parents = [x['job'] for x in read(CONFIG)['parents']]
    return [dict(id=JOB, lane='restricted-material-value', slots=1, cores=.3,
                 ram_gib=.8, scratch_gib=.012, deps=[], after_terminal=parents+[n.replace('rv3-value-','rv3-ports-',1) for n in parents],
                 argv=[sys.executable, '-m', 'w63.reorient_effect'])]

def success(row):
    return bool(row and row['started'] and row['success'] and row['first_committed_requested_mode'])

def endpoint(row):
    return row['work_J'] if success(row) else None

def panel(parent, history, split, rows):
    p = split['pre_action_public']
    # No source-force curve, material ID or intervention label is included in a public selector.
    inputs = {'age_s': split['goal_gap_age_s'], 'sole_speed_l2': float(np.linalg.norm(p['velocity'])),
              'target_distance': float(np.linalg.norm(np.array(p['target']['xy'])-p['body_xy'])),
              'current_force': float(np.sum(p['fz']))}
    branch = STORE/parent['job']/f'{history}-0/intervention.json'
    if branch.is_file():
        state = read(branch)
        inputs['residual_m'] = state['post']['residual_m']
    fixed={v:fixed_decision(estimate['candidate_probes'], MaterialWeights(),p['target'] is not None)[0]
           for v,estimate in split['pre_action_causal_estimates'].items()}
    return dict(parent=parent['job'], material=parent['material'], seed=parent['seed'],fixed=fixed,
                history=history, inputs=inputs, branches=rows)

def rank(rows):
    values=[r['work_J'] for r in rows if success(r)]
    return (len(rows)-len(values), float(np.mean(values)) if values else math.inf)

def leaf(panels):
    return min(range(4),key=lambda m:rank([p['branches'][m] for p in panels]))

def select(rule, p):
    if rule['feature'] is None:return rule['left']
    return rule['left'] if p['inputs'][rule['feature']]<=rule['cut'] else rule['right']

def fit(train, fields):
    chosen=leaf(train)
    best=dict(feature=None,cut=None,left=chosen,right=chosen)
    cost=rank([p['branches'][chosen] for p in train])
    for name in fields:
        levels=sorted({p['inputs'][name] for p in train})
        for a,b in zip(levels,levels[1:]):
            cut=(a+b)/2
            left=[p for p in train if p['inputs'][name]<=cut]
            right=[p for p in train if p['inputs'][name]>cut]
            if min(len({p['parent'] for p in group}) for group in (left,right))<2:continue
            rule=dict(feature=name,cut=cut,left=leaf(left),right=leaf(right))
            scores=rank([p['branches'][select(rule,p)] for p in train])
            if scores<cost:best,cost=rule,scores
    return best

def interval(values):
    if len(values)<2:return None
    v=np.array(values,dtype=float);avg=v.mean();sd=v.std(ddof=1)
    d=t.ppf(.975,len(v)-1)*sd/np.sqrt(len(v))
    samples=[np.mean(draw) for draw in itertools.product(v,repeat=len(v))]
    return dict(material_clusters=len(v),mean=float(avg),sd=float(sd),ci95=[float(avg-d),float(avg+d)],
                empirical_material_percentile95=np.quantile(samples,[.025,.975]).tolist(),
                approximate_independent_materials_80pct_for_5pct=max(2,math.ceil((2.8*sd/.05)**2)) if sd>0 else None,
                zero_observed_variance=bool(sd==0),
                lower_bound_planning_alternative=.10,lower_bound_margin=.05,
                interpretation='Exploratory interval on paired material means; bootstrap holds fold predictions fixed.')

def comparison(parents, decisions, comparator, target="oracle", metric="work_J"):
    pairrows=[]
    for parent in parents:
        deltas=[];joules=[];cells=[]
        for h in HISTORIES:
            d=decisions.get((parent['job'],h),{})
            base=d.get(comparator,{});oracle=d.get(target,{})
            a,b=base.get(metric),oracle.get(metric)
            if a is None or b is None or a<=0:continue
            deltas.append((a-b)/a);joules.append(a-b)
            cells.append(dict(history=h,comparator_J=a,target_J=b,relative=(a-b)/a))
        pairrows.append(dict(parent=parent['job'],material=parent['material'],seed=parent['seed'],matched=cells,
                             relative=float(np.mean(deltas)) if len(deltas)==2 else None,
                             difference_J=float(np.mean(joules)) if len(joules)==2 else None))
    materials={}
    for m in sorted({p['material'] for p in parents}):
        vals=[r['relative'] for r in pairrows if r['material']==m and r['relative'] is not None]
        if vals:materials[str(m)]=float(np.mean(vals))
    ci=interval(list(materials.values()))
    matched=sum(r['relative'] is not None for r in pairrows)
    if matched!=len(parents):decision='repair_task_or_complete_missing_comparisons_before_population_claim'
    elif not ci:decision='insufficient_independent_materials'
    elif ci['ci95'][0]>.05:decision='above_5pct_for_this_registered_selector_and_panel'
    elif ci['ci95'][1]<.05:decision='below_5pct_for_this_registered_selector_and_panel'
    else:decision='interval_spans_5pct'
    same=sum(v[comparator]['mode']==v[target]['mode'] for v in decisions.values())
    return dict(comparator=comparator,target=target,metric=metric,identical_selected_actions=same,
                evaluated_action_pairs=len(decisions),assigned_parents=len(parents),matched_parents=matched,pairs=pairrows,
                material_relative=materials,interval=ci,decision=decision)

def four_option_reference(parents,matrix):
    """Evenly weight fresh and loaded within the same parent, with the same feasible options."""
    rows=[]
    for parent in parents:
        twin=[r for r in matrix if r['parent']==parent['job']]
        by={r['history']:r for r in twin}
        common=[i for i in range(4) if all(r['successful'][i] for r in twin)]
        row=dict(parent=parent['job'],material=parent['material'],seed=parent['seed'],
                 both_histories_all_options_integrated=all(r['full_action_panel'] for r in twin),common_feasible_modes=common)
        if common and row['both_histories_all_options_integrated']:
            costs={h:[by[h]['recorded_J'][i] for i in common] for h in HISTORIES}
            avg=(np.asarray(costs['fresh'])+costs['loaded'])/2.
            blind=int(np.argmin(avg));best={h:int(np.argmin(costs[h])) for h in HISTORIES}
            ideal=sum(costs[h][best[h]] for h in HISTORIES)/2.
            row.update(best_same_action=common[blind],best_by_history={h:common[best[h]] for h in HISTORIES},
                       rank_changes=best['loaded']!=best['fresh'],blind_J=float(avg[blind]),reference_J=float(ideal),
                       difference_J=float(avg[blind]-ideal),relative=float(1.-ideal/avg[blind]),
                       gap_to_second_J={h:float(np.sort(costs[h])[1]-min(costs[h])) if len(common)>1 else None for h in HISTORIES})
        rows.append(row)
    material=[np.mean([r['relative'] for r in rows if r['material']==m and 'relative' in r])
              for m in sorted({r['material'] for r in rows if 'relative' in r})]
    return dict(parents=rows,matched_materials=len(material),interval=interval(material),
                scope='descriptive best of physically measured complete common options for these parents, with equally weighted artificial histories; selection uses realized outcomes and is not an implementable online oracle',
                any_task_or_authority_limitation=any(len(r['common_feasible_modes'])<4 for r in rows))

def native_authority(parents):
    result={}
    for row in parents:
        name=row['job'];p=STORE/name.replace('rv3-value-','rv3-ports-',1)/'receipt.json'
        contrasts=read(p).get('same_material_different_options',{}) if p.is_file() else {}
        measured={}
        for key,d in contrasts.items():
            control=d['issued_position_command_difference_rad']
            torque=d['applied_torque_difference_Nm']
            measured[key]=dict(command_max_rad=control['common_max'],torque_max_Nm=torque['common_max'],
                distinguishable=control['common_max']>1e-5 and torque['common_max']>1e-3,
                first_350ms_command_max_rad=control['first_350ms_max'],first_350ms_torque_max_Nm=torque['first_350ms_max'])
        result[name]=dict(pairs=measured,all_modes_verified=len(measured)==12 and all(x['distinguishable'] for x in measured.values()))
    return result

def same_macro(a,b):
    if not a or not b:return None
    a=a.get('first_commit');b=b.get('first_commit')
    if not a or not b:return None
    return dict(same_option=a['option']==b['option'],same_gait_mode=a['b0_mode']==b['b0_mode'],
                same_pair=a['pair']==b['pair'],same_macro_command=bool(np.allclose(a['action'],b['action'],atol=1e-9,rtol=0)),
                loaded_commit_time_s=a['t'],fresh_commit_time_s=b['t'])

def main():
    parents=read(CONFIG)['parents'];panels=[];matrix=[];mech=[];reasons={}
    for parent in parents:
        folder=STORE/parent['job'];p=folder/'receipt.json'
        rec=read(p) if p.exists() else {};reasons[parent['job']]=rec.get('status','technical_or_unrun')
        split=read(folder/'split.json') if (folder/'split.json').is_file() else None
        observed={(r['history'],r['mode']):r for r in rec.get('branches',[])}
        for h in HISTORIES:
            rows=[observed.get((h,m)) for m in range(4)]
            costs=[(endpoint(r),i) for i,r in enumerate(rows) if success(r)]
            matrix.append(dict(parent=parent['job'],material=parent['material'],seed=parent['seed'],history=h,
                worked=[bool(r and r['query_steps']>0) for r in rows],successful=[success(r) for r in rows],
                recorded_J=[r.get('work_J') if r else None for r in rows],
                home_error_m=[r.get('home_error_m') if r else None for r in rows],
                furthest_progress_m=[r.get('progress_m') if r else None for r in rows],
                split_clock=split['fork_s'] if split else None,age_at_choice_s=split['goal_gap_age_s'] if split else None,
                best_of_recorded_successes=min(costs)[1] if costs else None,
                full_action_panel=all(r and r['query_steps']>0 for r in rows)))
            if split and all(r and r['query_steps']>0 for r in rows):
                pp=panel(parent,h,split,rows)
                if all(k in pp['inputs'] and math.isfinite(pp['inputs'][k]) for k in FEATURES['oracle']):panels.append(pp)
        loaded,fresh=(observed.get((h,0)) for h in HISTORIES)
        mech.append(dict(parent=parent['job'],macro_comparison=same_macro(loaded,fresh),loaded_J=endpoint(loaded),fresh_J=endpoint(fresh),
            loaded_minus_fresh_J=loaded['work_J']-fresh['work_J'] if success(loaded) and success(fresh) else None,
            loaded_reason=loaded['reason'] if loaded else None,fresh_reason=fresh['reason'] if fresh else None))
    # Both interventions must be available to fit or evaluate a parent.
    complete={p['parent'] for p in panels if sum(q['parent']==p['parent'] for q in panels)==2}
    panels=[p for p in panels if p['parent'] in complete]
    policies={};decisions={}
    for material in sorted({r['material'] for r in parents}):
        train=[p for p in panels if p['material']!=material];test=[p for p in panels if p['material']==material]
        if not train or not test:continue
        rules={key:fit(train,fields) for key,fields in FEATURES.items()}
        policies[str(material)]=dict(training_materials=sorted({x['material'] for x in train}),rules=rules)
        for p in test:
            d={}
            for key,rule in rules.items():
                m=select(rule,p);row=p['branches'][m]
                d[key]=dict(option=NAMES[m],mode=m,completed=success(row),work_J=endpoint(row),reason=row['reason'])
            for visibility,m in p['fixed'].items():
                row=p['branches'][m]
                d['fixed_'+visibility]=dict(option=NAMES[m],mode=m,completed=success(row),work_J=endpoint(row),reason=row['reason'])
            decisions[(p['parent'],p['history'])]=d
    for parent in parents:
        n=parent['job'];path=STORE/n.replace('rv3-value-','rv3-ports-',1)/'receipt.json'
        per_branch=read(path).get('per_branch',{}) if path.is_file() else {}
        for h in HISTORIES:
            for selected in decisions.get((n,h),{}).values():
                recorded=per_branch.get(f"{h}-{selected['mode']}",{}).get('route_segments',{})
                selected.update(matched_progress_J=recorded.get('matched_work_J') if selected['completed'] and recorded.get('eligible') else None,
                                path_m=recorded.get('actual_xy_path_sampled_m'),excluded_turn_J=recorded.get('excluded_turn_or_overshoot_work_J'))
    score={key:dict(assigned=2*len(parents),evaluated=len(decisions),completed=sum(d[key]['completed'] for d in decisions.values()))
           for key in FEATURES}
    materials=[]
    for m in sorted({p['material'] for p in parents}):
        subset=[v for v,p in zip(mech,parents) if p['material']==m and v['fresh_J'] and v['loaded_J'] is not None]
        if subset:materials.append(float(np.mean([1.-v['loaded_J']/v['fresh_J'] for v in subset])))
    port=native_authority(parents)
    policy_comparisons={k:comparison(parents,decisions,k) for k in ('public','age_only')}
    fixed_comparisons={k:comparison(parents,decisions,k,'fixed_shared') for k in
                       ('public','age_only','fixed_private_per_foot','fixed_reset','fixed_age_only')}
    if not all(x['all_modes_verified'] for x in port.values()):
        for item in [*policy_comparisons.values(),*fixed_comparisons.values()]:
            item['endpoint_only_decision']=item['decision']
            item['decision']='repair_unmeasured_or_collapsed_execution_before_a_four_action_claim'
    out=dict(id=JOB,status='measured' if decisions else 'insufficient_executable_matched_panels',
             endpoint='5 kHz absolute joint mechanical work on comparable completed routes',practical_margin=.05,
             parents=len(parents),assigned_parent_history_options=8*len(parents),
             observed_queries=sum(sum(r['worked']) for r in matrix),same_action_intervention=mech,same_quick_loaded_work_saving_vs_fresh=interval(materials),branch_matrix=matrix,
             measured_four_option_reference=four_option_reference(parents,matrix),
             parent_disposition=reasons,full_crossfittable_parents=sorted(complete),selection_by_held_out_material=policies,
             out_of_material_choices=[dict(parent=n,history=h,policies=d) for (n,h),d in decisions.items()],
             policy_completion=score,paired=policy_comparisons,execution_authority=port,
             fixed_first_option_weights=vars(MaterialWeights()),
             fixed_causal_planner=fixed_comparisons,
             same_policies_matched_progress_sensitivity={k:comparison(parents,decisions,k,metric='matched_progress_J') for k in ('public','age_only')},
             fixed_shared_matched_progress_sensitivity={k:comparison(parents,decisions,k,'fixed_shared',metric='matched_progress_J') for k in ('public','age_only','fixed_reset','fixed_age_only')},
             fixed_scope='planner only, same frozen execution port; single committed action and shared continuation; no artificial treatment label supplied',
             formal_learning_released=False,formal_used=0,physics_steps=0)
    target=STORE/JOB;target.mkdir(parents=True,exist_ok=True)
    (target/'receipt.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
