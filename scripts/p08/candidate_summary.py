"""Read-only P08 candidate summary. Run with the original work/p04 path.

Only completed, integrity-checked parents enter contrasts. Rows still appearing in
a live panel are monitored separately. No simulated trials, no file writes,
no reinterpretation of a failed dispatch as a scientific outcome.
"""
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path
from statistics import fmean, median

ARMS = ('base','onset','gain','load','share','joint')
CARDS = ('short_brake','hidden_hold')
FOLDS = (tuple(range(900,916)),tuple(range(916,932)),tuple(range(932,948)))
IDS = tuple(i for block in FOLDS for i in block)
METRICS = ('worst_first4_Ns','worst_first10_Ns')
RULES = {
    'entry': 'No source/decision remains in the 48-parent system denominator. Technical or pending data excluded and listed.',
    'risk': 'First post-release lift with confirmed takeover, old pair, >180 N strictly before confirmation, at most 450 ms from lift. Require common old pair and lift time across the comparison.',
    'timing': 'First >1e-9 difference on recorded command or raw vertical reaction, strictly before the earlier observed old-foot peak. No feature uses a future label.',
    'twin': 'Independent simulations. Require equal full signal digest, actuator and reaction arrays, candidate ledger, replan clock, planned forces and terminal outcome.',
    'delta': 'Alternative minus reference. Positive strict success helps. Negative impulse, peak, slip, work and arrival time help. No missing confirmation imputation.',
    'folds': 'Three disjoint balanced 16-parent blocks by index. Both stop cards remain together. Joint vs best fixed non-joint and best of all six on the other 32 parents. No selection from held responses.',
    'selection': 'Rank by system strict pass count, then successful first-10 coverage, then lower mean first-10 impulse on parents where both cards and all competitors succeed with a measurement. Last tie by menu order.',
    'oracle': 'Best per card with hindsight on fully matched successes across both cards, not an executable controller. Development data only.',
}


def check(ok,why):
    if not ok:
        raise ValueError(why)


def read(path,digest=None):
    raw = path.read_bytes()
    if digest:
        check(hashlib.sha256(raw).hexdigest()==digest, 'digest '+str(path))
    return json.loads(raw)


def stats(xs):
    v = [float(x) for x in xs if x is not None]
    check(all(math.isfinite(x) for x in v),'non-finite endpoint')
    return dict(n=len(v),mean=fmean(v),median=median(v),negative=sum(x<0 for x in v),
                positive=sum(x>0 for x in v),zero=sum(x==0 for x in v)) if v else dict(n=0)


def get(panel,card,arm):
    return None if panel is None else panel['rows'][card+'-'+arm]


def passed(panel,card,arm):
    row = get(panel,card,arm)
    return bool(row and row['success'])


def available(panel,card,arm,m):
    return passed(panel,card,arm) and get(panel,card,arm).get(m) is not None


def matched(panel,arms,m):
    return all(available(panel,c,u,m) for c in CARDS for u in arms)


def strict_diff(data,choice):
    # choice maps i to (reference, alternative) and must never split a parent.
    pairs = [(passed(data[i],c,a),passed(data[i],c,b)) for i,(a,b) in choice.items() for c in CARDS]
    out = dict(parents=len(choice),cards=len(pairs),reference=sum(a for a,b in pairs),
               alternative=sum(b for a,b in pairs),gained=sum(b and not a for a,b in pairs),
               lost=sum(a and not b for a,b in pairs))
    for m in METRICS:
        deltas = []
        for i,(a,b) in choice.items():
            p = data[i]
            if matched(p,(a,b),m):
                deltas.append(fmean(get(p,c,b)[m]-get(p,c,a)[m] for c in CARDS))
        out[m+'_mean_over_two_successful_cards_by_parent'] = stats(deltas)
    return out


def pick(train,arms):
    common = [p for p in train.values() if matched(p,arms,METRICS[-1])]
    def rank(u):
        successes = sum(passed(p,c,u) for p in train.values() for c in CARDS)
        coverage = sum(available(p,c,u,METRICS[-1]) for p in train.values() for c in CARDS)
        imp = fmean(get(p,c,u)[METRICS[-1]] for p in common for c in CARDS) if common else None
        return (-successes,-coverage,imp if imp is not None else 0.,ARMS.index(u))
    return min(arms,key=rank),len(common)


def folds(data):
    if set(data)!=set(IDS):
        return dict(ready=False,missing=sorted(set(IDS)-set(data)))
    choices,anchors,blocks = {},{},[]
    for test in FOLDS:
        train = {i:p for i,p in data.items() if i not in test}
        check(len(train)==32 and not set(train).intersection(test),'parent split')
        fixed,covered = pick(train,ARMS[:-1])
        any_arm,full = pick(train,ARMS)
        held = {i:(fixed,'joint') for i in test}
        blocks.append(dict(test=list(test),fixed=fixed,all_six_winner=any_arm,
                           train_common_nonjoint=covered,train_common_all=full,
                           joint_minus_fixed=strict_diff(data,held)))
        choices.update(held)
        anchors.update({i:any_arm for i in test})
    opportunity = {}
    for m in METRICS:
        delta = []
        for i,p in data.items():
            if not matched(p,ARMS,m):
                continue
            delta.append(fmean(get(p,c,anchors[i])[m]-min(get(p,c,u)[m] for u in ARMS) for c in CARDS))
        opportunity[m+'_fixed_minus_oracle_by_parent'] = stats(delta)
    return dict(ready=True,blocks=blocks,joint_minus_fixed=strict_diff(data,choices),
                strongest_fixed_minus_base=strict_diff(data,{i:('base',a) for i,a in anchors.items()}),
                hindsight=opportunity)


def common_event(rows):
    events = [v.get('first_event') for v in rows]
    return all(events) and len({(tuple(e['old']),e['lift_ms']) for e in events})==1


def twin(panel,card):
    base,copy = (get(panel,card,k) for k in ('base','twin'))
    proof = panel['pairs'][card+'-twin']
    plan = proof['planned_force']
    return bool(proof.get('passed') and proof.get('twin') and plan['same_replan_clock']
                and plan['max_N']==0. and base['observed']>0
                and all(base[k]==copy[k] for k in ('signal','candidate','stop','success','completed','observed'))
                and all(proof['observed_differences'][k]['max_abs']==0. for k in ('applied_ctrl','raw_fz')))


def card_summary(panels,card):
    risk = Counter(groups=len(panels),common_events=0,heterogeneous=0,homogeneous_high=0,
                   homogeneous_low=0,heterogeneous_all_strict=0,all_strict_with_common_event=0,
                   heterogeneous_early_command_and_reaction=0)
    hetero_ids = []
    for i,p in panels.items():
        rows = [get(p,card,u) for u in ARMS]
        if not common_event(rows):
            continue
        risk['common_events'] += 1
        labels = [r['first_event']['risk_gt180_N'] for r in rows]
        success = all(r['success'] for r in rows)
        risk['all_strict_with_common_event'] += success
        if len(set(labels))==1:
            risk['homogeneous_high' if labels[0] else 'homogeneous_low'] += 1
            continue
        risk['heterogeneous'] += 1
        risk['heterogeneous_all_strict'] += success
        hetero_ids.append(i)
        contrasts = [p['pairs'][card+'-'+u]['contrast'] for u in ARMS[1:]]
        risk['heterogeneous_early_command_and_reaction'] += any(
            v['risk_changed'] and v['command_before_both'] and v['reaction_before_both'] for v in contrasts)
    sample = {}
    for u in ARMS:
        rows = [get(p,card,u) for p in panels.values()]
        sample[u] = dict(executed=len(rows),passed=sum(v['success'] for v in rows),
                         completed=sum(v['completed'] for v in rows),
                         stops=dict(Counter(r['stop'] for r in rows if r['stop'])),
                         confirmed_first=sum(bool(r.get('first_event')) for r in rows),
                         first10_available=sum(v.get(METRICS[-1]) is not None for v in rows))
        if u=='base':
            continue
        comparisons = []
        counts = Counter(pairs=len(panels),same_complete_command=0,different_plan_same_complete_command=0,
                         command_changed=0,common_first=0,early_command=0,early_command_and_reaction=0,
                         risk_changed=0,risk_changed_with_early_effect=0,late_command=0,no_command=0)
        for p in panels.values():
            left,right = get(p,card,'base'),get(p,card,u)
            proof = p['pairs'][card+'-'+u]
            v = proof['contrast']
            same = v['both_completed'] and v['same_length'] and v['identical_observed_commands'] is True
            counts['same_complete_command'] += same
            counts['different_plan_same_complete_command'] += same and proof['planned_force']['first_ms'] is not None
            counts['command_changed'] += v['command_ms'] is not None
            if not common_event([left,right]):
                continue
            counts['common_first'] += 1
            counts['early_command'] += v['command_before_both']
            early = v['command_before_both'] and v['reaction_before_both']
            counts['early_command_and_reaction'] += early
            counts['risk_changed'] += v['risk_changed']
            counts['risk_changed_with_early_effect'] += early and v['risk_changed']
            counts['late_command'] += v['command_ms'] is not None and not v['command_before_both']
            counts['no_command'] += v['command_ms'] is None
            comparisons.append(v)
        sample[u]['vs_base'] = dict(counts=counts,first_peak_delta_N=stats(v['first_peak_delta_N'] for v in comparisons),
            common_first_completed_deltas={k:stats(v.get('delta_'+k) for v in comparisons if v['both_completed'])
                for k in (*METRICS,'net_m','at_60cm_ms','post_work_J','full_slip_m')})
    return dict(risk=risk,heterogeneous_parents=hetero_ids,arms=sample)


def collect(work):
    base = work/'P08-candidate'
    status = read(base/'status.json')
    reg = read(base/'plan.json',status['registry'])
    src = reg['source']
    check(src==status['source'] and reg['line']=='candidate', 'candidate registration')
    jobs = {i:f'P04-dev-P8-c-{i}' for i in IDS}
    check(set(jobs.values())==set(reg['rows'])==set(status['tasks']),'cohort drift')
    data,errors,phases,no_entry = {},{},Counter(),{}
    interim = Counter(scored_positions=0,scored_twins=0,score_errors=0,
                      twin_zero=0,twin_mismatch=0,common_first_pairs=0,
                      early_commands=0,early_commands_and_reactions=0,early_risk_changes=0)
    observed = Counter(scientific=0,twins=0,passed=0,verified_twin_zero=0)
    for i,job in jobs.items():
        d = work/job
        task = status['tasks'][job]
        stage = task['stage']
        phases[stage] += 1
        try:
            if stage!='done':
                if stage in ('failed','blocked'):
                    errors[i] = task.get('error',task.get('reason',stage))
                if (d/'panel.json').is_file():
                    panel = read(d/'panel.json')
                    interim['score_errors'] += len(panel['errors'])
                    for k,v in panel['pairs'].items():
                        card,arm = k.split('-',1)
                        if arm=='twin' and k in panel['rows'] and card+'-base' in panel['rows']:
                            interim['twin_zero' if twin(panel,card) else 'twin_mismatch'] += 1
                        if (arm=='twin' or 'contrast' not in v or
                                not common_event([get(panel,card,'base'),get(panel,card,arm)])):
                            continue
                        effect = v['contrast']
                        early = effect['command_before_both'] and effect['reaction_before_both']
                        interim['common_first_pairs'] += 1
                        interim['early_commands'] += effect['command_before_both']
                        interim['early_commands_and_reactions'] += early
                        interim['early_risk_changes'] += early and effect['risk_changed']
                    for k in panel['rows']:
                        interim['scored_twins' if k.endswith('-twin') else 'scored_positions'] += 1
                continue
            result = read(d/'result.json',task['result'])
            check(result['source']==src and result['id']==job and not result['blocked']
                  and result['positions']==12 and result['physical']==task['physical'],'lease mismatch')
            observed['scientific'] += result['physical']
            observed['twins'] += result['twins']
            observed['passed'] += result['scientific_pass']
            if result['status'] in ('no_decision','no_source'):
                check(result['physical_total']==0,'unexpected physical branch')
                no_entry[i] = result.get('reason')
                data[i] = None
                continue
            check(result['status']=='complete' and result['physical']==12 and result['twins']==2
                  and result['physical_total']==14 and result['panel'],'incomplete terminal record')
            panel = read(d/'panel.json',result['panel'])
            check(not panel['errors'] and len(panel['rows'])==14 and len(panel['pairs'])==12,'panel')
            for k,v in panel['rows'].items():
                row = read(d/k/'result.json',v['receipt'])
                check(k==row['duration']+'-'+row['arm'] and row['success']==v['success']
                      and row['parent_sha256']==v['parent']==result['rows'][k]['parent_sha256'],'row identity')
            for card in CARDS:
                check(twin(panel,card),'same-action replay '+card)
                observed['verified_twin_zero'] += 1
            check(sum(passed(panel,c,u) for u in ARMS for c in CARDS)==result['scientific_pass'],'pass count')
            data[i] = panel
        except (KeyError,TypeError,ValueError,OSError) as e:
            errors[i] = str(e)
    panels = {i:p for i,p in data.items() if p is not None}
    cards = {c:card_summary(panels,c) for c in CARDS}
    return dict(source=src,at=status.get('at'),finished=status.get('finished'),stages=phases,
        registered=dict(parents=48,scientific=576,twins=96),observed=observed,
        observed_scope='Queue-done parents only. Unsealed panel progress kept separately.',
        interim_not_in_contrasts=interim,errors=errors,no_entry=no_entry,
        contrast_parents=sorted(panels),system_denominator=12*len(data),cards=cards,
        heterogeneous_parents_union=sorted(set().union(*(z['heterogeneous_parents'] for z in cards.values()))),
        versus_base={u:strict_diff(data,{i:('base',u) for i in data}) for u in ARMS[1:]},
        cross_validation=folds(data),rules=RULES)


if __name__=='__main__':
    work = Path(sys.argv[1]) if len(sys.argv)>1 else Path.cwd()/'work/p04'
    print(json.dumps(collect(work),ensure_ascii=False,allow_nan=False))
