"""R9 paired controller audit from accepted artifacts. No dispatch, rollout or fitting."""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from .common import check, read, sha
from . import r9 as p
from . import p8_motion
from .r9_forecast import REV

FULL = 'R9_BA_guard'
HOLD = 'R9_post0'
BASE = {'joint': 18922, 'retain': 19016}
PULSE = [0, 3, 7]
ACTIONS = p.CFG['actions']


def verified_npz(f, digest, columns):
    check(sha(f) == digest, 'artifact drift ' + str(f))
    with np.load(f, allow_pickle=False) as z:
        return tuple(z[c] for c in columns)


def effect(cases, terms, metric='qualified'):
    by_parent = defaultdict(list)
    for i, _, arms in cases:
        by_parent[i].append(sum(c * float(arms[a][metric]) for a, c in terms.items()))
    return p.j8.interval([float(np.mean(by_parent[i])) for i in sorted(by_parent)])


def table(cases):
    if not cases:
        return {}
    out = dict(conditions=len(cases), parents=len({i for i, _, _ in cases}), arms={})
    for arm in cases[0][2]:
        t = [z[arm] for _, _, z in cases]
        gains = sum(z[FULL]['qualified'] and not z[arm]['qualified'] for _, _, z in cases)
        losses = sum(not z[FULL]['qualified'] and z[arm]['qualified'] for _, _, z in cases)
        out['arms'][arm] = dict(
            **{k: sum(int(r[k]) for r in t) for k in
            ('completed','qualified','all_pass','low_slip','qualified_in_time','return_limit',
             'rl_zero','rr_zero','n_active','active_no_choice','n_decisions','gate_declines')},
            gains=gains, losses=losses, joint_range=sum(r['stop']=='joint_range' for r in t),
            clean_pass=sum(r['all_pass'] and r['over2ms']==0 for r in t),
            full_minus=effect(cases,{FULL:1,arm:-1}) if arm!=FULL else None)
    terms = {}
    for ix, name in enumerate(('B','A','C')):
        terms[name] = {'R9_'+m+a+'_'+s:(1 if (m,a,s)[ix] in ('B','A','guard') else -1)/4
            for m in 'BD' for a in 'AN' for s in ('open','guard')}
    terms['ABC'] = {'R9_'+m+a+'_'+s:(1 if m=='B' else -1)*(1 if a=='A' else -1)*(1 if s=='guard' else -1)
            for m in 'BD' for a in 'AN' for s in ('open','guard')}
    out['factorial'] = {n:{k:effect(cases,t,k) for k in ('qualified','all_pass')} for n,t in terms.items()}
    return out


def replay_gate(rec, x, new, old, stats):
    """Use the proposed *control code* (0, 3 or 7), before any rejection."""
    j = PULSE.index(rec['chosen_probe'])
    score = float(p8_motion.probabilities(x, new)[j])
    oldscore = float(p8_motion.probabilities(x, old)[j])
    check(int(x[248]) == rec['event'] and int(x[269]) == rec['chosen_probe'], 'event address')
    check(abs(score - rec['estimated_open']) < 1.e-8, 'deployed score mismatch')
    check(abs(oldscore - rec['scores_before']['net'][j]) < 1.e-8, 'diagnostic origin')
    veto = bool(j and score < .55)
    check(veto == rec['veto'], 'decision parity')
    check(rec['pre'] == (0 if veto or rec['probe_miss'] else rec['chosen_probe']), 'pre parity')
    stats['events'] += 1
    stats['active_proposals'] += int(j != 0)
    stats['vetoes'] += int(veto)
    stats['legacy_would_change_veto'] += int(veto != bool(j and oldscore < .55))
    stats['pre_timeouts'] += int(rec['probe_miss'])
    stats['post_timeouts'] += int(rec['post_miss'])


def command(folder, row):
    path = folder/(row['saved_as']+'.npz')
    u, = verified_npz(path,row['trajectory_sha256'],['command'])
    check(hashlib.sha256(u.tobytes()).hexdigest()==row['ctrl_hash'], 'command digest')
    return u


def first_divergence(folder, arms):
    a,b=arms[FULL],arms[HOLD]
    u,v=command(folder,a),command(folder,b)
    n=min(len(u),len(v))
    where=np.flatnonzero(np.any(u[:n]!=v[:n],axis=1))
    tick=int(where[0]) if len(where) else -1
    if tick<0:
        check(len(u)==len(v) and a['stop']==b['stop'] and a['qualified']==b['qualified'], 'identical trajectory')
    events=a['events8']
    index=next((k for k,e in enumerate(events) if e['consumed']>=0 and e['selected']>0),None)
    first=events[index] if index is not None else None
    aligned=False
    if first and index<len(b['events8']):
        peer=b['events8'][index]
        aligned=all(first[q]==peer[q] for q in ('event','decision','consumed','pre','watch','menu')) and peer['selected']==0
    return dict(first_command_change=tick,first_selected=ACTIONS[first['selected']] if first else 'none',
                first_nondefault_index=index,first_decision=first['decision'] if first else None,
                first_consumed=first['consumed'] if first else None,aligned=int(aligned),
                changed=int(tick>=0),first_prep=a['r9_first'],
                win=int(a['qualified'] and not b['qualified']),loss=int(b['qualified'] and not a['qualified']),
                full_stop=a['stop'] or 'end',hold_stop=b['stop'] or 'end',full_bad_lift=a['unverified_lifts'],
                full_return_limit=int(a['return_limit']),full_motion=int(a['qualified']),hold_motion=int(b['qualified']),
                full_all=int(a['all_pass']),hold_all=int(b['all_pass']),full_late=int(not a['policy_time_ok']),
                full_probes=a['n_active'],full_singleton_probes=a['active_no_choice'],
                full_control=a['ctrl_hash'],hold_control=b['ctrl_hash'])


def classify(rows):
    out={}
    for label,select in [
        ('all',lambda v:True),('unchanged',lambda v:not v['changed']),
        ('early_nondefault',lambda v:v['first_nondefault_index']==0),
        ('later_nondefault',lambda v:(v['first_nondefault_index'] or 0)>0),
        ('unmatched_or_preempted',lambda v:v['changed'] and (not v['aligned'] or v['first_command_change']<v['first_consumed'])),
        ('terminal_in_return',lambda v:v['full_return_limit']),
        ('end_with_unverified_lift',lambda v:v['full_stop']=='end' and v['full_bad_lift']>0),
        *[(act,lambda v,act=act:v['first_selected']==act)for act in ['none',*ACTIONS[1:]]]]:
        rec=[r for r in rows if select(r)]
        out[label]={'conditions':len(rec),**{k:sum(t[k] for t in rec)for k in ['win','loss','changed','full_motion','hold_motion']}}
    return out


def mirror(sets):
    out={}
    for typ in p.sim.DYN:
        out[typ]={}
        for design in ['rule','no_handover']:
            by_parent=defaultdict(lambda:defaultdict(list))
            for i,g in sets:
                if g['dynamics']!=typ:continue
                r=next(t for t in g['rows'] if t['variant']==design)
                key=(g['mission']['bend'],g['layout']=='bare')
                by_parent[i][key].append(r)
            detail={}
            for bare in [False,True]:
                arm='bare' if bare else 'material_panels'
                diffs=[]
                for i,b in by_parent.items():
                    check(len(b[-1,bare])==len(b[1,bare])==(2 if bare else 8),'mirror paired sample')
                    diffs.append(float(np.mean([r['qualified'] for r in b[1,bare]]))-float(np.mean([r['qualified'] for r in b[-1,bare]])))
                group={'positive_minus_negative':p.j8.interval(diffs)}
                for sign in [-1,1]:
                    rec=[u for b in by_parent.values()for u in b[sign,bare]]
                    group[str(sign)]=dict(n=len(rec),**{k:sum(int(r[k])for r in rec)for k in
                        ('qualified','all_pass','return_limit','rl_zero','rr_zero')})
                detail[arm]=group
            out[typ][design]=detail
    return out


def probe_opportunity(panels):
    out={}
    for family in range(4):
        vals=[(i,g)for i,g in panels if g['mission']['family']==family]
        cnt=Counter()
        for i in sorted({i for i,g in vals}):
            pair=[g for k,g in vals if i==k]
            check(len(pair)==2,'paired ground')
            r=[{x['variant']:x for x in g['rows']} for g in pair]
            for j in range(3):
                key=f'packet_{j}_'
                flags=[z[key+'0']['selected'] if 'selected'in z[key+'0'] else z[key+'0']['first_action'] for z in r]
                cnt['matched_pre']+=int(r[0][key+'0']['before_probe']==r[1][key+'0']['before_probe'])
                cnt['same_first_action_visible_across_worlds']+=int(flags[0]==flags[1])
                for z in r:
                    a,b=z[key+'0'],z[key+'1']
                    cnt['same_ctrl_visible_hidden']+=int(a['ctrl_hash']==b['ctrl_hash'])
                    cnt['visible_hidden_pairs']+=1
                    cnt['changed_pre_lock_decision']+=int(a['first_action']!=b['first_action'])
            cnt['worlds']+=2
        out[str(family)]=dict(cnt)
    return out

def run(prefix):
    w=p.ct.root(REV)
    doc=read(w/p.LABEL/'status.json')
    rows,h=p.load()
    check(doc['registry']==h and doc['source']==REV and set(rows)==set(doc['tasks']), 'frozen R9')
    def get(k):return p.ct.verified(REV,p.LABEL,k)
    gate,train,validation=get(p.PILOT),get(p.GATE),get(p.CHECK)
    check(train['enabled'] and validation['learned'] and validation['after_freeze'],'learned instruments')
    check(not set(train['states']).intersection(validation['states']),'training overlap')
    freeze=get(p.FREEZE)
    new,=verified_npz(w/p.FREEZE/'r9-policy.npz',freeze['weights'],['value_rnet'])
    old,=verified_npz(p.sim.UP/p.q8.FREEZE/'q8-policy.npz',p.CFG['policy'],['value_net'])
    for k in p.fits():
        meta=get(k)
        check(sha(w/k/'actor.npz')==meta['actor'] and sha(w/k/'world.pt')==meta['world'],'model integrity')
    summary=dict(version=REV,registry=h,selection='initial_745' if prefix else 'accepted_at_snapshot',
                 formal=False,model=freeze['weights'],fits=len(p.fits()),pilot=gate['opportunity'],training=train['opportunity'],
                 validation=validation['opportunity'],choices=validation['diagnostics'],tables={})
    if not prefix:summary.update(snapshot=doc['at'],current_tasks=dict(Counter(t['stage']for t in doc['tasks'].values())))
    all_cases=defaultdict(list);diagnostics=defaultdict(list);trace_stats=defaultdict(Counter)
    skipped=[];state_ids=set(train['states'])|set(validation['states'])
    for tag in p.sim.MAIN:
        for i in p.sim.BLOCKS[tag]:
            if prefix and i>=BASE[tag]:continue
            k=p.key(i)
            if doc['tasks'][k]['stage']!='done':
                check(not prefix,'missing initial result');continue
            item=get(k)
            if not item['entered']:
                skipped.append(i);continue
            check(item['learned'] and len(item['groups'])==len(p.sim.worlds(tag)), 'balanced cells')
            check(item['state'] not in state_ids, 'repeated input state')
            state_ids.add(item['state'])
            for idx,g in enumerate(item['groups']):
                folder=w/k/('field-'+str(idx));m=g['mission'];arms={r['variant']:r for r in g['rows']}
                check(len(arms)==17 and len({r['input_sha'] for r in arms.values()})==1,'paired trial')
                panel=tag+'_'+str(m['speed'])
                a=arms[FULL]
                signals,names=verified_npz(folder/'trace.npz',g['digest'],['events','arms'])
                x=signals[list(names).index(FULL)]
                for rec,obs in zip(a['events8'],x):
                    replay_gate(rec,obs,new,old,trace_stats[panel])
                check(len(a['events8'])==int((x[:,248]>0).sum()),'event count')
                check(all(q['selected']<=0 for q in arms[HOLD]['events8']),'fixed post')
                diag=first_divergence(folder,arms)
                diagnostics[panel].append(dict(panel=panel,parent=i,slot=idx,command=m['mission'],bend=m['bend'],
                    phase=m['phase'],layout=m['layout'],surface=g['material']['name'],**diag))
                all_cases[panel].append((i,m,arms))
    summary['no_entry']=skipped
    for panel,cases in all_cases.items():
        stat=table(cases)
        stat['gate_checks']=dict(trace_stats[panel])
        stat['actual']=classify(diagnostics[panel])
        sub='bend' if panel.startswith('joint') else 'mission'
        split={}
        for key in sorted(set(m[sub] for i,m,z in cases)):
            bucket=[v for v in cases if v[1][sub]==key]
            split[str(key)]=table(bucket)
        stat[sub]=split
        summary['tables'][panel]=stat
    for tag in ('mirror','rescue','probe','clock'):
        check(doc['tasks'][p.report(tag)]['stage']=='done','unfinished diagnostics')
        study=get(p.report(tag));ss=study['tables']
        if tag in ('mirror','probe'):
            panels=[(i,g)for i in p.sim.BLOCKS[tag]for cell in p.sim.cells(tag)
                    for g in get(p.key(i,cell))['groups']]
            if tag=='mirror':summary['mirror']=mirror(panels)
            else:
                summary['information']={k:r['contrasts'] for k,r in ss.items()}
                summary['probe_checks']=probe_opportunity(panels)
        else:
            z=ss['all']
            summary[tag]=dict(n=z['conditions'],
                results={arm:{k:t[k]for k in ('qualified','all_pass','return_limit','clean_all_pass')}
                for arm,t in z['scores'].items()},
                effects={n:{'gains':v['gains'],'losses':v['damage'],'delta':v['effects']['qualified']}
                    for n,v in z['paired'].items()})
    return summary, [r for a in diagnostics.values()for r in a]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--initial',action='store_true',help='Only the declared Jan 1 development prefix, never the later outcomes.')
    parser.add_argument('--out',type=Path,help='Create a fresh compact audit directory. Otherwise print summary JSON.')
    a=parser.parse_args()
    s,diag=run(a.initial)
    text=json.dumps(s,ensure_ascii=False,sort_keys=True,indent=1,allow_nan=False)+'\n'
    if not a.out:print(text);return
    a.out.mkdir(exist_ok=False)
    (a.out/'effects.json').write_text(text)
    with (a.out/'decisions.csv').open('w',newline='')as f:
        wr=csv.DictWriter(f,fieldnames=list(diag[0]),lineterminator='\n')
        wr.writeheader();wr.writerows(diag)
    print({k:v['conditions']for k,v in s['tables'].items()},len(diag))


if __name__=='__main__':main()
