"""Frozen P2: audit snapshot sufficiency and score the exact return endpoint.

No replayed future plant sample contributes to a planning decision. The selected
plant path is read afterwards only to disprove proposed state joins.
"""
import argparse
import hashlib
from collections import Counter
import json
from multiprocessing import Pool
from pathlib import Path
import re
import statistics
import numpy as np
from w63.next.route import RouteState, directed, FAR, TURN, next_support
from w63.next.route_replay import (NATIVE, OLD, RUNTIME, events, phase_onset,
                                   pick, read, sha, stable_span, yaw)

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w63/reorientation-next'
EPOCH='p2-ac-m630801-s63091-'
OLD_SOURCE=ROOT.parent/'MCP-RL-w63'/'work/w63/sources'/RUNTIME[:12]


def catalogue(root):
    counts=Counter()
    for f in root.rglob('*'):
        if f.is_file():
            counts[re.sub(r'[0-9]{3,}','N',f.name)]+=1
    with np.load(root/'support/support-end.npz') as f:
        keys={k:list(f[k].shape) for k in f.files}
    return dict(files=sum(counts.values()),types=dict(sorted(counts.items())),
      support_end_fields=keys,initial_support_sha256=sha(root/'support/support-end.npz'),
      saved_decision_native_images=counts['route-native-snapshot.pkl.gz'],
      first_application_QP_is_not_controller_state=True,
      absent=['pre-decision mjSTATE_INTEGRATION','W44 full history, pending transition and RNG',
              'control solver numerical state','M1 observer state and partial packet',
              'committed swing polynomials, transfer gate and pending option together',
              'causal PANN field and unpublished planner state'])


def prior(issues, commits, contact, at):
    # A record at exactly t belongs to the step that has not yet run.
    old=[e for e in commits if e['t']<at-1.e-8]
    issued=[e for e in issues if e['t']<at-1.e-8]
    active={}
    for e in contact:
        if e['time_s']>=at-1.e-8:
            break
        if e['kind']=='liftoff_committed':
            active.update({key:e['fixed_touchdown_s'] for key in e['target_event_ids']})
        if e['kind']=='actual_touchdown':
            active.pop(e['target_event_id'],None)
    prev=old[-1] if old else None
    remain=0. if prev is None else max(0.,prev['t']+prev['action'][3]-at)
    unlifted=bool(prev and prev['b0_mode']!=1 and not any(
        e['kind']=='liftoff_committed' and prev['t']-1.e-8<=e['time_s']<at-1.e-8 for e in contact))
    return dict(last_mode=prev['option'] if prev else None,pending=len(issued)>len(old),
        prior_transfer_not_yet_lifted=unlifted,
        previous_commit_s=prev['t'] if prev else None,unexpired_command_ms=1000.*remain,
        open_swing_ids=active,active=bool(active or unlifted or remain>1.e-8 or len(issued)>len(old)))


def compare_one(args):
    folder,prefix,expect=args
    code=folder.parent.name+'-'+folder.name
    real=read(folder/'result.json')
    if real['code']!=RUNTIME or real['source_prefix_sha256']!=prefix or sha(folder/'trajectory.npz')!=expect:
        raise ValueError('P2 source identity mismatch')
    start=real['query_start_s']
    actual=np.load(folder/'trajectory.npz')['control']
    home=np.asarray(read(folder.parent/'support/support-result.json')['home'])[:2]
    if np.max(abs(actual[0,1:3]-home))>1.e-6:
        raise ValueError('Parent home mismatch')
    issues=pick(real['events'],'option_issued')
    commits=pick(real['events'],'support_commit')
    contacts=events(folder/'w55-f/contact-events.jsonl')
    branches=[]
    stamps=Counter()
    starts=[]
    candidates=0
    for n,decision in enumerate(read(folder/'c-decisions.json'),1):
        at=decision['t']
        elapsed=round(at-start,6)
        k=round(elapsed/.002)
        if abs(actual[k,0]-at)>2.e-6:
            raise ValueError('Observation clock mismatch')
        here=actual[:k+1].astype(float)
        peak=float(here[:5501,1].max()-home[0])
        state=RouteState(elapsed,tuple(here[-1,1:3]),float(yaw(here[-1])),peak,
                         phase_onset(here[:5500]) is not None, stable_span(here[-51:],home))
        pending=prior(issues,commits,contacts,at)
        loc=folder/'candidate-model'/f'event-{n:03d}'
        means=[]
        for f in sorted(loc.glob('mean-*')):
            model=read(f/'model-prediction.json')
            result=read(f/'result.json')
            if abs(model['observation_time_s']-at)>1.e-8 or model['steps']!=1750 or model['error'] is not None:
                raise ValueError(f'Unmatched or incomplete weighted mean {f}')
            z=np.load(f/'trajectory.npz')['control']
            if not np.array_equal(actual[k,1:38],z[0,1:38]):
                raise ValueError('Model did not begin at recorded physical input')
            pose=model['samples']['0.35']
            sample_ms=round((pose['time']-at)*1000)
            stamps[sample_ms]+=1
            if abs(result['query_end_s']-at-.350)>1.e-7 or not np.allclose(z[-1,1:4],pose['body'],rtol=0,atol=2.e-7):
                raise ValueError('Missing exact end or inconsistent step-start pose')
            arr=z.astype(float)
            end348=RouteState(elapsed+sample_ms/1000,tuple(pose['body'][:2]),float(yaw(arr[-1])),
                   max(peak,float(arr[:max(1,5501-k),1].max()-home[0])) if k<5501 else peak,
                   state.turning or phase_onset(arr) is not None,stable_span(arr,home))
            terms=model['score']+result['progress_m']/FAR
            a=directed(state,end348,home,terms)
            oldd=float(np.linalg.norm(np.asarray(end348.xy)-home))
            exact=float(result['home_error_m'])
            corrected=a+(exact-oldd)/FAR if elapsed+.35>=TURN else None
            # For outbound, a radius does not identify the target-relative XY vector.
            event_log=f/'w55-f/contact-events.jsonl'
            pred=pick(model['predicted_modes'],'support_commit')
            effect=next_support(pred,events(event_log) if event_log.exists() else [])
            controls_match=np.all(z[:,1:110]==actual[k:k+len(z),1:110],axis=1)
            divergence=np.flatnonzero(~controls_match)
            endpoint_same=np.array_equal(z[-1,1:38],actual[k+len(z)-1,1:38])
            end_delta_mm=1000.*float(np.linalg.norm(arr[-1,1:4]-actual[k+len(z)-1,1:4]))
            means.append(dict(mode=model['option'][0],option=model['option'],old=model['score'],
                score348=a,return_score350=corrected,home348_m=oldd,home350_m=exact,
                first_commit_ms=round(1000*(pred[0]['t']-at)) if pred else None,
                effective_event_s=effect,simultaneous_qpos_qvel_at_348=endpoint_same,
                same_clock_body_error_mm=end_delta_mm,
                first_control_record_difference_ms=int(divergence[0])*2 if len(divergence) else None,
                hash=sha(f/'model-prediction.json'),result_sha256=sha(f/'result.json')))
            candidates+=1
        old=min(means,key=lambda x:x['old'])
        if old['option']!=decision['selected'] or len(means)*4!=len(decision['scores']):
            raise ValueError('Original MPPI mean identity not reproduced')
        nominal=min(means,key=lambda x:x['score348'])
        exact=min(means,key=lambda x:x['return_score350']) if elapsed+.35>=TURN else None
        # The following realized event is a label, never an input to either score.
        witness=next((e for e in commits if e['t']>=at-1.e-8),None)
        row=dict(key=code,event=n,elapsed=elapsed,at=at,modes=len(means),
             old=old['mode'],rank348=nominal['mode'],rank350=None if exact is None else exact['mode'],
             old_end_m=old['home350_m'],rank348_end_m=nominal['home350_m'],
             new_end_m=None if exact is None else exact['home350_m'],
             effective_count=sum(x['effective_event_s'] is not None for x in means),
             endpoint_equal=sum(x['simultaneous_qpos_qvel_at_348'] for x in means),
             selected_equal=old['simultaneous_qpos_qvel_at_348'],
             selected_error_mm=old['same_clock_body_error_mm'],
             preceding_active=pending['active'],
             selected_first_difference_ms=old['first_control_record_difference_ms'],
             next_real_commit_ms=None if witness is None else round((witness['t']-at)*1000),
             old_would_issue_at_search=all(x['first_commit_ms']==0 for x in means))
        if folder.parent.name.startswith(EPOCH) and folder.name=='A0C1':
            phase='outbound' if elapsed+.35<=TURN else 'return' if elapsed>=TURN else 'boundary'
            active_rank=row['rank350'] if phase=='return' else row['rank348']
            if phase!='boundary' and row['old']!=active_rank and not any(x['phase']==phase for x in starts):
                starts.append(dict(phase=phase,case=folder.parent.name[-1],decision=row,
                  prior=pending,means=means,disposition='no_complete_native_continuation'))
        branches.append(row)
    return branches,starts,stamps,candidates


def summarize(rows):
    out=dict(n=len(rows),means=sum(x['modes'] for x in rows),open_prior=sum(x['preceding_active'] for x in rows),
        all_mean_commits_at_search=sum(x['old_would_issue_at_search'] for x in rows),
        fully_covered_mean_supports=sum(x['effective_count'] for x in rows),
        qpos_qvel_joins_348=sum(x['endpoint_equal'] for x in rows),
        selected_qpos_qvel_joins_348=sum(x['selected_equal'] for x in rows),
        selected_pose_median_error_mm=statistics.median(x['selected_error_mm'] for x in rows),
        recorded_next_commit_delay_ms=statistics.median(x['next_real_commit_ms'] for x in rows if x['next_real_commit_ms'] is not None))
    if all(x['rank350'] is not None for x in rows):
        out.update(changed_relative_to_348=sum(x['rank348']!=x['rank350'] for x in rows),
            changed_relative_to_old=sum(x['old']!=x['rank350'] for x in rows),
            wait_old=sum(x['old']==2 for x in rows),wait_350=sum(x['rank350']==2 for x in rows),
            mean_extra_home_gain_mm=1000*statistics.mean(x['old_end_m']-x['new_end_m'] for x in rows))
    return out


def main():
    p=argparse.ArgumentParser()
    p.add_argument('jobs',type=Path)
    p.add_argument('--workers',type=int,default=1)
    a=p.parse_args()
    source=read(OLD)['P2']
    traces=read(NATIVE)['rows']
    work=[(a.jobs/job/arm,value['support_sha256'],traces[job+'-'+arm]['sha256'])
          for job,value in source.items() for arm in value['arms'] if arm.endswith('C1')]
    catalogs={case:catalogue(a.jobs/(EPOCH+case)) for case in 'AB'}
    with Pool(a.workers) as pool:
        all_runs=pool.map(compare_one,work)
    records=[x for rows,_,_,_ in all_runs for x in rows]
    starts=[x for _,s,_,_ in all_runs for x in s]
    for case in 'AB':
        for phase in ('outbound','return'):
            if not any(row['case']==case and row['phase']==phase for row in starts):
                starts.append(dict(case=case,phase=phase,decision=None,disposition='no_first_disagreement'))
    counts=sum((z for _,_,z,_ in all_runs),Counter())
    report=dict(schema='w63-repair-route-clock-v2',prior_sha256=sha(OUT/'r4-clock.json'),
        frozen_source=RUNTIME,source_hashes={p:sha(OLD_SOURCE/'scripts'/p) for p in
                     ['w63/cd_response.py','w63/ab_physics.py','w62/motion/world.py','w63/ab_factorial.py']},
        correction='Frozen P2 compact_trajectory stores pose, yaw and GRF at 348 ms under the 0.35 key. Read exact terminal radius at 350 ms from the same candidate result. The yaw and stable span still use the last recorded step-start. Outbound terminal XY is not derivable from radius. Preserve its 348 ms label.',
        comparison='Unchanged original candidates, weights, fit, controller and reference. Exact prior prefix uses only rows through the search. Joins are checked afterward at the same 348 ms, with float32 qpos/qvel equality necessary and insufficient. An actual plant observation cannot replace model state.',
        timestamp_counts_ms=dict(counts),catalogs=catalogs,allowed_starts=starts,
        all=summarize(records),return_phase=summarize([x for x in records if x['elapsed']>=11.]),
        return_first3=summarize([x for x in records if 11.<=x['elapsed']<14.]),
        counterfactual_clock=dict(old_350ms='observed',directed_return_350ms='reranked terminal radius',
                old_event=None,directed_event=None,eligible=False,
                reason='No same-input continuation through a subsequent action and effective support. No saved decision-time native image.'),
        issued_extensions=0,extension_steps=0,qp_solves=0,policy_updates=0,robot_branches=0,B3_admitted=False,
        raw_comparison_sha256=hashlib.sha256(json.dumps(records,sort_keys=True).encode()).hexdigest())
    (OUT/'repair-route-identification.json').write_text(json.dumps(report,indent=1,allow_nan=False)+'\n')
    print({k:report[k] for k in ('all','return_phase','return_first3','timestamp_counts_ms')})
    print([(r['case'],r['phase'],None if not r['decision'] else r['decision']['event']) for r in starts])


if __name__=='__main__':
    main()
