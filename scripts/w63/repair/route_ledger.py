"""Actual P2 execution clocks for the opt-in EventPlanner. No simulation dispatch."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

from w63.next.route import next_support
from w63.next.route_replay import read, events, pick, sha
from w63.repair.route_evidence import OUT, OLD
from w63.repair.route_event import (EventPlanner, MAX_MODEL_S, NEUTRAL, WAIT, DETOUR,
                                    weighted_option, transition)


def control_rows(folder):
    frames={}
    for f in sorted((folder/'w55-f').glob('control-*.npz')):
        with np.load(f) as z:
            ticks=np.rint(z['time']*500).astype(int)
            rows=z['measured_grf'][:,:,2]
            confirmed=z['confirmed_contact']
            bearing=z['load_bearing_contact']
            for k,load,ct,active in zip(ticks,rows,confirmed,bearing):
                frames[int(k)]=(load,ct,active)
    return frames


def audit(folder):
    episode=read(folder/'result.json')
    planner=EventPlanner('mppi_cpu',episode['initial_seed'])
    dec=read(folder/'c-decisions.json')
    count=Counter()
    hashes=hashlib.sha256()
    offset=0.
    for n,d in enumerate(dec,1):
        planner.serial=n
        mask=(True,True,len(d['scores'])==16,True)
        candidates=planner.candidates(dict(mask=mask,target=episode['registered_target']))
        model=folder/'candidate-model'/f'event-{n:03d}'
        raw=[]
        for i,action in enumerate(candidates):
            # The native C1 RNG and mask remain in the original sampling order.
            path=model/f'candidate-{i:02d}/model-prediction.json'
            body=path.read_bytes()
            hashes.update(hashlib.sha256(body).digest())
            item=json.loads(body)
            if item['option']!=list(action) or item['score']!=d['scores'][i]:
                raise ValueError('W63 sample or score changed')
            raw.append(item)
        count['same_raw_actions']+=len(raw)
        for m in sorted({a[0] for a in candidates}):
            mean,weights=weighted_option([r for r in raw if r['option'][0]==m])
            old=read(model/f'mean-{m}/model-prediction.json')['option']
            if mean[0]!=old[0]:
                raise ValueError('Mean crossed mode')
            delta=float(np.max(np.abs(np.r_[mean[1],mean[2]]-np.r_[old[1],old[2]])))
            offset=max(delta,offset)
            count['same_weighted_options']+=int(delta==0.)
            count['weighted_options']+=1
    commits=pick(episode['events'],'support_commit')
    issues=pick(episode['events'],'option_issued')
    log=events(folder/'w55-f/contact-events.jsonl')
    by_tick={round(e['time_s']*500):e for e in log if e['kind']=='liftoff_committed'}
    ctl=control_rows(folder)
    target=episode['registered_target']
    delays=[]
    max_load_error=0.
    previous=None
    for j,(issue,commit) in enumerate(zip(issues,commits,strict=True)):
        t=commit['t']
        prior_mode=None if previous is None else previous['b0_mode']
        prior_until=0. if previous is None else previous['t']+previous['action'][3]
        # Feed only the published address state that existed at the transfer.
        public=dict(target)
        if public.get('release_s') is not None and public['release_s']>t:
            public['release_s']=None
        action=(issue['option'],issue['wait_s'],issue['bias_m'])
        reason,cmd=transition(action,issue['mask'],commit['pair'],public,pending=False,
                         active_mode=prior_mode,due=prior_until,now=t)
        if reason!='commit':
            raise ValueError('Original legal commit rejected '+str((folder,j,reason)))
        mode,applied=cmd
        count['legal_commits']+=1
        count['original_preissued_until_legal_commit']+=int(t-issue['t']>1.e-8)
        count['wait_commits']+=int(commit['option']==WAIT)
        count['hold_or_transfer_time_exact']+=int(applied[3]==commit['action'][3])
        count['same_si_vector']+=int(np.array_equal(applied,commit['action']))
        if not np.array_equal(applied,commit['action']):
            if commit['option']!=DETOUR:
                raise ValueError('Unexpected change to a non-detour SI vector')
            count['removed_legacy_detour_extra_lateral']+=1
        if mode!=commit['b0_mode']:
            count['masked_unreleased_or_other_pair_guidance']+=1
        previous=commit
        # Only after committing, inspect the original later support as an outcome.
        end=next_support(commits[j:j+2],log)
        if end is None:
            count['right_censored']+=1
            continue
        event=by_tick[round(end*500)]
        pair=commits[j+1]['pair']
        load,ct,active=ctl[round(end*500)]
        measured=float(load[pair].sum())
        error=abs(event['handover']['measured_support_N']-measured)
        max_load_error=max(max_load_error,error)
        count['support_witness']+=1
        count['both_confirmed_and_load_bearing']+=int(ct[pair].all() and active[pair].all())
        count['load_pair_clock_match_1e-5N']+=int(error<1.e-5)
        delays.append(round((end-t)*1000))
        count['event_within_two_seconds_from_commit']+=int(end-t<=MAX_MODEL_S+1.e-8)
    return dict(arm=folder.parent.name+'/'+folder.name,counts=dict(count),weight_max_abs_error=offset,
           original_input_chain_sha256=hashes.hexdigest(),max_measured_support_error_N=max_load_error,
           times=delays)


def main(jobs):
    all_rows=[]
    for key,v in read(OLD)['P2'].items():
        for arm in v['arms']:
            if arm.endswith('C1'):
                all_rows.append(audit(jobs/key/arm))
                print(key,arm,all_rows[-1]['counts']['support_witness'],flush=True)
    counts=sum((Counter(v['counts']) for v in all_rows),Counter())
    times=[x for v in all_rows for x in v.pop('times')]
    out=dict(schema='w63-event-clock-actual-crosscheck-v1',source_sha256=sha(Path(__file__)),
       planner_sha256=sha(Path(__file__).with_name('route_event.py')),
       identification_sha256=sha(OUT/'repair-route-identification.json'),
       counts=dict(counts),max_weighted_option_error=max(v['weight_max_abs_error'] for v in all_rows),
       max_contact_load_error_N=max(v['max_measured_support_error_N'] for v in all_rows),
       commit_to_reopened_support_ms_p0_p50_p95_max=np.percentile(times,[0,50,95,100]).tolist(),
       clock='Measured from original support commit. Subsequent legal handover, actual touchdown on both next feet and confirmed load-bearing on their next supporting diagonal. Separate from search-to-support.',
       domain='The previous 15 mm detour increment is absent from the new signed R1 transfer chart. A hold is exposed only at support. No address-specific avoidance or delayed touchdown is inferred from a route option.',
       gate='Live causal COW snapshots were not present. The actual trajectory only validates event detection and masks. It cannot qualify counterfactual event prediction or close B3.',
       admission=False,issued_robot_branches=0,model_extensions=0,new_model_steps=0,new_QP=0,
       policy_updates=0,arms=all_rows)
    (OUT/'repair-route-application.json').write_text(json.dumps(out,indent=1,allow_nan=False)+'\n')
    print({k:v for k,v in out.items() if k!='arms'},flush=True)


if __name__=='__main__':
    main(Path(sys.argv[1]))
