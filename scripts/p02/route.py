"""Fixed-candidate rescoring and independent support-clock reconstruction from the P2 archive."""
from collections import Counter
import hashlib
import numpy as np
from p01.boundary import route_terms, MANIFEST, DIGEST, TURN, FAR, END, compare
from p02.common import JOBS, PLAN, OUT, sha, read, publish, require
from w63.next.route_replay import yaw, phase_onset, events, pick, stable_span
from w63.next.route import next_support
from w63.causal.return_cost import release_tail_s
from w63.repair.route_ledger import control_rows

H=PLAN['fixed_model_ticks']
LAST=PLAN['last_saved_pose_tick']


def common_event_scores(group, expected, parent, start, end):
    """Full-trace API for subsequent model rollouts. Censor a set unless every event is witnessed."""
    for a in group:
        commits=a['commits']
        witness=next_support(commits,a['contacts'])
        if (not commits or commits[0]['option']!=a['mode'] or witness is None or
                not a['both_confirmed_and_bearing']):
            return dict(eligible=False,reason='uncommitted_or_no_effective_support')
        tick=round((witness-a['origin_s'])*500)
        if not start<tick<=end:
            return dict(eligible=False,reason='support_beyond_common_horizon')
        if a['support_tick']!=tick:
            raise ValueError('support timestamp mismatch')
    return dict(eligible=True,**compare(group,expected_ids=expected,parent_sha256=parent,
                                       start_tick=start,end_tick=end))


def score_path(t0,c,home,peak,previous_turn):
    ticks=t0+np.arange(len(c))
    onset=phase_onset(c[ticks<TURN])
    turning=(np.ones(len(c),bool) if previous_turn else
             np.zeros(len(c),bool) if onset is None else np.arange(len(c))>=onset)
    return route_terms(ticks,c[:,1:3],yaw(c),turning&(ticks<TURN),home,peak)


def score_candidate(path, query, clock, obs, original, mode, home, peak, turning, stable, chain):
    files=[path/key for key in ('model-prediction.json','result.json','trajectory.npz')]
    for f in files:
        chain.update(bytes.fromhex(sha(f)))
    m,r=map(read,files[:2])
    require(m['option'][0]==mode and abs(m['observation_time_s']-obs)<1e-7,'mean identity')
    commits=pick(m['predicted_modes'],'support_commit')
    first=commits[0] if commits else None
    contact_path=path/'w55-f/contact-events.jsonl'
    contacts=events(contact_path) if contact_path.exists() else []
    if contact_path.exists():
        chain.update(bytes.fromhex(sha(contact_path)))
    reopened=next_support(commits,contacts)
    row=dict(mode=mode,old=m['score'],complete=False,committed=bool(first and first['option']==mode),
             effective_support=False,commit_ms=None if not first else round((first['t']-obs)*1000),
             support_ms=None if reopened is None else round((reopened-obs)*1000))
    if reopened is not None and row['committed']:
        frame=control_rows(path).get(round(reopened*500))
        if frame is not None:
            load,ct,bearing=frame
            pair=commits[1]['pair']
            row['effective_support']=bool(ct[pair].all() and bearing[pair].all() and load[pair].sum()>0.)
    if m['steps']!=10*H or m['error'] or r.get('physical_termination') or not r['completed_query_window']:
        return row
    with np.load(files[2]) as z:
        c=z['control'].astype(float)
    require(len(c)==H and abs(r['query_end_s']-obs-H/500)<1e-7 and
            np.max(abs(c[:,0]-query-(clock+np.arange(H))/500))<3e-6,'mean clock')
    require(np.array_equal(c[0,1:38],original[1:38]),'different starting pose or velocity')
    # There is no terminal orientation in this archive. Use exactly the last common pose for BOTH scores.
    a=score_path(clock,c,home,peak,turning)
    stable_delta=(min(.10,stable)-min(.10,stable_span(c,home)))/24
    shared=m['score']+r['progress_m']/FAR+stable_delta
    tail=release_tail_s(commits,r['query_end_s'])
    shared+=min(tail,max(0.,24.-(clock+H)/500))/24 if clock+H>=TURN and r['home_error_m']>.12 else 0.
    row.update(complete=True,legacy=shared+a['legacy_score'],segmented=shared+a['score'],
               removed_mm=1000*a['apparent_progress_removed_m'],far=a['far_gate'],tail_s=tail)
    return row


def actual_events(path, result, stats, elapsed, per_mode):
    commits=pick(result['events'],'support_commit')
    issues=pick(result['events'],'option_issued')
    contacts=events(path/'w55-f/contact-events.jsonl')
    frames=control_rows(path)
    for k,(issue,commit) in enumerate(zip(issues,commits,strict=True)):
        option=str(commit['option'])
        item=per_mode.setdefault(option,Counter())
        stats['applied']+=1;item['applied']+=1
        require(issue['option']==commit['option'] and issue['t']<=commit['t']+1e-8,'issue order')
        end=next_support(commits[k:k+2],contacts)
        if end is None:
            stats['right_censored']+=1;item['right_censored']+=1
            continue
        pair=commits[k+1]['pair']
        force,confirmed,bearing=frames[round(end*500)]
        require(confirmed[pair].all() and bearing[pair].all() and force[pair].sum()>0,'support load')
        delay=round((end-commit['t'])*1000)
        elapsed.append(delay)
        item['witnessed']+=1
        stats['witnessed']+=1
        stats['over_2s_from_issue']+=int(end-issue['t']>2.+1e-8)
        stats['over_2s_from_commit']+=int(delay>2000)
        stats['within_350ms_from_issue']+=int(end-issue['t']<=.35+1e-8)


def main():
    require(sha(MANIFEST)==DIGEST,'P2 manifest')
    counts=Counter();actual=Counter();durations=[];by_mode={};by_candidate={}
    chain=hashlib.sha256()
    windows=[];traces=[];candidates=[]
    for name,meta in sorted(read(MANIFEST)['rows'].items()):
        job,arm=name.rsplit('-',1)
        folder=JOBS/job/arm
        f=folder/'trajectory.npz'
        require(sha(f)==meta['sha256'],name)
        with np.load(f) as a:
            c=a['control'].astype(float)
        r=read(folder/'result.json')
        query=r['query_start_s']
        home=np.array(read(folder.parent/'support/support-result.json')['home'])[:2]
        require(len(c)==meta['rows'] and np.max(abs(c[:,0]-query-np.arange(len(c))/500))<3e-6,'parent clock')
        turn=phase_onset(c[:TURN])
        initial=5450
        # Match the previous 64-route calculation with its native float32 first pose.
        t=score_path(initial,c[initial:5551],c[0,1:3],float(c[:initial+1,1].max()-c[0,1]),
                     turn is not None and turn<=initial)
        traces.append(dict(arm=name,extra_mm=1000*t['apparent_progress_removed_m'],
                           sign_change=t['score']*t['legacy_score']<0,route_completed=r['success']))
        if not arm.endswith('C1'):
            continue
        actual_events(folder,r,actual,durations,by_mode)
        for n,decision in enumerate(read(folder/'c-decisions.json'),1):
            obs=decision['t']
            clock=round((obs-query)*500)
            at=folder/'candidate-model'/f'event-{n:03d}'
            peak=max(0.,float(c[:min(clock,TURN)+1,1].max()-home[0]))
            stable=stable_span(c[max(0,clock-50):clock+1],home)
            modes=sorted(int(f.name.split('-')[1]) for f in at.glob('mean-*'))
            require(modes in ([0,1,3],[0,1,2,3]) and 4*len(modes)==len(decision['scores']),'original mask')
            opts=[score_candidate(at/f'mean-{m}',query,clock,obs,c[clock],m,home,peak,
                    turn is not None and turn<=clock,stable,chain) for m in modes]
            counts['groups']+=1
            counts['means']+=len(opts)
            cross=clock<TURN<=clock+LAST
            counts['crossing']+=int(cross)
            for o in opts:
                b=by_candidate.setdefault(str(o['mode']),Counter());b['means']+=1
                for key in ('complete','committed','effective_support'):
                    counts[key]+=int(o[key]);b[key]+=int(o[key])
            all_complete=all(o['complete'] for o in opts)
            counts['incomplete_groups']+=int(not all_complete)
            same_action=all(o['committed'] for o in opts)
            counts['all_committed_groups']+=int(same_action)
            valid=all_complete and all(o['far'] for o in opts)
            counts['event_eligible_groups']+=int(valid and all(o['effective_support'] for o in opts))
            counts['fixed_pose_eligible_groups']+=int(valid)
            if not valid:
                windows.append(dict(arm=name,n=n,tick=clock,disposition='incomplete_or_far_gate'))
                continue
            old,legacy,new=[min(opts,key=lambda z:z[key]) for key in ('old','legacy','segmented')]
            require(old['mode']==decision['selected'][0],'archived mean winner')
            changed=legacy['mode']!=new['mode']
            counts['changed_vs_original']+=int(old['mode']!=new['mode'])
            counts['changed_vs_unsegmented']+=int(changed)
            counts['crossing_changed']+=int(cross and changed)
            counts['uncommitted_segmented_minimum']+=int(not new['committed'])
            counts['no_commit_in_any_mean']+=int(not any(o['committed'] for o in opts))
            counts['changed_all_committed']+=int(changed and same_action)
            if cross or changed:
                windows.append(dict(arm=name,n=n,tick=clock,original=old['mode'],unsegmented=legacy['mode'],
                    segmented=new['mode'],all_committed=same_action,means=opts))
            candidates.append((clock,len(opts),old['mode'],legacy['mode'],new['mode'],
                               sum(1<<o['mode'] for o in opts if o['committed'])))
        print(name,counts['groups'],flush=True)
    summary=dict(traces=len(traces),sign_changes=sum(t['sign_change'] for t in traces),
        median_removed_mm=float(np.median([t['extra_mm'] for t in traces])),fixed=dict(counts),
        actual=dict(actual),commit_to_support_ms=np.percentile(durations,[0,50,95,100]).tolist())
    publish('route',__file__,summary=summary,manifest_sha256=DIGEST,mean_chain_sha256=chain.hexdigest(),
        actual_by_mode=by_mode,prediction_by_mode=by_candidate,paths=traces,
        fixed_fields=['relative_tick','n_means','archived','unsegmented','segmented','committed_mask'],
        fixed_order='sorted source arm, original decision serial, complete groups passing the far gate',
        fixed_readout=candidates,exceptions_and_crossings=windows,
        scope='Original fixed means and original weights. Route and heading end at 348 ms, shared work and remaining hold at 350 ms. Rankings are diagnostic. Actual trajectories are never used to complete a missing model event. No B3 release.')


if __name__=='__main__':
    main()
