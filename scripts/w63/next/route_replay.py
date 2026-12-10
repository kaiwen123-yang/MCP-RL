"""Matched saved-candidate reranking and execution-clock audit, without advancing physics."""
import argparse
from collections import Counter
import hashlib
import json
from multiprocessing import Pool
from pathlib import Path
from statistics import median
import numpy as np
from w63.next.route import (RouteState, directed, next_support, legal_choice, TURN, END, FAR,
                            DWELL, RADIUS, HEADING_WEIGHT)

ROOT = Path(__file__).resolve().parents[3]
OLD = ROOT/'docs/research/20261210-s1-review/endpoints.json'
NATIVE = ROOT/'docs/research/20261210-s1-native/p2-return-pose.json'
RUNTIME = '60f305f6ac67fc4b48385e779f6b97b5cc23cca7'
STAMPS = (8, 11, 13, 14)


def read(f):
    return json.loads(f.read_bytes())


def events(f):
    return [json.loads(x) for x in f.read_bytes().splitlines() if x]


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def yaw(c):
    w, x, y, z = c[..., 4:8].T
    return np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z))


def pick(records, kind):
    return [r for r in records if r['event'] == kind]


def phase_onset(c):
    # From the frozen W59 command. Before +11 the original Mission switches
    # from outbound to turn on this joint position/velocity condition.
    d = np.linalg.norm(c[:, 1:3] - [2., 0.], axis=1)
    stop = np.flatnonzero((d < .15) & (np.linalg.norm(c[:, 20:22], axis=1) < .06))
    return int(stop[0]) if len(stop) else None


def controls(p, origin):
    refs = {}
    for f in sorted((p/'w55-f').glob('control-*.npz')):
        with np.load(f) as a:
            t = np.rint((a['time']-origin)*500).astype(int)
            for stamp in STAMPS:
                found = np.flatnonzero(t == stamp*500)
                if len(found):
                    i = found.item()
                    x = a['independent_task_goal'][i]
                    refs[stamp] = dict(mpc_vxy_m_s=x[9:11].tolist(), mpc_yaw_rate_rad_s=float(x[8]),
                                       mpc_age_s=float(a['mpc_age'][i]),
                                       active_wbc_contact=a['active_wbc_contact'][i].astype(int).tolist())
    return refs


def stable_span(c, home):
    near = np.linalg.norm(c[:, 1:3]-home, axis=1) <= RADIUS
    stable = near & (np.linalg.norm(c[:, 20:23], axis=1) < .10) & (np.linalg.norm(c[:, 23:26], axis=1) < .35)
    false = np.flatnonzero(~stable)
    return max(0., (len(c)-1 - (int(false[-1])+1 if len(false) else 0))*.002)


def actual_clock(p, r, c, commits, issues):
    origin = r['query_start_s']
    contacts = events(p/'w55-f/contact-events.jsonl')
    ends = [next_support(commits[i:i+2], contacts) for i in range(len(commits))]
    refs = controls(p, origin)
    by_time = {}
    for sec in STAMPS:
        i = sec*500
        same = [j for j, e in enumerate(commits) if e['t'] <= origin+sec+1.e-8]
        j = same[-1]
        m = commits[j]
        by_time[str(sec)] = dict(xy=(c[i, 1:3]-c[0, 1:3]).tolist(), yaw_deg=float(np.degrees(yaw(c[i]))),
            vx_m_s=float(c[i, 20]), home_m=float(np.linalg.norm(c[i, 1:3]-c[0, 1:3])),
            active_option=m['option'], pair=m['pair'], age_ms=round((origin+sec-m['t'])*1000),
            issue_to_commit_ms=round((m['t']-issues[j]['t'])*1000),
            route_speed_parameter_m_s=0. if m['option']==2 else issues[j]['route_speed_m_s'],
            effective_support_after_reissue_s=None if ends[j] is None else round(ends[j]-origin, 4),
            **refs[sec])
    first_turn = phase_onset(c[:5500])
    reverse = np.flatnonzero(c[5500:, 20] < -.05)
    return dict(at=by_time, first_turn_condition_s=None if first_turn is None else first_turn*.002,
                first_negative_vx_s=None if not len(reverse) else 11.+int(reverse[0])*.002,
                route_pass=r['route_returned'], success=r['success'], full_window=r['completed_query_window'],
                reason=r['reason'], terminal_stable=r['terminal_stability_100ms'], home_m=r['home_error_m'],
                peak_m=r['progress_m'], available_s=r['query_end_s']-origin,
                full_or_partial_work_J=r['absolute_work_J'], commitments=len(commits)), ends


def analyze(args):
    p, h, expected = args
    r = read(p/'result.json')
    if r['code'] != RUNTIME or r['source_prefix_sha256'] != h or sha(p/'trajectory.npz') != expected:
        raise ValueError('Parent/version/trace mismatch '+str(p))
    c = np.load(p/'trajectory.npz')['control'].astype(float)
    home = c[0, 1:3]
    origin = r['query_start_s']
    commits = pick(r['events'], 'support_commit')
    issues = pick(r['events'], 'option_issued')
    if len(commits) != len(issues):
        raise ValueError('Unpaired issued options')
    actual, ends = actual_clock(p, r, c, commits, issues)
    identity = p.parent.name+'-'+p.name
    if p.name.endswith('C0'):
        return identity, actual, [], []
    searches = read(p/'c-decisions.json')
    absolute = [s['t'] for s in searches]
    clocks = []
    used = Counter()
    for j, (issue, m) in enumerate(zip(issues, commits)):
        n = int(np.searchsorted(absolute, issue['t']+1.e-8, side='right'))-1
        ordinal = used[n]
        used[n] += 1
        pred = pick(searches[n]['predicted_modes'], 'support_commit')
        applied_age = m['t'] - absolute[n]
        clocks.append(dict(mode=m['option'], application_ms=round(1000*applied_age),
            support_ms=None if ends[j] is None else round(1000*(ends[j]-absolute[n])),
            predicted_match=ordinal < len(pred) and abs(pred[ordinal]['t']-m['t'])<1.e-7 and
                 pred[ordinal]['option']==m['option'] and pred[ordinal]['pair']==m['pair'],
            commitment_end_ms=None if j+1==len(commits) else round(1000*(commits[j+1]['t']-absolute[n])),
            return_first3=11.-1.e-7 <= m['t']-origin < 14.-1.e-7))
    rows = []
    turn = actual['first_turn_condition_s']
    for number, d in enumerate(searches, 1):
        folder = p/'candidate-model'/f'event-{number:03d}'
        elapsed = round(d['t']-origin, 6)
        k = round(elapsed*500)
        if abs(c[k, 0]-d['t']) > 2.e-6:
            raise ValueError('Decision is not on the saved parent control clock')
        peak = float(np.max(c[:min(k+1,5501), 1])-home[0])
        start = RouteState(elapsed, tuple(c[k, 1:3]), float(yaw(c[k])), peak,
                           turn is not None and turn <= elapsed, stable_span(c[max(0,k-50):k+1], home))
        means = []
        for f in sorted(folder.glob('mean-*')):
            row = read(f/'model-prediction.json')
            mode = row['option'][0]
            pos = int(f.name[5:])
            if pos != mode or abs(row['observation_time_s']-d['t'])>1.e-8:
                raise ValueError('Wrong saved mean')
            option = row['option']
            b = read(f/'result.json')
            predicted = pick(row['predicted_modes'], 'support_commit')
            event_log = f/'w55-f/contact-events.jsonl'
            contacts = events(event_log) if event_log.exists() else []
            end_event = next_support(predicted, contacts)
            done = row['steps']==1750 and row['error'] is None and '0.35' in row['samples']
            audit = dict(mode=mode, option=option, old=row['score'], complete=done,
                         event_end=end_event, n_commit=len(predicted), event_file=event_log.exists(), possible=False, directed=None)
            if done:
                z = np.load(f/'trajectory.npz')['control'].astype(float)
                if not np.array_equal(z[0, 1:38], c[k, 1:38]):
                    raise ValueError(f'Candidate not forked at this physical state: {f}')
                xy = row['samples']['0.35']['body'][:2]
                prefix = z[np.rint((z[:, 0]-origin)*500)<=5500, 1]
                best = max(peak, float(max(prefix)-home[0])) if len(prefix) else peak
                if elapsed+.35 <= TURN+1.e-8:
                    best = max(best, xy[0]-home[0])
                at_turn = start.turning or phase_onset(z) is not None
                final = RouteState(elapsed+.35, tuple(xy), float(yaw(z[-1])), best, at_turn,
                                   stable_span(z, home))
                score = directed(start, final, home, row['score'] + b['progress_m']/FAR)
                audit.update(directed=score, possible=final.terminal_possible(),
                             optimistic_reference_s=final.reference_time(home),
                             distance_gain_m=float(np.linalg.norm(c[k,1:3]-home)-np.linalg.norm(np.asarray(xy)-home)),
                             old_peak_m=b['progress_m'], elapsed_end=elapsed+.35)
            means.append(audit)
        if len(means)*4 != len(d['scores']):
            raise ValueError('Missing a weighted mean')
        matches = [x for x in means if x['complete']]
        if matches:
            old = min(matches, key=lambda x:x['old'])
            if old['option'] != d['selected']:
                raise ValueError('Old fixed-candidate ranking mismatch')
            old_mode = old['mode']
        else:
            old_mode = None
        new_mode = legal_choice(means, 'fixed')
        row = dict(id=identity, event=number, elapsed=elapsed, old=old_mode, directed=new_mode,
                   candidate_count=len(means), no_contact_log=sum(not x['event_file'] for x in means), event_complete=sum(x['event_end'] is not None for x in means),
                   first_decision_at_legal_commit=any(abs(z['t']-d['t']) < 1.e-7 for z in commits),
                   beyond_350ms=sum(x['n_commit']<2 for x in means), complete_means=len(matches),
                   all_valid=len(matches)==len(means))
        if old_mode is not None and new_mode is not None:
            a,b = [next(x for x in means if x['mode']==m) for m in (old_mode,new_mode)]
            row.update(old_gain_m=a['distance_gain_m'], directed_gain_m=b['distance_gain_m'],
                       old_reference_s=a['optimistic_reference_s'],new_reference_s=b['optimistic_reference_s'])
        rows.append(row)
    return identity, actual, rows, clocks


def summarize(rows):
    paired = [r for r in rows if 'old_gain_m' in r]
    return dict(searches=len(rows), comparable=len(paired), means=sum(r['candidate_count'] for r in rows),
          selected_old=dict(Counter(r['old'] for r in paired)),
          selected_directed=dict(Counter(r['directed'] for r in paired)),
          changed=sum(r['directed']!=r['old'] for r in paired),
          transition=dict(Counter(f"{r['old']}->{r['directed']}" for r in paired)),
          mean_predicted_extra_home_gain_mm=None if not paired else
            1000*sum(r['directed_gain_m']-r['old_gain_m'] for r in paired)/len(paired),
          means_without_event_file=sum(r['no_contact_log'] for r in rows),
          event_covered_means=sum(r['event_complete'] for r in rows),
          complete_means=sum(r['complete_means'] for r in rows),
          fewer_than_two_commits=sum(r['beyond_350ms'] for r in rows),
          aligned_at_actual_commit=sum(r['first_decision_at_legal_commit'] for r in rows))


def clock_summary(records):
    def metric(key):
        z = [r[key] for r in records if r[key] is not None]
        return dict(observed=len(z),within350=sum(v<=350 for v in z), median_ms=median(z) if z else None,
                    over2000=sum(v>2000 for v in z), right_censored=len(records)-len(z))
    return dict(n=len(records), predicted_match=sum(r['predicted_match'] for r in records),
                application=metric('application_ms'), first_reissue=metric('commitment_end_ms'),
                effective_support=metric('support_ms'))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('jobs', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    mapping = read(OLD)['P2']
    saved = read(NATIVE)['rows']
    todo = [(args.jobs/key/arm, v['support_sha256'], saved[key+'-'+arm]['sha256'])
            for key, v in mapping.items() for arm in v['arms']]
    with Pool(args.workers) as pool:
        findings = pool.map(analyze, todo)
    arms = {k:v for k,v,_,_ in findings}
    rows = [r for _,_,chunk,_ in findings for r in chunk]
    clocks = [r for _,_,_,chunk in findings for r in chunk]
    windows = {'all': rows, 'outbound': [r for r in rows if r['elapsed']+.35<=11.],
               'turn_boundary':[r for r in rows if r['elapsed']<11.<r['elapsed']+.35],
               'return':[r for r in rows if r['elapsed']>=11.],
               'first3_return':[r for r in rows if 11.<=r['elapsed']<14.]}
    examples = []
    for case in 'AB':
        for phase in ('outbound', 'return'):
            key = f'p2-ac-m630801-s63091-{case}-A0C1'
            diff = next((x for x in windows[phase] if x['id']==key and x['old']!=x['directed']),None)
            examples.append(dict(case=case,phase=phase,first_difference=diff,
                continuation=None, reason='No serialized decision-time observer, gait/WBC, pending-option, policy/RNG and solver state. support-end.npz is only the initial integration and material state.'))
    report = dict(schema='w63-next-r4-fixed-mean-and-event-v1', runtime=RUNTIME,
        scope='Saved validated weighted means at unchanged sampling weights, candidates and reference. Post hoc reranking only. No selected continuation is substituted for a counterfactual.',
        source_hashes={x.name:sha(x) for x in (OLD,NATIVE)},
        terms=dict(heading_weight=HEADING_WEIGHT,heading='Mission turn toward pi until +11, then Shuttle heading zero. Last candidate yaw and stability sample at +348 ms, terminal XY at +350 ms.',
            route='Original 2.0 m world turnaround before +11, home distance plus twice unpaid 0.70 m outbound deficit after +11. Preserve parent origin and attained peak.',
            ref='W55 independent_task_goal, not measured body speed. Route command travel time is diagnostic only, not a physical bound.',
            event='First subsequent legal support commit followed by actual touchdown on both newly lifted feet and their backend-confirmed handover readiness, matched by event ID. Right censor unresolved events.',
            delay='Ages from latest saved search and actual issue-to-commit. Neither is a measured actuator transport delay.'),
        metrics={k:summarize(v) for k,v in windows.items()},
        actual_clock={'all':clock_summary(clocks),'first3_return':clock_summary([x for x in clocks if x['return_first3']]),
                      'wait':clock_summary([x for x in clocks if x['mode']==2])},
        grid={'old_350ms':len(rows),'directed_350ms':sum(r['directed'] is not None for r in rows),
              'old_event':None,'directed_event':None,
              'reason':'The saved models begin the new reference at search time, with no pending command replay. No complete common clock through the following effective support.'},
        registered_extension_review=examples,extensions=0,new_model_steps=0,new_physics_steps=0,
        new_policy_updates=0,new_qp=0,B3_eligible=False,
        arm_summary={end:dict(n=len(values),complete=sum(v['success'] for v in values),
            at={str(s):{key:median(v['at'][str(s)][key] for v in values) for key in
              ('home_m','yaw_deg','vx_m_s','mpc_yaw_rate_rad_s','age_ms','issue_to_commit_ms','mpc_age_s')}
                for s in STAMPS}) for end in ('C0','C1') for values in [[v for k,v in arms.items() if k.endswith(end)]]},
        arms=arms,decisions_sha256=hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest())
    args.output.write_text(json.dumps(report,indent=1,allow_nan=False)+'\n')
    print(json.dumps({k:report[k] for k in ['metrics','actual_clock','grid','arm_summary']},indent=1))


if __name__ == '__main__':
    main()
