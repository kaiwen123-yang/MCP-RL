#!/usr/bin/env python3
"""Read-only recount of committed W63 evidence; never imports project modules or runs physics."""
import argparse
import collections
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(rows):
    return dict(
        n=len(rows),
        unique_supports=len({r['source_prefix'] for r in rows}),
        route_success=sum(bool(r['frozen_route_success']) for r in rows),
        frozen_revisit=sum(bool(r['frozen_revisit']) for r in rows),
        any_positive_RR=sum(bool(r['positive_eligible_RR']) for r in rows),
        sustained_RR=sum(bool(r['new_later_RR_confirmed']) for r in rows),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo', required=True, type=Path)
    ap.add_argument('--out', required=True, type=Path)
    args = ap.parse_args()
    repo = args.repo.resolve()
    out = args.out.resolve()
    if out == repo or repo in out.parents:
        raise ValueError('Output must be outside the repository')
    base = repo/'results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w63'
    source = base/'development/source-stance'
    index_path = base/'index.json'
    d = read(index_path)
    job_counts = collections.Counter()
    f_heads = collections.defaultdict(list)
    e_heads = []
    p2_closed = []
    for name, record in d['jobs'].items():
        counts = record.get('counts', {})
        job_counts.update(counts)
        if name.startswith('E3-train-'):
            e_heads.append(dict(id=name, counts=counts, source_commit=record['source_commit'],
                                closed=record.get('closed'), verified_assets=len(record.get('verified_assets', []))))
        if name.startswith('F3-pair-') and counts.get('F_formal_pair'):
            arm, seed, number = name.removeprefix('F3-pair-').rsplit('-', 2)
            f_heads[(arm, int(seed))].append(int(number))
        if name.startswith('p2-'):
            p2_closed.append(dict(id=name, state=record['state'], closed=record.get('closed'),
                                  real_queries=record.get('real_queries'),
                                  verified_assets=len(record.get('verified_assets', []))))
    ev_path = source/'evidence-26fa0cd984d763d2.json'
    ev = read(ev_path)
    keys = ['source_prefix', 'case', 'material', 'native_samples', 'frozen_route_success',
            'frozen_reason', 'frozen_revisit', 'old_low_release_s',
            'flight_onset_retrospective_s', 'flight_confirmation_available_s',
            'new_later_RR_confirmed', 'new_gap_from_confirmation_s', 'positive_eligible_RR',
            'source_threshold_unloads', 'source_threshold_reloads',
            'choices_made_while_old_released_new_unconfirmed', 'recording_sha256']
    rows = []
    for group, arms in ev['native_rows'].items():
        for arm, r in arms.items():
            rows.append(dict(group=group, arm=arm, **{key: r.get(key) for key in keys}))
    groups = {}
    for label, fn in [('arm', lambda r: r['arm']), ('case', lambda r: r['case']),
                      ('arm_case', lambda r: r['arm']+'/'+r['case'])]:
        groups[label] = {value: summarize([r for r in rows if fn(r) == value])
                         for value in sorted({fn(r) for r in rows})}
    matched = []
    for group, arms in ev['native_rows'].items():
        for a, b in [('A0C0', 'A0C1'), ('A1C0', 'A1C1')]:
            if a in arms and b in arms:
                matched.append(dict(group=group, arms=[a,b],
                                    route=[arms[x]['frozen_route_success'] for x in (a,b)],
                                    sustained=[arms[x]['new_later_RR_confirmed'] for x in (a,b)]))
    confirm_path = source/'native-registration-confirmation.json'
    confirm = read(confirm_path)
    confirmation_groups = {}
    for label, fn in [('family', lambda r:r['family']), ('family_case', lambda r:r['family']+'/'+r['case']),
                      ('mixed_case', lambda r:r['case'])]:
        groups2 = {}
        for value in sorted({fn(r) for r in confirm['rows']}):
            sub = [r for r in confirm['rows'] if fn(r) == value]
            groups2[value] = dict(n=len(sub),
                unique_supports=len({r['source_prefix_sha256'] for r in sub}),
                positive_RR=sum(r['max_RR_before_other_after_flight_confirmed_fraction']>0 for r in sub),
                sustained_RR=sum(r['first_RR_40ms_onset_s'] is not None and
                                 r['first_RR_40ms_onset_s']>=r['earliest_confirmed_flight_s'] for r in sub),
                fractions=[r['max_RR_before_other_after_flight_confirmed_fraction'] for r in sub])
        confirmation_groups[label] = groups2
    registration_path = repo/'experiments/terrain_memory/w63/source-stance-v3/registration.json'
    totals_to_check = ['E_formal_used', 'E3_formal_robot_steps', 'E3_actual_policy_updates',
                       'E3_extra_execution_response_steps', 'F_formal_pair', 'F_formal_query']
    summary = dict(
        index_sampled=d['sampled'], index_sha256=digest(index_path),
        source_generation=d['source_stance_generation'],
        stale_earlier_release_registration=d['release_registration'],
        frozen_registration_sha256=digest(registration_path),
        formal_counts={k:dict(header=d['counts'].get(k,0), jobs_sum=job_counts[k]) for k in totals_to_check},
        closed_E_heads=e_heads,
        closed_F_heads=[dict(method=arm, seed=seed, pairs=len(numbers), indexes=sorted(numbers))
                        for (arm,seed),numbers in sorted(f_heads.items())],
        closed_P2_parents=p2_closed,
        p2_fixed_evidence=dict(sha256=digest(ev_path), planned=ev['planned_P2'], sealed=ev['sealed_P2'],
                              unsealed=ev['unsealed_P2'], summary=summarize(rows), grouped=groups,
                              matched=matched, rows=rows,
                              newly_executed_steps=ev['issued_new_physics_steps'],
                              rewritten_frozen_scores=ev['frozen_revisit_score_adjustments'],
                              corrected_controller_closed_loop_measured=ev['new_controller_closed_loop_measured']),
        earlier_confirmation=dict(sha256=digest(confirm_path), grouped=confirmation_groups,
                                  non_native_prefixes=confirm['non_native_prefixes']),
        post_clearance=read(source/'post-clearance.json')['summary'],
        resource_snapshot=d['resource'],
        latest_native_clocks=d['latest_native_clocks'],
        relevant_actual_commands={k:v for k,v in d['actual_commands'].items() if k.startswith(('E3-', 'F3-', 'p2-'))},
        caveat='Committed snapshot only. Published index counters are recounted per indexed job; no claim of reading unpublished native receipts or live D57 state.'
    )
    out.mkdir(parents=True, exist_ok=True)
    (out/'recount_w63.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(dict(formal=summary['formal_counts'], p2=summary['p2_fixed_evidence']['summary'],
                         grouped=groups, F_heads=summary['closed_F_heads'],
                         P2_closed=p2_closed),ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
