"""Offline P03-dev-CD02. Measure the impulse actually reloading each prior writer.

Every branch retains its original eligibility. The 500 Hz ownership attribution
is checked against the same-sample force. It is never substituted for 5 kHz
impulse, and does not diagnose hidden-state benefit on its own.
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import traceback

import numpy as np

from .cdaudit import HZ, FLAGS, LEGS, ensure, read, put, sha, tick


def prior(events, reference, fr):
    previous = {}
    for e in events:
        t = tick(e['time_s'])
        if t >= reference:
            break
        key = tuple(e['world_key'])
        if e['type'] == 'release':
            ensure(previous[key]['id'] == e['previous_load_event_id'], 'release without prior event')
            previous[key]['end'] = t
        else:
            label = 'FR_source' if e['leg']==1 and fr[0]<=t<fr[1] else LEGS[e['leg']]+'_other'
            previous[key] = dict(id=e['event_id'], begin=t, end=None, role=label)
    return previous


def measure(prefix, q, trace):
    start = trace['onset_tick']
    if start is None:
        return dict(measured=False, reason='no_bound_rising_edge')
    if trace['final_tick'] < start+1999:
        return dict(measured=False, reason='right_censored')
    reference = trace['material']['reference_tick']
    events = []
    def verify(f):
        ensure(sha(f) == trace['inputs'][str(f)], 'changed telemetry: '+str(f))
    for path in [prefix, q]:
        f = path/'material-events.jsonl'
        verify(f)
        with f.open() as stream:
            events.extend(map(json.loads, stream))
    sources = prior(events, reference, trace['source_window'])
    target = {tuple(k['key']) for k in trace['material']['columns']}
    first = {}
    for event in events:
        t = tick(event['time_s'])
        if reference <= t < start+2000 and event['leg']==3 and event['type']!='release':
            key = tuple(event['world_key'])
            if key not in first:
                first[key] = t
    force, cell = [], []
    for mf, af in zip(sorted(q.glob('material-[0-9]*.npz')), sorted(q.glob('actuation-*.npz')), strict=True):
        end = int(af.stem.split('-')[1])
        if end < start or end >= start+2000+HZ:
            continue
        verify(mf)
        verify(af)
        with np.load(mf) as m, np.load(af) as a:
            c = m['cells']
            f = a['signal']
            ft = m['foot'][:len(f)]
        ts = np.rint(f[:, 0].astype(float)*HZ).astype(int)
        keep = (start<=ts)&(ts<start+2000)
        force.append(np.c_[ts[keep], f[keep, 36], ft[keep, 5]])
        if not len(c):
            continue
        tc = np.rint(c[:, 0]*HZ).astype(int)
        keep = (start<=tc)&(tc<start+2000)&(c[:, 9]>0)&(c[:, 10]==3)&(c[:, 12]>0)
        cell.extend((int(t), (int(row[1]),int(row[2])), float(row[12])) for t,row in zip(tc[keep], c[keep]))
    v = np.vstack(force)
    ensure(np.array_equal(v[:, 0], np.arange(start,start+2000)), '5kHz gap')
    samples = v[(v[:, 0]%10)==0]
    checks = Counter()
    for t,key,n in cell:
        checks[t] += n
    delta = np.asarray([checks[int(t)] for t in samples[:, 0]])-samples[:, 1]*samples[:, 2]
    ensure(np.max(np.abs(delta)) < 2e-5, 'same-clock soft force mismatch')
    def window(duration):
        n = duration*5
        groups = Counter()
        by_key = Counter()
        for t,key,nz in cell:
            if t>=start+n:
                continue
            owner = sources.get(key, {}).get('role', 'virgin')
            groups[owner] += nz/500
            by_key[key] += nz/500
        impulse = sum(groups.values())
        rows = []
        for key,value in sorted(by_key.items()):
            own = sources.get(key, {})
            ensure(key in first, 'unbound RR cell')
            gap = None if own.get('end') is None else (first[key]-own['end'])/HZ
            rows.append(dict(key=key, on_target=key in target, prior=own.get('role','virgin'), first_tick=first[key],
                             prior_release_tick=own.get('end'), unloaded_s=gap, Ns=value))
        hits = [r for r in rows if r['on_target'] and r['prior']=='FR_source']
        mass = sum(r['Ns'] for r in hits)
        usable = [r for r in hits if r['unloaded_s'] is not None]
        return dict(total_5k_Ns=float(v[:n,1].sum()/HZ), soft_500_Ns=impulse, last_owner_500_Ns=dict(groups),
                    on_target_FR_500_Ns=mass, on_target_FR_soft_share=mass/impulse if impulse else None,
                    target_FR_weighted_gap_s=sum(r['Ns']*r['unloaded_s'] for r in usable)/mass
                    if len(usable)==len(hits) and mass else None, columns=rows)
    return dict(measured=True, onset_tick=start, reference_tick=reference,
                maximum_500Hz_normal_residual_N=float(np.max(np.abs(delta))),
                ms40=window(40), ms400=window(400))


def gather(root):
    if (root/'audit.json').exists():
        info = read(root/'audit.json')
        for row in info['rows']:
            d = Path(row['detail'])
            q = Path(row['query'])
            yield (row['run'], row['pair'], row['history'], q.parent/'prefix', q, d, row['sha256'])
    elif (root/'run.json').exists():
        for row in read(root/'run.json')['rows']:
            method = row['route']+'-'+row['method']
            q = root/'physics'/(row['pair']+'-'+row['history'])/method
            yield (method, row['pair'], row['history'], q.parent/'prefix', q, q/'audit.json', row['audit_sha256'])
    else:
        raise ValueError('requires closed CD01 audit or simulation root')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    ensure(os.environ.get('CODEX_HOOK')=='0' and os.environ.get('W61_SLOTS'), 'shared W61 lease required')
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    failures = []
    for tag,pair,hist,prefix,q,d,expected in gather(args.source.resolve()):
        key = dict(run=tag, pair=pair, history=hist, input=str(d), input_sha256=expected)
        try:
            ensure(sha(d)==expected, 'CD01 detail changed')
            src = read(d)
            trace = src.get('trace', src)
            rows.append(dict(key, isolated=trace['isolated'], **measure(prefix, q, trace)))
        except Exception:
            failures.append(dict(key, error=traceback.format_exc()))
    report = dict(id='P03-dev-CD02', ok=bool(rows) and not failures, passed=False, expected=len(rows)+len(failures),
                  measured=sum(r['measured'] for r in rows), missing=sum(not r['measured'] for r in rows),
                  failed=len(failures), new_physics=0, scope='offline load attribution, named previous writer at pre-contact freeze',
                  **FLAGS)
    put(args.out/'comparison.json', dict(report, rows=rows, failures=failures), True)
    print(json.dumps(report), flush=True)
    return 0 if report['ok'] else 1


if __name__=='__main__':
    raise SystemExit(main())
