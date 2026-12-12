"""Column-resolved FR to RR history. Inputs here are for offline scoring only."""
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import subprocess
import traceback

import numpy as np

BASE = Path('/root/autodl-tmp')
RUNS = {'L4X_TM02': '67a201f1c76a', 'L4S_wide': 'f334773a0820', 'L5U_wide': '0b8f599a9453'}
NAME = 'P03-dev-CD01'
PAIRS = ('630801-63091', '630801-63092', '630802-63091', '630803-63092')
HISTORY = ('loaded', 'fresh')
FLAGS = dict(deadline=None, wall_deadline_enabled=False, kill_on_conversation_end=False)
HZ = 5000
CELL = .02
HALF = .001**.5/2
LEGS = ('FL', 'FR', 'RL', 'RR')
NEW_MARK = np.array([.92, -.12])
NEW_RECT = np.array([np.r_[NEW_MARK-HALF, NEW_MARK+HALF]])


def read(f):
    return json.loads(f.read_bytes())


def put(f, row, exclusive=False):
    raw = json.dumps(row, allow_nan=False, default=lambda v: v.tolist() if isinstance(v, np.ndarray)
                     else v.item(), ensure_ascii=False, sort_keys=True)
    tmp = f.with_name(f.name + '.%d.tmp' % os.getpid())
    with tmp.open('x', encoding='utf-8') as out:
        out.write(raw + '\n')
        out.flush()
        os.fsync(out.fileno())
    if exclusive:
        os.link(tmp, f)
        tmp.unlink()
    else:
        tmp.replace(f)


def sha(f):
    with f.open('rb') as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(1024*1024), b''):
            h.update(block)
        return h.hexdigest()


def ensure(condition, what):
    if not condition:
        raise ValueError(what)


def tick(t):
    return int(round(float(t)*HZ))


def runs(mask):
    return np.flatnonzero(np.diff(np.r_[False, mask, False].astype(int))).reshape(-1, 2)


def cells(rect):
    ensure((rect[1:, 0] >= rect[:-1, 2]-1e-12).all(), 'target rectangles overlap')
    area = np.prod(rect[:, 2:]-rect[:, :2], axis=1).sum()
    low = np.floor(rect[:, :2].min(0)/CELL).astype(int)
    high = np.floor(rect[:, 2:].max(0)/CELL).astype(int)
    weights = {}
    for x in range(low[0], high[0]+1):
        for y in range(low[1], high[1]+1):
            p = np.array([x, y])*CELL
            w = np.prod(np.maximum(0, np.minimum(p+CELL, rect[:, 2:])-np.maximum(p, rect[:, :2])), axis=1).sum()
            if w > 0:
                weights[x, y] = float(w/area)
    ensure(abs(sum(weights.values())-1) < 1e-9, 'cell ownership gap')
    return weights


def fraction(xy, r):
    out = np.zeros(len(xy))
    possible = np.all((xy+HALF >= r[:, :2].min(0)) & (xy-HALF <= r[:, 2:].max(0)), axis=1)
    # Bound memory even for old targets described by hundreds of swept strips.
    indices = np.flatnonzero(possible)
    for start in range(0, len(indices), 1000):
        ix = indices[start:start+1000]
        points = xy[ix, None, :]
        lengths = np.maximum(0., np.minimum(points+HALF, r[None, :, 2:])-np.maximum(points-HALF, r[None, :, :2]))
        out[ix] = np.sum(lengths[:, :, 0]*lengths[:, :, 1], axis=1)/.001
    return out


def streams(prefix, query):
    events, blocks, inputs, dropped = [], [], {}, 0
    for d in (prefix, query):
        source = d/'material-events.jsonl'
        inputs[str(source)] = sha(source)
        with source.open() as f:
            events.extend(json.loads(s) for s in f)
        packets = list(zip(sorted(d.glob('material-[0-9]*.npz')), sorted(d.glob('actuation-*.npz')), strict=True))
        for i, (m, a) in enumerate(packets):
            inputs[str(m)] = sha(m)
            inputs[str(a)] = sha(a)
            with np.load(m) as x, np.load(a) as y:
                ft, sig = x['foot'], y['signal']
            ts = np.rint(sig[:, 0].astype(float)*HZ).astype(int)
            mat = np.rint(ft[:, 1]*HZ).astype(int)
            extra = len(mat)-len(ts)
            ensure(extra == 0 or (d == query and i == len(packets)-1 and extra == 1 and mat[-1] == ts[-1]+1),
                   'unexpected unmatched material row')
            ensure(np.array_equal(mat[:len(ts)], ts), 'actuation/material alignment')
            dropped += extra
            ft = ft[:len(ts)]
            blocks.append(np.c_[ts, ft[:, 2:18], sig[:, 27:37:3], sig[:, 46:49],
                                np.abs(sig[:, 1:13]*sig[:, 13:25]).sum(1)])
    z = np.concatenate(blocks)
    ensure(np.array_equal(z[:, 0], np.arange(1, len(z)+1)), 'native gap or missing t=0 prefix')
    ensure([e['event_id'] for e in events] == list(range(1, len(events)+1)), 'material event gap')
    ensure(np.all(np.diff([tick(e['time_s']) for e in events]) >= 0), 'material event order')
    return z, events, inputs, dropped


def ledger(events, weights, fr_window, query_window, cutoff, reference):
    """Every positive-pressure load/revisit in the target and one-cell ring.

    Material release is its own measurement. A direct ownership handoff has
    zero unloaded duration. Never apply the earlier detached gap to a handoff.
    """
    ring = {(i+di, j+dj) for i, j in weights for di in (-1, 0, 1) for dj in (-1, 0, 1)}-set(weights)
    writes = defaultdict(list)
    active = {}
    for event in events:
        key = tuple(event['world_key'])
        if key not in weights and key not in ring:
            continue
        t = tick(event['time_s'])
        prev = writes[key][-1] if writes[key] else None
        ensure(event['previous_load_event_id'] == (prev['id'] if prev else -1), 'broken load chain')
        if event['type'] == 'release':
            ensure(key in active and active[key]['leg'] == event['leg'], 'unpaired release')
            active.pop(key).update(off_tick=t, off_id=event['event_id'], release='unloaded')
            continue
        ensure(event['type'] in ('load', 'revisit') and event['normal_N'] > 0, 'invalid write')
        if key in active:
            active.pop(key).update(off_tick=t, off_id=event['event_id'], release='handoff')
        kind = ('source' if event['leg'] == 1 and fr_window[0] <= t < fr_window[1] else
                'query' if event['leg'] == 3 and query_window[0] <= t < query_window[1] else 'other')
        w = dict(id=event['event_id'], leg=event['leg'], tick=t, off_tick=None, off_id=None, release=None,
                 role=kind, initial_N=event['normal_N'], initial_mm2=1e6*event['area_m2'],
                 gap_s=(t-prev['off_tick'])/HZ if prev else None)
        writes[key].append(w)
        active[key] = w
    rows, nearby, intrusion, prepared = [], [], [], []
    owners = Counter()
    for k in sorted(set(weights)|ring):
        loads = writes[k]
        if k in ring:
            if loads:
                nearby.append(dict(key=k, loads=loads))
            continue
        before = [w for w in loads if w['tick'] < reference]
        prev = before[-1] if before else None
        on = prev is not None and (prev['off_tick'] is None or prev['off_tick'] >= reference)
        age = None if not prev or on else (reference-prev['off_tick'])/HZ
        owners[LEGS[prev['leg']] if prev else 'virgin'] += weights[k]
        prepared.extend(w for w in loads if w['role'] == 'source' and w['tick'] < cutoff)
        intrusion.extend(dict(key=k, **w) for w in loads if w['tick'] < cutoff and w['role'] == 'other')
        rows.append(dict(key=k, area_fraction=weights[k], loads=loads, last_id=prev['id'] if prev else None,
                         last_leg=prev['leg'] if prev else None, active_before=on, age_before_s=age))
    last = max((w['off_tick'] for w in prepared if w['off_tick'] is not None), default=None)
    return dict(columns=rows, adjacent=nearby, last_owner_fraction=dict(owners), reference_tick=reference,
                source_activations=len(prepared), last_source_release_tick=last,
                last_source_unloaded_s=(reference-last)/HZ if last and last < reference and
                all(w['off_tick'] is not None and w['off_tick'] < reference for w in prepared) else None,
                intrusions=sorted(intrusion, key=lambda w: w['id']))


def evaluate(prefix, query, hist, mark, rect, stamp, width, commit, end_s):
    z, events, hashes, dropped = streams(prefix, query)
    sw = query/'b0-swings.json'
    hashes[str(sw)] = sha(sw)
    swings = read(sw)
    fr = [s for s in swings if s['leg'] == 1 and 5.15 < s['time_s'] < 5.90]
    ensure(len(fr) == 1, 'ambiguous FR preparation')
    ts = z[:, 0].astype(int)
    last = int(ts[-1])+1
    def flight(s):
        return (tick(.5*(s['time_s']+s['planned_touchdown_s'])),
                min([tick(v['time_s']) for v in swings if v['leg'] == s['leg'] and
                     v['time_s'] > s['time_s']+1e-7]+[last]))
    fr_window = flight(fr[0])
    # Include only the release tail of that stance. A later landing is a new write.
    fr_window = (fr_window[0], min(fr_window[1]+tick(.08), last))
    rr = [s for s in swings if s['leg'] == 3 and commit is not None and tick(s['time_s']) == tick(commit)]
    ensure(commit is None or len(rr) == 1, 'RR commitment not in native swing log')
    qwin = flight(rr[0]) if rr else (last, last)
    x = z[:, 5:17].reshape(-1, 4, 3)
    f = z[:, 17:21]
    soft = z[:, 1:5] > 0
    load = f >= 1
    ov = np.stack([fraction(x[:, j, :2], rect) for j in range(4)], axis=1)
    held = load & soft & (ov >= .2)
    write = (ts >= fr_window[0]) & (ts < fr_window[1])
    prep = runs(held[:, 1] & write)
    source_samples = int(max((b-a for a,b in prep), default=0))
    # A source foot that breaks 1 N briefly can still have positive pressure.
    # The complete event chain below records each such separation and re-load.
    rr_edge = np.flatnonzero((ts >= qwin[0]) & (ts < qwin[1]) & load[:, 3] & ~np.r_[True, load[:-1, 3]])
    edge = int(rr_edge[0]) if len(rr_edge) else None
    target = tick(stamp)
    err_ms = err_mm = onset = confirm = None
    longest = 0
    if edge is not None:
        onset = int(ts[edge])
        err_ms = (onset-target)*1000/HZ
        err_mm = float(np.linalg.norm(x[edge, 3, :2]-mark)*1000)
        spans = runs(held[:, 3] & (ts >= onset) & (ts < qwin[1]))
        longest = int(max((b-a for a,b in spans), default=0))
        confirm = next((int(ts[a+200]) for a,b in spans if b-a >= 201), None)
    cutoff = min(last, confirm+1 if confirm is not None else target+2000)
    qloads = [tick(v['time_s']) for v in events if v['type'] != 'release' and v['leg'] == 3
              and qwin[0] <= tick(v['time_s']) < qwin[1]]
    reference = min([onset or target]+qloads)
    log = ledger(events, cells(rect), fr_window, qwin, cutoff, reference)
    intervals, outside, next_two = [], [], []
    for leg in range(4):
        contact = held[:, leg] & (ts < cutoff)
        if leg == 1 and hist == 'loaded':
            contact &= ~write
        if leg == 3:
            contact &= ts < qwin[0]
        for start, end in runs(contact):
            intervals.append(dict(leg=leg, start_tick=int(ts[start]), end_tick=int(ts[end-1]), samples=int(end-start)))
        loc = x[:, leg]
        inside_x = (loc[:, 0] >= .8+HALF) & (loc[:, 0] <= 2.2-HALF)
        margin = width/2-HALF-np.abs(loc[:, 1])
        bad = inside_x & load[:, leg] & (margin < 0)
        outside.append(dict(leg=leg, samples=int(bad.sum()), max_mm=float(np.max(-margin[bad], initial=0)*1000),
                            impulse_Ns=float(f[bad, leg].sum()/HZ), first_tick=int(ts[bad][0]) if bad.any() else None))
    if rr:
        after = sorted(set(tick(s['time_s']) for s in swings if s['time_s'] > rr[0]['time_s']+1e-7))[:2]
        for lift in after:
            for s in [v for v in swings if tick(v['time_s']) == lift]:
                leg = s['leg']
                start, end = flight(s)
                support = runs(load[:, leg] & (ts >= start) & (ts < end))
                ok = next((int(ts[a]) for a,b in support if b-a >= 201 and a and not load[a-1, leg]), None)
                next_two.append(dict(leg=leg, lift=lift, supported_tick=ok))
    def window(start):
        if start is None:
            return None
        inds = (ts >= start) & (ts < start+2000)
        if int(inds.sum()) != 2000:
            return None
        return dict(impulse_Ns=float(f[inds, 3].sum()/HZ), peak_N=float(f[inds, 3].max()),
                    work_J=float(z[inds, 24].sum()/HZ), slip_m=float(np.linalg.norm(z[inds, 21:23], axis=1).sum()/HZ),
                    sinkage_mm=float(-x[inds, 3, 2].min()*1000))
    valid = bool(source_samples >= 201 and log['source_activations'] and log['last_source_unloaded_s'] is not None
                 if hist == 'loaded' else not log['source_activations'] and not source_samples)
    isolated = valid and not log['intrusions'] and not intervals and reference < last
    return dict(material=log, protected_through_tick=cutoff-1, source_window=fr_window, query_window=qwin,
                source_samples=source_samples, prepared=valid, direct_interference=intervals, isolated=isolated,
                onset_tick=onset, confirmation_tick=confirm, consecutive=longest, clock_ms=err_ms, error_mm=err_mm,
                outside=outside, following=next_two, common_400ms=window(target), onset_400ms=window(onset),
                sustained_400ms=window(confirm-200 if confirm else None), final_tick=last-1, expected_end_tick=tick(end_s),
                event_count=len(events), native_unpaired_tail=dropped, inputs=hashes)


def audit(root):
    path = root/'native'
    path.mkdir(exist_ok=False)
    rows = []
    errors = []
    for key, version in RUNS.items():
        tree = BASE/('MCP-RL-p02x-'+version)
        head = subprocess.check_output(['git', '-C', str(tree), 'rev-parse', 'HEAD'], text=True).strip()
        ensure(head.startswith(version), 'source identity')
        for pair in PAIRS:
            for hist in HISTORY:
                d = tree/'work/p02x/artifacts'/(key+'_'+hist)/pair
                short = key == 'L4X_TM02'
                q = d/('transport' if short else 'query')
                target = BASE/('MCP-RL-p02x-'+RUNS['L4S_wide'])/'work/p02x/artifacts'/('L4S_wide_'+hist)/pair/'episode.issued'
                record = path/f'{key}-{pair}-{hist}.json'
                try:
                    old = read(target)
                    src = q/'result.json' if short else d/'result.json'
                    if short:
                        pre = read(d/'prefix.json')
                        ensure(pre['source_sha256'] == old['original_sha256'] and pre['target'] == old['mark'], 'source mismatch')
                        cmd = read(src)['flight']
                        stamp, width = cmd['target_s'], 1.2
                    else:
                        issue = read(d/'episode.issued')
                        ensure(issue['rect'] == old['rect'] and issue['mark'] == old['mark'], 'mark mismatch')
                        stamp, width = issue['planned_s'], issue['width_m']
                        if not src.exists():
                            # Interrupted P02 serialization. Consume only complete values before the boundary.
                            src, = d.glob('result.json.*.tmp')
                            raw = src.read_bytes()
                            marker = b'"return_swing_samples": '
                            ensure(raw.endswith(marker), 'unrecognized old serialization failure')
                            cmd = json.loads(raw[:-len(marker)].rstrip().removesuffix(b',')+b'}')['committed']
                        else:
                            cmd = read(src)['committed']
                    mark = np.asarray(old['mark'])
                    result = evaluate(d/'prefix', q, hist, mark, np.asarray(old['rect']), stamp, width,
                                      cmd['lift_s'] if cmd else None, 9.5 if short else 30.2)
                    ensure(result['final_tick'] == result['expected_end_tick'], 'truncated record')
                    for f in {src, target, d/'prefix.json'} | (set() if short else {d/'episode.issued'}):
                        result['inputs'][str(f)] = sha(f)
                    row = dict(run=key, pair=pair, history=hist, stamp_s=stamp, width_m=width,
                               source=head, query=str(q), marked_xy=mark.tolist(), route='outbound' if short else 'Shuttle_reverse',
                               committed=bool(cmd), isolated=result['isolated'], prepared=result['prepared'],
                               rewritten=bool(result['material']['intrusions']), direct=bool(result['direct_interference']),
                               narrow_margin_mm=1000*(.15-HALF-abs(float(mark[1]))),
                               age_s=result['material']['last_source_unloaded_s'], events=result['event_count'],
                               off_strip=sum(o['samples'] for o in result['outside']))
                    put(record, dict(row=row, trace=result), True)
                    rows.append(dict(row, detail=str(record), sha256=sha(record)))
                except Exception:
                    errors.append(dict(run=key, pair=pair, history=hist, error=traceback.format_exc()))
                put(root/'audit-progress.json', dict(closed=len(rows), errors=errors))
    summary = dict(id=NAME+'-audit', ok=len(rows)==24, passed=False, valid=len(rows), expected=24, failures=len(errors),
                   new_physics_steps=0, E600=False, blocks={}, **FLAGS)
    for key in RUNS:
        block = [x for x in rows if x['run'] == key]
        summary['blocks'][key] = dict(completed=len(block), committed=sum(x['committed'] for x in block),
             outside_narrow=sum(x['narrow_margin_mm'] < 0 for x in block), isolated=sum(x['isolated'] for x in block),
             direct=sum(x['direct'] for x in block), rewritten=sum(x['rewritten'] for x in block),
             silent_rewrite=sum(x['rewritten'] and not x['direct'] for x in block),
             fresh_touched=sum(x['history']=='fresh' and not x['prepared'] for x in block))
    put(root/'audit.json', dict(summary, rows=rows, errors=errors), True)
    return summary
