"""Offline event, action and work audit of the frozen rv3 A forks. No simulator.
Run with PYTHONPATH=src:scripts. Inputs are the original jobs or a subset
reconstructed from their release members, never the aggregate success labels alone.
"""
from pathlib import Path
import argparse
import json
import numpy as np

from w63.ab_native import overlap, runs, soft_mask, SOLE
from w63.reorient_oracle_segments import power_ticks

ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT / 'docs/research/20261210-s1-review/segment_decomposition.json'
DT = 0.0002


def read(p):
    return json.loads(p.read_bytes())


def tick(t):
    return np.rint(np.asarray(t, dtype=float) / DT).astype(np.int64)


def first(mask):
    ix = np.flatnonzero(mask)
    return int(ix[0]) if ix.size else None


def load(paths, key):
    def extract(path):
        with np.load(path, allow_pickle=False) as z:
            return z[key]
    return np.concatenate([extract(p) for p in paths])


def verify_clock(foot, act):
    t = tick(foot[:, 1])
    if not np.all(np.diff(t) == 1) or not np.array_equal(t, tick(act[:len(t), 0])):
        raise ValueError('Misaligned native data or gap')
    return t


def prefix(base, s):
    src = base / 'support'
    common = base / 'common'
    f = load([sorted(src.glob('material-*.npz'))[-1]] + sorted(common.glob('material-*.npz')), 'foot')
    a = load([sorted(src.glob('actuation-*.npz'))[-1]] + sorted(common.glob('actuation-*.npz')), 'signal')
    t = verify_clock(f, a)
    reg = read(src/'registration.json')
    target = s['pre_action_public']['target']
    if reg['parent_support_sha256'] != s['parent_support_sha256'] or t[-1] != tick(s['fork_s']):
        raise ValueError('Wrong parent')
    fr = f[:, 9:12]
    fz = a[:, 30]
    start, end = tick(target['source_start']), tick(target['t_reg'])
    end_air = tick(s['confirmed_release_s'])
    source = (t >= start) & (t <= end)
    air = (t >= end_air - 200) & (t <= end_air)
    if not (end - start == 200 and source.sum() == air.sum() == 201 and
            np.all(soft_mask(fr[source, :2]) & (fz[source] >= 1.)) and
            np.all((fz[air] < 1.) & (fr[air, 2] >= .001))):
        raise ValueError('FR did not pass native span check')
    return dict(id=s['id'], reg_tick=end, source_start_tick=start, flight_confirm_tick=end_air,
                split_tick=t[-1], visibility_lag_ms=(t[-1]-end_air)*.2,
                FR_min_N=fz[source].min(), FR_flight_min_mm=fr[air, 2].min()*1000,
                source_to_split_unloads=sum(e['event']=='FR_threshold_unload' for e in s['common_events']),
                residual_split_um=s['current_material_truth']['residual_m']*1e6)


def free_surface(cells, s, before):
    """Last archived 500 Hz sample strictly before the common first divergence/contact.
    Average over the fixed treated cells using registration-intersection areas.
    """
    t = tick(cells[:, 0])
    last = np.max(t[t < before])
    subset = cells[t == last]
    lookup = {(int(r[1]), int(r[2])): r for r in subset}
    rows = np.array([lookup[tuple(k)] for k in s['treated_cell_keys']])
    weights = s['target_intersection_areas_m2']
    return dict(pre_tick=int(last), residual_um=float(np.average(-50000*rows[:, 3], weights=weights)),
                loaded_cells=int((rows[:, 9] > 0).sum()))


def trace(folder, s, ref):
    mats = sorted(folder.glob('material-*.npz'))[:3]
    f = load(mats, 'foot')
    a = load(sorted(folder.glob('actuation-*.npz')), 'signal')
    t = verify_clock(f, a)
    if t[0] != tick(s['fork_s'])+1 or not np.all(np.diff(tick(a[:, 0])) == 1):
        raise ValueError('Non-contiguous actuators')
    pos = f[:, 6:18].reshape(-1, 4, 3)
    fz = a[:len(f), 27:37:3]
    target = s['pre_action_public']['target']
    fraction = np.zeros_like(fz, dtype=float)
    for leg in range(4):
        xy = pos[:, leg, :2]
        choice = (fz[:, leg] >= 1.) & soft_mask(xy)
        points = np.flatnonzero(choice)
        for part in range(0, len(points), 512):
            ids = points[part:part+512]
            fraction[ids, leg] = overlap(xy[ids], target['rectangles'])/SOLE
    intrusion = first(np.any(fraction[:, :3] > 0, axis=1))
    area = fraction[:, 3]
    first_hit = first(area > 0)
    lengths = [b-a0-1 for a0, b in runs(area[:intrusion] >= .20)]
    spans = max(lengths, default=0)
    swings = [r for r in read(folder/'b0-swings.json')
              if r['leg'] == 3 and tick(r['time_s']) >= t[0]-1]
    if len(swings) < 3:
        raise ValueError('Missing three initial RR swings')
    dist = lambda v: 1000*np.linalg.norm(np.asarray(v)[:2]-target['xy'])
    rr = [dict(t=tick(x['time_s']), mode=x['mode'], guided=x['guided'],
               target_distance_mm=dist(x['landing']), shift_mm=1000*np.linalg.norm(x['delta_m'][:2]))
          for x in swings[:3]]
    work = np.r_[0., np.cumsum(power_ticks(a))]
    home = ref['home_s']
    at = lambda clock: work[int(tick(clock)-t[0]+1)]
    turn = s['registered_fork_s']+11.
    whole = work[-1]+s['common_work_J']
    if abs(whole-ref['work_J']) > .01:
        raise ValueError('Endpoint work mismatch')
    if abs(np.count_nonzero(area)*DT-ref['loaded_s']) > 1.e-8:
        raise ValueError('First three chunks do not cover all registered RR time')
    ct = load([folder/'trajectory.npz'], 'control')
    if not np.all(np.diff(tick(ct[:, 0])) == 10):
        raise ValueError('Control clock')
    before = np.flatnonzero(tick(ct[:, 0])==tick(turn))
    r = dict(id=s['id'], history=ref['history'], mode=ref['mode'], completed=ref['success'],
             first_three_RR=rr, native_start=t[0], native_end=t[-1], actuation_samples=len(a),
             peak_overlap=area.max(), interference_tick=None if intrusion is None else t[intrusion],
             max_pre_interference_span_ms=spans*.2, local_40ms=spans>=200,
             first_overlap_tick=None if first_hit is None else t[first_hit],
             RR_swing_number_at_hit=None if first_hit is None else
             sum(int(tick(x['time_s']) <= t[first_hit]) for x in swings),
             first_actual_dist_mm=None if first_hit is None else dist(pos[first_hit, 3]),
             split_to_hit_s=None if first_hit is None else (first_hit+1)*DT,
             full_or_partial_J=whole, work_error_J=whole-ref['work_J'],
             to_return_command_J=s['common_work_J']+at(turn),
             home_error_at_return_command_m=np.linalg.norm(ct[before[0], 1:3]-s['home_xy']) if len(before) else None,
             return_command_to_home_J=None if home is None else at(home)-at(turn),
             after_home_J=None if home is None else work[-1]-at(home))
    if home is not None and abs(r['after_home_J'] - ref['after_home_J']) > 1.e-4:
        raise ValueError('Home alignment error')
    return r, dict(t=t, fz=fz, act=a, work=work, control=ct, cells=mats)


def compare(s, pair, histories):
    a, b = histories
    ra, rb = pair
    n = min(len(a['t']), len(b['t']))
    if not np.array_equal(a['t'][:n], b['t'][:n]):
        raise ValueError('Clock gap')
    hit = [x['first_overlap_tick'] for x in pair if x['first_overlap_tick'] is not None]
    anchor = min(hit) if hit else None
    forces = a['fz'][:n].astype(float) - b['fz'][:n].astype(float)
    first_d = first(np.any(forces != 0, axis=1))
    first_tick = None if first_d is None else int(a['t'][first_d])
    q = dict(id=s['id'], mode=ra['mode'], first_any_Fz_difference_tick=first_tick,
             reference_hit_tick=anchor, both_completed=ra['completed'] and rb['completed'])
    if anchor is not None:
        i = int(anchor-a['t'][0])
        pre = min([anchor] + ([] if first_tick is None else [first_tick]))
        q['pre_contact'] = [free_surface(load(h['cells'], 'cells'), s, pre) for h in histories]
        q['local'] = {}
        # Align once on measured contact. No best-shift search or interpolation.
        # Different windows at each contact are descriptive, not paired causal work.
        if len(hit)==2:
            q['loaded_minus_fresh_hit_ms'] = (hit[0]-hit[1])*DT*1000.
            q['each_hit_aligned'] = {}
        for ms in (20, 100, 350):
            j = i+5*ms
            if j > n:
                continue
            diff = forces[i:j, 3]
            q['local'][str(ms)] = dict(peak_abs_RR_delta_N=np.max(np.abs(diff)),
                RR_abs_force_diff_integral_Ns=np.abs(diff).sum()*DT, RR_impulse_delta_Ns=diff.sum()*DT,
                work_delta_J=(a['work'][j]-a['work'][i])-(b['work'][j]-b['work'][i]))
            if len(hit)==2:
                u, v = [int(h-a['t'][0]) for h in hit]
                if max(u,v)+5*ms <= n:
                    du = a['fz'][u:u+5*ms,3].astype(float)-b['fz'][v:v+5*ms,3].astype(float)
                    q['each_hit_aligned'][str(ms)] = dict(peak_abs_RR_delta_N=np.max(np.abs(du)),
                        RR_abs_force_diff_integral_Ns=np.abs(du).sum()*DT,
                        RR_impulse_delta_Ns=du.sum()*DT)
    if q['both_completed']:
        q['delta'] = {k: ra[k]-rb[k] for k in ('to_return_command_J','return_command_to_home_J',
                      'after_home_J','full_or_partial_J')}
        q['delta']['from_inward_plane_to_home_J'] = ra['plane_return_J']-rb['plane_return_J']-q['delta']['after_home_J']
    return q


def run(path):
    old = read(OLD)['rows']
    out = dict(parents=[], branches=[], pairs=[], new_robot_steps=0, updates=0, new_QP=0,
               native_Hz=5000, cell_Hz=500, convention='loaded minus fresh, poststep end tick. Pre-contact array order loaded,fresh. Local duration from first recorded qualifying sample to last; no extrapolation. Home = first observed stable interval confirmation in prior review. No retrospective changes to original labels.')
    for name in sorted({r['id'] for r in old}):
        base = path/name
        if (base/'job').is_dir():
            base = base/'job'
        s = read(base/'split.json')
        out['parents'].append(prefix(base, s))
        for mode in range(4):
            refs = {x['history']:x for x in old if x['id']==name and x['mode']==mode}
            if not refs:
                continue
            pair, hist = [], []
            for label in ('loaded','fresh'):
                r, h = trace(base/f'{label}-{mode}', s, refs[label])
                r['plane_return_J'] = refs[label]['return_J']
                pair.append(r)
                hist.append(h)
            out['branches'].extend(pair)
            out['pairs'].append(compare(s, pair, hist))
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('jobs', type=Path)
    parser.add_argument('dest', type=Path)
    args = parser.parse_args()
    print('Writing offline rv3 audit to', args.dest)
    result = run(args.jobs)
    args.dest.write_text(json.dumps(result, indent=1, allow_nan=False, default=lambda x: x.item())+'\n')
