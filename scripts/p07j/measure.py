"""Read back executed dynamics and compare same-parent interventions."""
import numpy as np
from p04.native_review import sha, read, packet, check, LEGS
from p06j.audit import readback


def impulse(f, n):
    if len(f) < n:
        return None
    s = np.vstack([np.zeros(f.shape[1]), np.cumsum(f,axis=0)])
    return float((s[n:]-s[:-n]).max()*.0002)


def score(path, r):
    audit = readback(path)
    a,b = r['window']
    offset = (b-a)*10
    with np.load(path/'signals.npz') as z:
        f = z['raw_fz']
        tr = z['trace']
    act, = packet(path,'actuation-*.npz',['signal'])
    check(len(f)==r['steps'] and (not len(f) or np.array_equal(f.astype('f4'), act[:,27:37:3])),
          '5 kHz applied force')
    y = dict(audit=audit, observed=len(f), completed=r['completed'], success=r['success'],
             stop=r['stop'], receipt=sha(path/'result.json'), parent=r['parent_sha256'],
             hard=r['hard_verified'], port=r['port_verified'], hold=r['hold_last200'],
             fourth=r['clock_audit']['fourth'], confirmed=r['clock_audit']['confirmed'],
             first_tick=r['j7']['first_tick'], changes=r['impact']['verified'])
    if len(f)<=offset:
        return y
    post = f[offset:]
    power = np.abs(act[:,1:13].astype(float)*act[:,13:25]).sum(1)
    check(np.isclose(power.sum()*.0002,r['work_J'],rtol=1e-5,atol=1e-5), '5 kHz work')
    dist = r.get('directed_progress_m')
    work = power[offset:].sum()*.0002
    y.update(post_ms=len(post)/5., post_single_N=post.max(), post_total_N=post.sum(1).max(),
             post_4ms_Ns=impulse(post,20), post_20ms_Ns=impulse(post,100),
             post_work_J=work, full_slip_m=r['slip_m'], net_m=dist,
             post_J_m=work/dist if dist and dist>0 else None)
    s = -1 if read(path.parent/'parent.json')['spec']['route']=='reverse' else 1
    if len(tr)>b-a:
        x = tr[b-a:,3]
        idx = np.flatnonzero(s*(x-x[0])>=.6)
        if len(idx):
            y.update(at_60cm_ms=2*int(idx[0]), to_60cm_J=power[offset:offset+10*idx[0]].sum()*.0002)
    # Half-open physical indices represent samples strictly after lift through confirmation.
    events = []
    for e in r['clock_audit']['post_lifts']:
        old = [j for j,k in enumerate(LEGS) if k not in e['legs']]
        start = round(e['lift_ms']*5)
        end = e['confirmed_ms']
        v = dict(order=e['ordinal'], old=old, lift_ms=e['lift_ms'], confirmed_ms=end,
                 incomplete=e['incomplete'])
        if end is not None:
            stop = round(end*5)
            z = post[start:stop,old]
            check(len(old)==2 and 0<=start<stop<=len(post), 'event bounds')
            v.update(old_peak_N=z.max(), old_4ms_Ns=impulse(z,20), old_20ms_Ns=impulse(z,100))
        events.append(v)
    y['handover'] = events
    for n in (4,10):
        series = [e.get('old_4ms_Ns') for e in events[:n]]
        y[f'worst_first{n}_Ns'] = max(series) if len(series)==n and None not in series else None
    return y


def pair(left, right, x, y, twin=False):
    from p04.closed_native import compare
    check(x['window']==y['window'] and x['parent_sha256']==y['parent_sha256']==sha(left.parent/'parent.json'),
          'parent, release')
    a,b = x['window']
    n = min(x['steps'],y['steps'])//10
    onsets = [v['j7']['first_tick']-a for v in (x,y) if v['j7']['first_tick'] is not None]
    cut = n if twin else min([n,*onsets])
    change = None
    if x['arm']=='one' and y['arm']=='two':
        import json
        cut = n
        with (left/'j7-candidates.jsonl').open() as p, (right/'j7-candidates.jsonl').open() as q:
            for m,l in zip(p,q):
                m,l = json.loads(m),json.loads(l)
                if m['tick']-a>=n and l['tick']-a>=n:
                    break
                for key in ('tick','contact','estimate','old','new','original_q','feasible_set','candidates','one','two'):
                    check(m[key]==l[key], 'candidate inputs or preview differ before selection: '+key)
                if m['selected']!=l['selected']:
                    cut = m['tick']-a
                    change = dict(tick=m['tick'],after_release_ms=(m['tick']-b)*2,
                                  one=m['selected'],two=l['selected'],same_candidate_set=True)
                    for key,field in [('force','plan_N'),('state','state_max'),('mapped','ctrl_rad'),
                                      ('wbc_force','wbc_N'),('wbc_target','target_N')]:
                        u = np.array(m['candidates'][m['selected']][key])
                        v = np.array(l['candidates'][l['selected']][key])
                        change[field] = float(abs(u-v).max())
                    break
    check(cut>=min(b-a,n), 'intervention before release')
    if not n:
        return dict(ticks=0, passed=None)
    proof = compare(left,right,cut)
    check(proof['passed'], 'prior state/command/force mismatch')
    with np.load(left/'domain-physics.npz') as p, np.load(right/'domain-physics.npz') as q:
        check(np.array_equal(p['samples'][:10*cut],q['samples'][:10*cut]),'external wrench')
    with np.load(left/'j6-clock.npz') as p, np.load(right/'j6-clock.npz') as q:
        for k in ('hashes','proxies','received','observation'):
            check(np.array_equal(p[k][:cut],q[k][:cut]),'sensor prefix '+k)
    if twin:
        check(x['steps']==y['steps'] and x['stop']==y['stop'] and x['success']==y['success'],
              'same-action terminal mismatch')
        with np.load(left/'signals.npz') as p, np.load(right/'signals.npz') as q:
            check(all(np.array_equal(p[k],q[k],equal_nan=True) for k in ('raw_fz','applied_ctrl','trace')),
                  'same-action mismatch')
    proof.update(twin=twin, first_feedback_change=change, both_completed=x['completed'] and y['completed'],
                 both_pass=x['success'] and y['success'])
    return proof
