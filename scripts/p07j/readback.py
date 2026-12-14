"""Read-only independent event / MPC / actuation audit, invoked by snapshot.py.

On D57 this file is consumed via stdin from the PC. It never imports the
controller or writes in a runtime. Only aggregate evidence leaves the server.
"""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np

LEGS = ('FL','FR','RL','RR')


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def arrays(folder,pattern,*keys):
    parts = []
    for p in sorted(folder.glob(pattern)):
        with np.load(p) as v:
            parts.append([v[k] for k in keys])
    assert parts
    return [np.concatenate(s) for s in zip(*parts)]


def first(x,y,dt):
    n = min(len(x),len(y))
    if not n:
        return None
    err = np.max(abs(x[:n].astype(float)-y[:n].astype(float)).reshape(n,-1),axis=1)
    dif = np.flatnonzero(err>1.e-9)
    return dict(peak=float(err.max()),first_index=int(dif[0]) if len(dif) else None,
                first_ms=float((dif[0]+int(dt==.2))*dt) if len(dif) else None)


def event_readback(folder,doc,raw,parent):
    # k=0 is the first physical sample strictly after branch origin.
    a,b = doc['window']
    off = 10*(b-a)
    events = doc['contacts']
    touches = {e['target_event_id']:e for e in events if e['kind']=='actual_touchdown'}
    lifts = [e for e in events if e['kind']=='liftoff_committed' and round(e['time_s']*500)>=b]
    saved = doc['clock_audit']['post_lifts']
    assert len(lifts)==len(saved)
    with np.load(folder/'impact.npz') as z:
        edits = z['edits']
    assert sha(folder/'impact.npz')==doc['impact']['evidence']
    peaks = []
    resolved = []
    events_unobserved = 0
    for i,(e,h) in enumerate(zip(lifts,saved)):
        ids = e['target_event_ids']
        new = [LEGS.index(v) for v in e['legs']]
        old = [k for k in range(4) if k not in new]
        assert e['handover']['support_legs']==old and e['handover']['ready'] and h['order']==e['commit_id']
        onset = round(5000*e['time_s'])-10*a
        limit = next((round(o['time_s']*5000)-10*a-1 for o in lifts[i+1:]
                      if set(e['legs'])&set(o['legs'])),len(raw))
        confirmation = None
        if all(k in touches for k in ids):
            t = max(round(5000*touches[k]['time_s']) for k in ids)-10*a-1
            valid = np.all(raw[t:limit,new]>=.1*parent['mass']*9.81,axis=1)
            if len(valid)>=201:
                hits = np.flatnonzero(np.convolve(valid,np.ones(201,dtype=int),'valid')==201)
                if len(hits):
                    confirmation = t+int(hits[0])+201
        assert h['confirmed_ms']==(None if confirmation is None else (confirmation-off)/5.)
        if confirmation is None:
            events_unobserved += 1
            resolved.append(None)
            continue
        f = raw[onset:confirmation,old]
        assert len(f)>=20
        im = max(np.convolve(x,np.ones(20),'valid').max() for x in f.T)*.0002
        resolved.append(im)
        group = edits[edits[:,2]==i+1]
        if not len(group):
            continue
        cut = (int(group[0,0])-a)*10
        if cut>=confirmation:
            continue
        assert onset<=cut and all(int(x) in new for x in group[:,1])
        ix,leg = np.unravel_index(raw[cut:confirmation,old].argmax(),(confirmation-cut,2))
        idx = cut+int(ix)
        peaks.append(dict(ordinal=i+1,old=LEGS[old[leg]],peak_N=float(raw[idx,old[leg]]),
                          total_N=float(raw[idx].sum()),after_brake_ms=(idx+1-cut)/5.,
                          after_release_ms=(idx+1-off)/5.,confirm_after_brake_ms=(confirmation-cut)/5.))
    def worst(n):
        return float(max(resolved[:n])) if len(resolved)>=n and None not in resolved[:n] else None
    return dict(lifts=len(lifts),confirmed=len(lifts)-events_unobserved,missing=events_unobserved,
                worst_first4_Ns=worst(4),worst_first10_Ns=worst(10),
                braked_confirmed=len(peaks),peak_in_40ms=sum(e['after_brake_ms']<=40 for e in peaks),
                largest_braked_peak=max(peaks,key=lambda r:r['peak_N']) if peaks else None)


def preview_readback(folder,doc,u):
    ledger = folder/'j7-candidates.jsonl'
    if not ledger.exists():
        return None
    assert sha(ledger)==doc['j7']['candidates_sha']
    if not ledger.stat().st_size:
        return dict(choices=0)
    wd = folder/'w55-f'
    tm,F,X,C = arrays(wd,'w62-horizons-*.npz','time','planned_force','state','contact')
    tick,mpc,force,mapped,active,target = arrays(wd,'control-*.npz','time','mpc_force','force',
                                'mapped_u','active_wbc_contact','redistributed_force_target')
    conf = read(wd/'manifest.json')['config']
    a,b = doc['window']
    mass = read(folder.parent/'parent.json')['mass']
    plans = {round(t*500):i for i,t in enumerate(tm)}
    offsets = []
    failures = {}
    kinds = {}
    first_difference = None
    checked = different = rejected = shifts = 0
    with ledger.open() as f:
        for line in f:
            e = json.loads(line)
            j = plans[e['tick']]
            k = e['tick']-a
            rows = e['candidates']
            assert len(rows)==4 and e['tick']>=b and np.array_equal(e['contact'],C[j])
            valid = []
            offsets.append(e['elapsed_ns']*1e-6)
            for r in rows:
                if not r['ok']:
                    rejected += 1
                    reason = r.get('error','mapped_rejection')
                    failures[reason] = failures.get(reason,0)+1
                    continue
                assert r['hard_rows']==190 and r['margin_rad']>=0
                assert r['wbc_status'] in (1,2) and r['mpc_status'] in (1,2)
                assert r['max_row_residual']<=r['original_tolerance']*(10 if r['wbc_status']==2 else 1)
                # Centroidal vertical motion must be implied by planned forces.
                force_sum = np.array(r['force'])[:,:,2].sum(1)
                estimate = conf['mpc']['dt_s']*(force_sum/mass-9.81)
                v = np.array(r['state'])[:,11]
                assert np.max(abs(np.diff(v)-estimate))<1.e-3
                paths = r['paths']
                assert [p['delay_nodes'] for p in paths]==[0,1,2,None]
                assert paths[1]['stages'][:1]==paths[2]['stages'][:1]==paths[3]['stages'][:1]
                assert paths[2]['stages'][:2]==paths[3]['stages'][:2]
                assert all(max(abs(x) for x in y['new'])==0 for y in paths[-1]['stages'])
                old = e['old']
                cost = (.65*max(r['wbc_force'][i][2] for i in old)+.30*r['tracking_N']
                        +.25*mass*r['body_error']+.15*r['swing_error']
                        +2.*max(0.,.04-r['margin_rad'])/.04+max(0.,1.-r['torque_margin_Nm']))
                assert abs(cost-r['return_cost'])<1.e-9
                valid.append(r)
                checked += 1
            if valid:
                one = min(valid,key=lambda r:(r['model_cost'],r['id']))['id']
                two = min(valid,key=lambda r:(r['model_cost']+r['return_cost'],r['id']))['id']
                assert e['one']==one and e['two']==two and not e['fallback']
            else:
                assert e['fallback'] and e['selected']==0
            chosen = e['selected']
            assert chosen==e[doc['arm']]
            r = rows[chosen]
            assert np.array_equal(r['force'],F[j]) and np.array_equal(r['state'],X[j])
            if e.get('applied'):
                assert k<len(u) and round(tick[k]*500)==e['tick']
                assert np.array_equal(u[k],mapped[k]) and np.array_equal(u[k],e['actual_u'])
                assert np.array_equal(mpc[k],F[j,0]) and np.array_equal(active[k],C[j,0])
                if not e['fallback']:
                    assert np.array_equal(u[k],r['mapped']) and np.array_equal(force[k],r['wbc_force'])
                    assert np.array_equal(target[k],r['wbc_target'])
            if e['one']!=e['two']:
                different += 1
                if first_difference is None:
                    first_difference = dict(tick=e['tick'],after_release_ms=2*(e['tick']-b),
                                            one=e['one'],two=e['two'],lift=e['lift'])
            shifts += int(chosen!=0 and not np.array_equal(F[j],rows[0]['force']))
            kinds[chosen] = kinds.get(chosen,0)+1
    assert len(offsets)==doc['j7']['decisions'] and rejected==doc['j7']['rejected']
    return dict(choices=len(offsets),checked_previews=checked,rejected=rejected,reasons=failures,
                changed_vs_nominal=shifts,disagreement=different,first_disagreement=first_difference,
                selections=kinds,extra_p50_ms=float(np.median(offsets)),extra_p95_ms=float(np.percentile(offsets,95)))


def audit(folder,receipt):
    doc = read(folder/'result.json')
    assert sha(folder/'result.json')==receipt
    parent = read(folder.parent/'parent.json')
    assert sha(folder.parent/'parent.json')==doc['parent_sha256']
    assert sha(folder/'signals.npz')==doc['clock_sha256']
    with np.load(folder/'signals.npz') as z:
        u = z['applied_ctrl']
        fz = z['raw_fz']
    assert len(fz)==doc['steps'] and len(u)==doc['applied_ticks']
    a,b = doc['window']
    r = dict(receipt=receipt,physics=len(fz),sent=len(u))
    if not len(fz):
        return r
    act, = arrays(folder,'actuation-*.npz','signal')
    assert np.array_equal(np.rint(act[:,0]*5000),a*10+np.arange(1,len(fz)+1))
    assert np.array_equal(fz.astype('f4'),act[:,27:37:3])
    time,mapped = arrays(folder/'w55-f','control-*.npz','time','mapped_u')
    assert np.array_equal(np.rint(time[:len(u)]*500),a+np.arange(len(u)))
    assert np.array_equal(mapped[:len(u)],u)
    if doc.get('prewrite_refusal'):
        refusal = read(folder/'strict-rejection.json')
        assert len(mapped)==len(u)+1 and not refusal['write_performed']
        assert np.array_equal(refusal['raw'],mapped[-1])
    e = event_readback(folder,doc,fz,parent)
    assert e['confirmed']==doc['clock_audit']['confirmed']
    r.update(confirmation=e,preview=preview_readback(folder,doc,u))
    return r


def compare_pair(folder,card,left,right):
    p,q = folder/(card+'-'+left),folder/(card+'-'+right)
    x,y = [read(z/'result.json') for z in (p,q)]
    assert x['window']==y['window'] and x['parent_sha256']==y['parent_sha256']==sha(folder/'parent.json')
    a,b = x['window']
    with np.load(p/'signals.npz') as h, np.load(q/'signals.npz') as k:
        u,v = h['applied_ctrl'],k['applied_ctrl']
        fx,fy = h['raw_fz'],k['raw_fz']
    r = dict(left=left,right=right,card=card,x=sha(p/'result.json'),y=sha(q/'result.json'),
             ctrl_rad=first(u,v,2),fz_N=first(fx,fy,.2))
    if not len(u) or not len(v):
        return r
    r['same_action'] = np.array_equal(u,v) and np.array_equal(fx,fy)
    if right=='twin':
        assert r['same_action'] and x['stop']==y['stop'] and x['success']==y['success']
    if right!='two':
        return r
    # Identify the first departure from the other arm on actually published
    # horizons, independent of the outer-controller decision ledger.
    ts,F,X = arrays(p/'w55-f','w62-horizons-*.npz','time','planned_force','state')
    tt,G,Y = arrays(q/'w55-f','w62-horizons-*.npz','time','planned_force','state')
    n = min(len(ts),len(tt))
    changed = np.flatnonzero(np.max(np.abs(F[:n]-G[:n]).reshape(n,-1),axis=1)>1.e-9)
    if not len(changed):
        return r
    j = int(changed[0])
    assert np.array_equal(ts[:j+1],tt[:j+1])
    stamp = round(ts[j]*500)
    cut = stamp-a
    assert cut>=b-a and np.array_equal(u[:cut],v[:cut]) and np.array_equal(fx[:10*cut],fy[:10*cut])
    initial_gap = float(abs(X[j,0]-Y[j,0]).max())
    # Pre-existing offline 1e-6 diagnostic compares two *outputs* of different
    # QPs. Retain its failure explicitly. The two actual inputs must be identical.
    initial_check = bool(initial_gap<=1.e-6)
    gap_axis = int(np.argmax(abs(X[j,0]-Y[j,0])))
    with np.load(p/'trajectory.npz') as h, np.load(q/'trajectory.npz') as k:
        assert np.array_equal(h['control'][:cut+1,:38],k['control'][:cut+1,:38])
    with np.load(p/'domain-physics.npz') as h, np.load(q/'domain-physics.npz') as k:
        assert np.array_equal(h['samples'][:10*cut],k['samples'][:10*cut])
    arms = []
    for f in (p,q):
        with (f/'j7-candidates.jsonl').open() as stream:
            arms.append(next(row for row in map(json.loads,stream) if row['tick']==stamp))
    m,l = arms
    assert m['candidates']==l['candidates'] and m['feasible_set']==l['feasible_set']
    assert m['original_q']==l['original_q'] and m['contact']==l['contact'] and m['estimate']==l['estimate']
    assert all(np.array_equal(u['state'][0],v['state'][0]) for u,v in zip(m['candidates'],l['candidates'])
               if 'state' in u and 'state' in v)
    assert np.array_equal(X[j,0],m['candidates'][m['selected']]['state'][0])
    assert np.array_equal(Y[j,0],l['candidates'][l['selected']]['state'][0])
    assert m['selected']==m['one']!=l['two']==l['selected']
    def trial(item):
        c = item['candidates'][item['selected']]
        return dict(candidate=c['id'],old_wbc_N=[c['wbc_force'][h][2] for h in item['old']],
                    analytic=c['model_cost'],feedback=c['return_cost'],gain=c['gain'])
    r['first_plan_change'] = dict(tick=stamp,release_ms=2*(stamp-b),same_state=True,
              identical_candidates=True,qp_initial_gap=initial_gap,qp_gap_axis=gap_axis,
              offline_gap_limit=1.e-6,offline_gap_passed=initial_check,feasible_set=m['feasible_set'],one=trial(m),two=trial(l),
              max_horizon_N=float(abs(F[j]-G[j]).max()),first_stage_N=float(abs(F[j,0]-G[j,0]).max()),
              vz_delta_m_s=float(Y[j,1,11]-X[j,1,11]),lift=m['lift'],
              port_rad=float(abs(u[cut]-v[cut]).max()) if cut<min(len(u),len(v)) else None)
    rec = r['first_plan_change']
    act = [arrays(d,'actuation-*.npz','signal')[0] for d in (p,q)]
    sl = slice(10*cut,10*cut+200)
    df = (act[1][sl].astype(float)-act[0][sl].astype(float)) if len(act[0][sl])==len(act[1][sl]) else []
    if len(df)==200:
        rec.update(first_tau_Nm=float(abs(df[0,13:25]).max()),first_fz_N=float(abs(fy[cut*10]-fx[cut*10]).max()),
                   max_fz_change_over_40ms_N=float(abs(fy[sl]-fx[sl]).max()))
        old = m['old']
        for obj,forces in [(rec['one'],fx[sl]),(rec['two'],fy[sl])]:
            peak_at,leg = np.unravel_index(forces[:,old].argmax(),(200,2))
            obj.update(old_peak_40ms_N=float(forces[peak_at,old[leg]]),total_at_peak_N=float(forces[peak_at].sum()),
                       peak_at_ms=float((peak_at+1)/5),old_leg=LEGS[old[leg]],
                       max_old_4ms_Ns=float(max(np.convolve(h,np.ones(20),'valid').max() for h in forces[:,old].T)*.0002))
    if r['fz_N'] and r['fz_N']['first_ms'] is not None:
        r['first_plan_change']['response_delay_ms'] = round(r['fz_N']['first_ms']-2*cut,6)
    return r


def main(items):
    out = {}
    for name,parent,cases,pairs in items:
        d = Path(parent)/name
        assert name.startswith('P04-dev-J7-') and d.parent.parent.name=='work'
        z = out[name] = dict(branches={},pairs={},errors={})
        for label,receipt in cases.items():
            try:
                z['branches'][label] = audit(d/label,receipt)
            except Exception:
                import traceback
                z['errors'][label] = traceback.format_exc()[-1000:]
        for card,left,right in pairs:
            label = card+'-'+right
            try:
                z['pairs'][label] = compare_pair(d,card,left,right)
            except Exception:
                import traceback
                z['errors']['pair-'+label] = traceback.format_exc()[-1000:]
    print(json.dumps(out,allow_nan=False))


if __name__=='__main__':
    main(jobs_to_read)
