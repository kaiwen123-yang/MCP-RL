"""Recompute W2 and W3 from signed tasks. Units are parents, never frames."""
from .contact_report import owner, OUT, write
from .common import check, sha, put
from . import g3, w2, w3, s3_fit, w3_data
from collections import defaultdict, Counter
from itertools import product
from functools import lru_cache
import numpy as np
import hashlib


def stats_by_parent(rows, arm, ref, measure='qualified', group='assigned'):
    cells = defaultdict(dict)
    for r in rows:
        if r['variant'] in (arm, ref):
            cell = cells[r['parent'], r['position']]
            check(r['variant'] not in cell, 'replicate collision')
            cell[r['variant']] = r
    parents = defaultdict(list)
    gain = loss = same = differing = 0
    for (i, j), pair in cells.items():
        a, b = pair[arm], pair[ref]
        check(a['input_sha'] == b['input_sha'] and a['speed'] == b['speed'], 'pairing')
        if measure not in ['qualified', 'completed', 'unverified_lifts', 'success'] and not (a['completed'] and b['completed']):
            continue
        d = float(a[measure]) - float(b[measure])
        gain += d > 0
        loss += d < 0
        same += d == 0
        differing += a['ctrl_hash'] != b['ctrl_hash']
        parents[i].append(d)
    if not parents:
        return {}
    x = np.array([np.mean(v) for v in parents.values()])
    # Equal weight for each parent, including all its assigned, paired scenarios.
    rng = np.random.default_rng(12272026)
    ci = np.quantile(x[rng.integers(len(x), size=(20000, len(x)))].mean(1), [.025, .975])
    return dict(group=group, variant=arm, reference=ref, metric=measure,
                positive=int(gain), negative=int(loss), tied=int(same), different_commands=int(differing),
                parents=len(x), parent_plus=int((x>0).sum()), parent_minus=int((x<0).sum()),
                difference=float(x.mean()), lower=float(ci[0]), upper=float(ci[1]),
                parent_deltas={k:float(np.mean(v)) for k,v in parents.items()})


def summary(rows, groups):
    results = []
    for group in groups:
        table = defaultdict(list)
        for r in rows:
            key = tuple(r[x] for x in group)
            table[key].append(r)
        for key,t in table.items():
            done = [r for r in t if r['completed']]
            a = dict(zip(group, key))
            a.update(N=len(t), parents=len({r['parent'] for r in t}), group='/'.join(group),
                     failure_reasons=dict(Counter(r['failure'] for r in t)))
            for k in ('covered','before_exposure','completed','success','loaded_success','qualified',
                      'numerical_ok','lift_requests','unverified_lifts','only_veto_loaded',
                      'late','late_unloaded','first_ready','first_plan','first_load','first_permit',
                      'timing_over_2ms','online_array_mismatch','flipped_at_opportunity'):
                a[k] = sum(r.get(k,0) for r in t)
            for k in ('rmse','rms_all','slip_m','work_J','work_J_m','slip_m_m','vxy_rmse','force_rmse',
                      'projection_fraction','projection_Nms','base_rp_rate','joint_margin','max_wait_ms',
                      'median_half_ms','max_yield_m','yaw_rmse','fraction_single','mismatch',
                      'loaded_duty','planned_duty','after_lift_loss','slip_rate_end','lift_count_s',
                      'latency_p99','contact_disagree','attainment','energy_loss_j','min_height'):
                val = [r[k] for r in done if r.get(k) is not None]
                if val:
                    a[k+'_complete_median'] = float(np.median(val))
            a['max_rate_error'] = max(r['rate_error'] for r in t)
            results.append(a)
    return results


def audit_trace(r, path, obs):
    check(sha(path) == r['trajectory_sha256'], 'record hash')
    with np.load(path, allow_pickle=False) as z:
        for k in z.files:
            check(np.isfinite(z[k]).all(), 'nonfinite '+k)
        h, ev, load, lift, u, c = (z[k] for k in ['history','events','loads','lifts','command','checks'])
        check(len(ev)==len(h)==len(c)==len(u)==r['ticks'] and len(lift)==r['lift_requests'], 'ticks')
        check(hashlib.sha256(u.tobytes()).hexdigest()==r['ctrl_hash'], 'commands')
        check(np.array_equal(np.flatnonzero(ev[:,1]),lift[:,0]) and
              int(lift[:,7].sum())==r['actual_load_count'], 'load at release')
        check(int((c[:,15]).sum())==r['steps'], 'physics length')
        check(np.isclose(float(c[:,5].sum(dtype=float)), r['slip_m'], rtol=1e-5, atol=1.e-6), 'integrated slip')
        t = g3.timing(ev,load,h)
        check(t['lifts']==r['lift_requests'], 'lift ledger')
        if 'late' in r:
            check(t['late']==r['late'] and t['only_veto_loaded']==r['only_veto_loaded'], 'wait')
        r.update({k:v for k,v in t.items() if not isinstance(v,list)})
        # Float32 archives are a diagnostic replay. The original double-precision labels prevail.
        r['rounded_label_delta'] = t['released_unloaded']-r['unverified_lifts']
        p = load >= 15.
        stance = ev[:,3:7]==0
        r.update(fraction_single=float(np.mean(p.sum(1)<2)), mismatch=float(np.mean(p!=stance)),
                 loaded_duty=float(p.mean()), planned_duty=float(stance.mean()),
                 latency_p99=r['latency_us'][2], lift_count_s=len(lift)/r['actual_T'])
        rel = np.flatnonzero(ev[:,1])
        rel = rel[rel+10<len(load)]
        # Test 20-ms support continuity after lift, independently of the original gate.
        if len(rel):
            ids = np.where(stance[rel])[1].reshape(-1,2)
            forces = load[(rel[:,None,None]+np.arange(1,11)[None,:,None]),ids[:,None,:]]
            r['after_lift_loss'] = int((forces.sum(2).min(1)<.50*s3_fit.BW).sum())
            r['post_windows'] = len(rel)
        r['slip_rate_end'] = float(c[-500:,5].sum(dtype=float) / min(1.,r['actual_T']))
        for k in ('slip_m','work_J'):
            r[k+'_m'] = r[k]/r['progress_m'] if r['progress_m']>0 else None
        if obs is not None:
            x = s3_fit.inputs(z['estimate'],z['correction'])
            a = s3_fit.reference(x.astype(float),obs)
            v = h[2:,4:6]; idx = h[2:,2].astype(int)
            error = (a>=.9)!=(v>=.9)
            changed = (a[np.arange(len(a)),idx]>=.9)!=(h[2:,6]>.5)
            opportunity = (h[2:,7:11]>.5).all(1)
            r.update(online_array_mismatch=int(error.sum()),
                     flipped_permission=int(changed.sum()),
                     flipped_at_opportunity=int((changed & opportunity).sum()),
                     scored_diagonals=2*len(a),max_abs_replay=float(np.abs(a-v).max()))
    r['failure'] = (r['stop'] or ('movement' if not r['success'] else 'release' if
                    not r['loaded_success'] else 'speed' if not r['qualified'] else 'pass'))
    check(r['qualified']==(r['failure']=='pass'),'disposition')


def main(lane):
    m, root, get = owner(lane)
    q = get(m.END)
    check(not q['formal'], 'development only')
    rows, arms, gait, seeds = [], {}, [], []
    starts = [get(m.entry(i))['state'] for i in m.IDS]
    check(len(set(starts))==len(m.IDS),'physical entries')
    if lane=='w3':
        check(q['acquired']==96 and not q['missing'],'complete W3')
        for name in m.REGIMES:
            nets=[]
            for seed in m.SEEDS:
                k=m.network(name,seed)
                a=get(k); path=root/k/'model.npz'
                check(sha(path)==a['digest'] and a['train']==q['groups'][name] and
                      a['validation']==q['groups']['probe'] and a['trace'][-1][0]+1==a['updates']==3800
                      and a['batch']==2048 and a['device']=='cuda','fit')
                nets.append(s3_fit.parameters(path,3))
                for model,scope in product(['linear','net'],['near','all']):
                    seeds.append(dict(seed=seed,regime=name,model=model,scope=scope,
                            sha256=a['digest'],unique=a['train']['unique_ticks'],loss_trace=a['trace'],
                            **a['metrics'][model][scope]))
            arms[name] = np.r_[[0.]*17,4.,.90,3.,np.concatenate(nets)]
        write('w3-models.csv',seeds)
        jobs=[(m.job(i), i) for i in m.IDS]
    else:
        check(q['entries']==64 and not q['omissions'],'complete W2')
        jobs=[(m.job(i,g), i) for i in m.IDS for g in (0,1)]
    for k,i in jobs:
        block=get(k)
        check(block['parent']==i,'parent')
        if lane=='w2':
            gait.extend(block['gait'])
        for r in block['rows']:
            d=block.get('assigned',r.get('scenario'))
            check(d==(m.spec(i) if lane=='w2' else w3_data.mission(i,r['slot'])),'mission')
            check(r['sense']==3 and r['speed']==d['speed'],'restricted')
            if lane=='w3':
                check(r['clock']==w3_data.clock(i,r['slot']) and
                      r['material']==w3_data.task(i,r['slot'])[r['regime']],'assignment')
            r.update(layout=d['layout'],mission=d['mission'],bend=d['bend'],
                     position=r.get('profile',r.get('slot')),job=k)
            audit_trace(r,root/k/(r['key']+'.npz'),arms.get(r['variant']))
            rows.append(r)
    if lane=='w3':
        write(lane+'-collection.csv',[r for r in rows if i_in_train(r)])
        rows=[r for r in rows if r['parent'] in w3.TEST]
        check(len(rows)==1920,'test rows')
        for k,v in q['test'].items():
            a=[r for r in rows if r['variant']==k]
            for field,target in [('qualified','passed'),('success','motion'),('unverified_lifts','bad'),
                ('lift_requests','lifts'),('only_veto_loaded','only_veto_loaded')]:
                check(sum(r[field] for r in a)==v[target],'W3 summary')
        comps=[('grouped','fixed'),('grouped','shuffle'),('grouped','archive'),('shuffle','fixed'),
               ('shuffle','archive'),('shuffle','no_veto'),('archive','no_veto')]
        groups=[['variant',g]for g in ['setting','clock','speed','mission','layout']]+[['variant','setting','clock']]
    else:
        check(len(rows)==4608,'matrix')
        for key,v in q['table'].items():
            a=[r for r in rows if r['key']==key]
            check(len(a)==v['n'] and sum(x['qualified']for x in a)==v['qualified'],'W2 summary')
        check(all(len({r['ctrl_hash']for r in rows if r['parent']==i and r['variant']==b and r['profile']in pair})==1
             for i,b,pair in product(m.IDS,m.CFG['modes'],[('t5w','t5d'),('plain','sham')])),'shams')
        # The complete 2-4, 4-6 and 6-8 second gait windows have different survivor sets.
        write('w2-windows.csv',gait)
        comps=[('both','base'),('period','both'),('period','base')]
        groups=[['variant',g]for g in ['family','profile','speed','mission','layout']]+[['variant','profile','speed']]
        for r in rows:
            r['coupled_core']=r['profile'] not in ('mixed_old','thin_old','slow_mw','plain','sham','t5d')
        groups+=[['variant','coupled_core'],['variant','coupled_core','speed']]
    write(lane+'-rows.csv',rows)
    write(lane+'-groups.csv',summary(rows,[['variant']]+groups))
    subsets={'assigned':rows}
    for tag in (['clock'] if lane=='w3' else ['speed','coupled_core']):
        for v in sorted({r[tag]for r in rows}):
            subsets[tag+'='+str(v)]=[r for r in rows if r[tag]==v]
    pairs=[stats_by_parent(subset,a,b,k,g) for g,subset in subsets.items() for a,b in comps
           for k in ['qualified','success','completed','unverified_lifts','rmse','slip_m','work_J','mismatch','projection_fraction']]
    write(lane+'-paired.csv',[p for p in pairs if p])
    print(lane,len(rows),len(gait),Counter(r['failure']for r in rows),flush=True)


def i_in_train(r):
    return r['parent'] not in w3.TEST


if __name__=='__main__':
    main('w3')
    main('w2')
