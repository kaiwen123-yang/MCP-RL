"""Previously trained alternate arms, same seed and identical commanded world."""
from collect import work as collect, HERE, np, json, concurrent
from geometry import metrics
import csv

def extract(args):
    seed,panel,arm=args
    out=HERE/f'{arm}-{seed}-{panel}.npz'
    if not out.exists(): collect(args)
    d=dict(np.load(out))
    alt=json.loads(str(d['meta']))
    base=json.loads((HERE/f'g{seed}-{panel}.json').read_text())
    failures={r['world']:r for r in base if r['kind']=='fall'}
    hits=[]
    for i,r in enumerate(alt):
        if r['world'] not in failures or r['kind']!='pass':continue
        orig=failures[r['world']]
        assert orig['signature']==r['signature'] and orig['matrix']==r['matrix']
        assert r['end']==600
        rr,signals=metrics(r,*(d[key][i]for key in ['q','v','f','tau','ctrl','actor','kin','cmd','omega','q0','v0']))
        hits.append((rr,np.column_stack(list(signals.values())),list(signals)))
    return hits

if __name__=='__main__':
    work=[(s,p,'band' if s!=7914 else 'events') for s in (7911,7913,7914) for p in ('now','lag30','straight')]
    with concurrent.futures.ProcessPoolExecutor(max_workers=3) as ex:
        matches=[]
        for z in ex.map(extract,work):
            print('n',len(z),flush=True)
            matches.extend(z)
    from sagittal import idx, full, rows
    results=[]
    cases={r['case']:r for r in rows}
    for r,x,keys in matches:
        assert list(idx)==keys
        r['x']=x
        orig=cases[r['case']]
        assert orig['kind']=='fall'
        z=full(r)
        rec=dict(id=r['case'],reference='events' if r['seed']==7914 else 'band',
                 matrix=r['matrix'],control_sha=r['trace'],control_checkpoint=r['checkpoint'])
        for name in ['stride_net_m','stride_delta_speed','d_fraction','d_ftau_thigh','d_f_pos','d_f_target',
                     'd_ftd_pos','d_f_tracking','d_pitch','d_f_orientation','d_f_com','d_fVerticalT','d_tilt']:
            if name not in z: continue
            rec[name]=orig['summary'][name];rec['ref_'+name]=z[name]
        results.append(rec)
    assert len(results)==319
    with (HERE/'same-seed.csv').open('w',newline='') as f:
        wc=csv.DictWriter(f,fieldnames=list(results[0]));wc.writeheader();wc.writerows(results)
