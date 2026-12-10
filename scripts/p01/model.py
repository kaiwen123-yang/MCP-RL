"""Leave a packing out. The only label is measured upward impulse from the second probe."""
from pathlib import Path
import sys, json, hashlib
from statistics import fmean
import numpy as np

LABELS = ('fresh','normal_preload','preload_forward_shear','preload_reverse_shear')
AGES = (.04,.34,1.055)
SITES = (0.,.023)


def load(root):
    out = {}
    for seed in range(3201,3209):
        p = next(p for p in (root/f'bed-{seed}.json',root/f'{seed}.json') if p.exists())
        a = json.loads(p.read_bytes())
        if (a['seed'] != seed or not a['ok'] or len(a['rows'])!=24 or a['solver_cap_steps']
            or a['script_sha256']!=hashlib.sha256(Path(__file__).with_name('bed.py').read_bytes()).hexdigest()):
            raise ValueError(f'invalid packing {seed}')
        out[seed] = a
    return out


def analysis(dataset):
    keys, y, geo, shape, labels = [], [], [], [], []
    by = {}
    for i,(seed,data) in enumerate(dataset.items()):
        for r in data['rows']:
            h,t,s = LABELS.index(r['name']),AGES.index(r['rest_s']),SITES.index(r['x_m'])
            z = np.array(r['raster_mm'])
            value = r['probe']['normal_impulse_Ns']
            if len(z)!=169 or (i,h,t,s) in by or not r['probe']['first_load_s'] or r['probe']['first_load_s']<=r['probe']['start_s']:
                raise ValueError('incomplete loading or duplicate')
            by[i,h,t,s] = value
            keys.append((i,h,t,s))
            y.append(value)
            shape.append(z-1000*r['level_m'])
            geo.append([s,t==0,t==1,1000*r['level_m'],z.mean(),z.std(),z.max(),np.median(z),
                        (z==0).sum(),z.max()-1000*r['level_m']])
            labels.append(h)
    y = np.array(y)
    keys = np.asarray(keys)
    main = np.array(geo,dtype=float)
    full = np.column_stack((main,shape))
    # Same dimensions as history. One independent label permutation per bed, shared by all its ages/sites.
    rng = np.random.default_rng(1021)
    perm = np.array([rng.permutation(4) for _ in dataset])
    feat = {'summary':main,'surface':full}
    for name,cls in [('history_only',labels),('history',labels),('shuffled',perm[keys[:,0],keys[:,1]])]:
        h = np.eye(4)[cls]
        feat[name] = np.column_stack((main[:,:3] if name=='history_only' else full,h,h*keys[:,3:4]))
    result = {}
    for penalty in (1.,10.,100.):
        result[str(penalty)] = res = {}
        for name,X in feat.items():
            pred = np.zeros_like(y)
            for test in range(len(dataset)):
                val = keys[:,0]==test
                x,a = X[~val],y[~val]
                Z = (X-x.mean(0))/np.maximum(x.std(0),1e-7)
                z = Z[~val]
                weights = np.linalg.solve(z.T@z+penalty*np.eye(z.shape[1]),z.T@(a-a.mean()))
                pred[val] = Z[val]@weights+a.mean()
            err = np.abs(pred-y)
            res[name] = dict(mae=float(err.mean()),by_site=[float(err[keys[:,3]==s].mean()) for s in range(2)],
                             per_bed=[float(err[keys[:,0]==i].mean()) for i in range(8)])
    contrasts = []
    for s,x in enumerate(SITES):
        for t,age in enumerate(AGES):
            vals = np.array([[by[i,h,t,s] for h in range(4)] for i in range(8)])
            diff = vals[:,2]-vals[:,3]
            contrasts.append(dict(x_m=x,park_s=age,mean_Ns=dict(zip(LABELS,vals.mean(0).tolist())),
                forward_minus_reverse_Ns=diff.tolist(),mean_abs_shear_contrast_Ns=float(abs(diff).mean()),
                mean_abs_preload_vs_fresh_Ns=float(abs(vals[:,1]-vals[:,0]).mean()),
                forward_smaller=int(sum(diff<0))))
    return dict(ok=True,scope='Simulation only. Exploratory sensitivity, no selected test winner. '
                'Prescribed preparation label is privileged. Response is impulse (N s).',
                packings=len(dataset),rows=len(keys),actual_steps=sum(a['actual_steps'] for a in dataset.values()),
                contrasts=contrasts,leave_one_bed_out_ridge=result)


if __name__=='__main__':
    print(json.dumps(analysis(load(Path(sys.argv[1]))),indent=2,allow_nan=False))
