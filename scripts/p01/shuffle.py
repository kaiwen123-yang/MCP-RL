"""Packing-wise label permutation sensitivity. Retain correlations across all ages and sites.
No exchangeability claim. CUDA on D57, CPU oracle on the same committed packings.
"""
import json, sys, time
import numpy as np
from p01.model import load, LABELS, AGES
from p01.protocol import DATA


def compute(cuda, repeats, *, scores=False):
    start = time.monotonic()
    beds = load(DATA/'beds')
    geo, y, h, s, b = [], [], [], [], []
    for i,a in enumerate(beds.values()):
        for r in a['rows']:
            z = np.asarray(r['raster_mm'])
            t = AGES.index(r['rest_s'])
            x = float(r['x_m']>0)
            ref = 1000*r['level_m']
            geo.append([x,t==0,t==1,ref,z.mean(),z.std(),z.max(),np.median(z),
                        (z==0).sum(),z.max()-ref])
            h.append(LABELS.index(r['name']))
            s.append(x)
            b.append(i)
            y.append(r['probe']['normal_impulse_Ns'])
    geo,y,h,s,b = map(np.array,(geo,y,h,s,b))
    rng = np.random.default_rng(61210)
    labels = np.stack([h]+[rng.random((8,4)).argsort(1)[b,h] for _ in range(repeats)])
    if cuda:
        import torch
        torch.cuda.reset_peak_memory_stats()
    def estimate(X,Y,mask):
        tr = X[:,~mask,:]
        mu,sd = tr.mean(1,keepdims=True),tr.std(1,keepdims=True)
        A = (X-mu)/np.maximum(sd,1e-7)
        f,g = A[:,~mask],A[:,mask]
        target = Y[~mask]-Y[~mask].mean()
        eye = np.eye(A.shape[-1])*10.
        if cuda:
            f,g,target,eye = (torch.as_tensor(q,device='cuda',dtype=torch.float64) for q in (f,g,target,eye))
            prod = f.transpose(1,2)
            w = torch.linalg.solve(prod@f+eye,(prod@target).unsqueeze(-1))
            p = (g@w)[:,:,0].cpu().numpy()
        else:
            prod = f.transpose(0,2,1)
            w = np.linalg.solve(prod@f+eye,(prod@target)[...,None])
            p = (g@w)[:,:,0]
        return np.abs(p+Y[~mask].mean()-Y[mask]).mean(1)
    base = np.mean([estimate(geo[None],y,b==i) for i in range(8)])
    vals = []
    for idx in range(0,len(labels),256):
        l = np.eye(4)[labels[idx:idx+256]]
        M = np.concatenate((np.broadcast_to(geo,(len(l),)+geo.shape),l,l*s[None,:,None]),axis=2)
        vals.extend(np.mean([estimate(M,y,b==i) for i in range(8)],axis=0).tolist())
    obs = vals[0]
    stats = dict(geometry_MAE_Ns=float(base),geometry_history_MAE_Ns=obs,
                 blocked_shuffle_p05_p50_p95_Ns=np.quantile(vals[1:],[.05,.50,.95]).tolist(),
                 shuffled_at_least_as_good=sum(v<=obs for v in vals[1:]))
    result = dict(ok=True,device='cuda' if cuda else 'cpu',repeats=repeats,packings=8,
                scope='Descriptive sensitivity only. Summary geometry and nominal park duration, penalty 10.',
                peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20 if cuda else 0,
                wall_s=time.monotonic()-start,**stats)
    return (result, np.asarray(vals)) if scores else result


if __name__=='__main__':
    cuda = '--cuda' in sys.argv
    if not cuda:
        result = compute(False,1024)
    else:
        result, actual = compute(True,4096,scores=True)
        cpu, expected = compute(False,4096,scores=True)
        np.testing.assert_allclose(actual,expected,atol=1e-8,rtol=1e-8)
        require_count = cpu['shuffled_at_least_as_good']==result['shuffled_at_least_as_good']
        if not require_count:
            raise ValueError('CPU/CUDA permutation count mismatch')
        result.update(cpu_verified_permutations=len(expected)-1,cpu_wall_s=cpu['wall_s'],
                      cpu_max_abs_delta_Ns=float(np.max(np.abs(expected-actual))))
        ref = json.loads((DATA/'shuffle.json').read_text())
        for k in ('geometry_MAE_Ns','geometry_history_MAE_Ns'):
            np.testing.assert_allclose(ref[k],result[k],atol=1e-8,rtol=1e-8)
    print(json.dumps(result,allow_nan=False))
