"""Final-only evaluation on the fixed J6 pair denominators and parent splits."""
import numpy as np
import torch
from p07 import force as f,wide
from p07.common import check,put,sha
from .contrast_data import audit


def metrics(a,pairs,flags,values):
    i,j = pairs.T
    pred = values[:,0]
    truth = a['pre_peak'][i]-a['pre_peak'][j]
    imp = a['pre_impulse'][i]-a['pre_impulse'][j]
    gate = values[:,4]
    pred = np.where(abs(pred)<=1.e-4,0.,pred)
    regret = np.where(pred>0,np.maximum(0.,-truth),np.where(pred<0,np.maximum(0.,truth),abs(truth)*.5))
    out = {}
    for key in ('all','identical_commands','verified_null','early_change','early_informative',
                'early_small','delta_ge_1N'):
        mask = np.ones(len(i),bool) if key=='all' else flags[key]
        parents = a['parent'][i[mask]]
        def equal_parent(v):
            x = v[mask]
            return f.avg(np.array([x[parents==k].mean() for k in np.unique(parents)]))
        informative = mask & flags['delta_ge_1N']
        out[key] = dict(n=int(mask.sum()),parents=len(set(parents)),
            groups=len(set(a['group'][i[mask]])),mean_regret_N=f.avg(regret[mask]),
            parent_mean_regret_N=equal_parent(regret),peak_delta_mae_N=f.avg(abs(pred-truth)[mask]),
            abs_predicted_delta_N=f.avg(abs(pred[mask])),parent_abs_predicted_delta_N=equal_parent(abs(pred)),
            impulse_delta_mae_Ns=f.avg(abs(values[:,1]-imp)[mask]),
            raw_forecast_abs_delta_N=f.avg(abs(values[mask,2])),
            predicted_tie_rate=f.avg(pred[mask]==0),over_1N_prediction=f.avg(abs(pred[mask])>=1.),
            informative=int(informative.sum()),correct_order=f.avg((pred*truth>0)[informative]),
            informative_regret_N=f.avg(regret[informative]),
            gate=f.avg(gate[mask]) if (gate>=0).all() else None)
    return out


@torch.inference_mode()
def compare(net,d,past,pairs,delay=False):
    device = d['x'].device
    net.eval()
    chunks = []
    for k in range(0,len(pairs),128):
        ix = torch.as_tensor(pairs[k:k+128].reshape(-1),device=device)
        n = len(ix)//2
        if delay:
            r = torch.zeros((2*n,8),device=device)
            r[:,0] = 10.25/13.
            z = wide.prepare(d,past,ix,r,'fixed')
            args = tuple(z[t] for t in f.INPUTS)
        else:
            args = f.inputs(d,ix)
        if not k:
            check(all(torch.equal(t[::2],t[1::2]) for t in (args[0],args[1],args[2],args[4])),
                  'unequal packet prefix')
        y = net(*args)
        value,raw,logit = net.contrast(y,n)
        gate = value.new_full((n,1),-1.) if logit is None else logit.sigmoid()
        if not k:
            keys = ('logw','levels','pair_token')
            sel = torch.arange(2*n,device=device)
            def remap(idx):
                return net.contrast({k:t.index_select(0,idx) for k,t in y.items() if k in keys},n)
            rev,_,reverse_gate = remap(sel^1)
            same,_,_ = remap(sel-sel%2)
            check(torch.allclose(rev,-value,atol=2e-5,rtol=1e-5)
                  and not torch.count_nonzero(same),'orientation or self discrepancy')
            if logit is not None:
                check(torch.allclose(reverse_gate,logit,atol=2e-5),'asymmetric execution gate')
        scores = torch.cat([value,raw,gate],1)
        chunks.append(scores.cpu().numpy())
    values = np.concatenate(chunks)
    values[:,:4] *= np.array([10.,.06,10.,.06],dtype='float32')
    check(np.isfinite(values).all(),'finite paired outputs')
    return values


def evaluate(net,out,d,a,ids,pairs,stats,past,train_labels,train_stats):
    results,archive = {},{}
    for j,name in enumerate(f.SPLITS):
        p = pairs[j]
        check(np.isin(p,ids[j]).all(),'evaluation split')
        flags,counts = audit(a,p,stats,past) if j else (train_labels,train_stats)
        archive[name+'_rows'] = p
        archive[name+'_parent'] = a['parent'][p[:,0]]
        archive[name+'_group'] = a['group'][p[:,0]]
        for k,x in flags.items():
            archive[name+'_'+k] = x
        branch = results[name] = dict(strata=counts)
        for delayed in ([False,True] if j==2 else [False]):
            view = 'lag20' if delayed else 'recorded'
            values = compare(net,d,past,p,delayed)
            archive[name+'_'+view] = values
            branch[view] = metrics(a,p,flags,values)
    data = out/'pairs.npz'
    np.savez_compressed(data,**archive)
    with np.load(data,allow_pickle=False) as z:
        check(set(z.files)==set(archive) and all(np.array_equal(z[k],v) for k,v in archive.items()),
              'pair prediction archive')
    put(out/'pairs.json',dict(results=results,archive=sha(data),
        columns=['paired_peak_N','paired_impulse_Ns','decoder_peak_N','decoder_impulse_Ns','gate_or_minus1'],
        definition='left minus right. Earlier command means before both pre-takeover endpoints, not necessarily before their peaks.',
        tie='prediction within 1e-4 N. Ties receive expected regret under uniform choice.',
        scope='J6 retrospective pairs. Same six S7 held parents, not a new external panel. No online decision or closed-loop evidence.'))
    return results['test']
