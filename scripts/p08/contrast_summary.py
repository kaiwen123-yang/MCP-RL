"""Read-only, no Torch dependency. Summarize fixed-endpoint P08 contrast fits."""
from pathlib import Path
from collections import Counter
import hashlib
import json
import sys
import numpy as np

SEEDS = (7661,7662,7663)
ARMS = ('ref','null','delta','joint')
VIEWS = ('recorded','lag20')
PAIRS = (('null','ref'),('delta','ref'),('joint','ref'),('joint','delta'),('joint','null'))
PRIMARY = ('null_abs_N','informative_regret_N','informative_right','informative_ties')


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as fd:
        for part in iter(lambda:fd.read(2**20),b''):
            h.update(part)
    return h.hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def check(ok,why):
    if not ok:
        raise ValueError(why)


def aggregate(values,parents,groups):
    by = {}
    for p in np.unique(parents):
        take = parents==p
        by[int(p)] = float(np.mean([values[take & (groups==g)].mean() for g in np.unique(groups[take])]))
    return dict(n=len(values),groups=len(set(groups)),parents=len(by),
                pair_mean=float(values.mean()) if len(values) else None,
                group_then_parent_mean=float(np.mean(list(by.values()))) if by else None,
                by_parent=by)


def score(values,truth,impulse,ids,groups,zero,informative):
    check(values.shape==(len(truth),5) and np.isfinite(values).all(),'pair outputs')
    diff = values[:,0].astype(float)
    tie = np.abs(diff)<=1.e-4
    sign = np.where(tie,0.,np.sign(diff))
    regret = np.where(tie,.5*abs(truth),np.maximum(0.,-truth*sign))
    def stat(v,m):
        return aggregate(v[m],ids[m],groups[m])
    return dict(null_abs_N=stat(np.abs(diff),zero),null_ge_1N=stat(abs(diff)>=1.,zero),
                informative_regret_N=stat(regret,informative),
                informative_MAE_N=stat(abs(diff-truth),informative),
                informative_impulse_MAE_Ns=stat(abs(values[:,1]-impulse),informative),
                informative_right=stat(sign*truth>0.,informative),informative_ties=stat(tie,informative),
                always_tie_regret_N=stat(.5*abs(truth),informative),
                all_pair_regret_N=aggregate(regret,ids,groups))


def endpoint(folder,task,source,arm,seed):
    check(sha(folder/'result.json')==task['result'],'queue result digest')
    r = read(folder/'result.json')
    cfg = r['config']
    check(r['source']==cfg['source']==source and r['id']==folder.name and r['ok'] and not r['blocked']
          and r['roundtrip'] and r['optimizer_steps']==cfg['steps']==2048 and cfg['batch']==1536
          and r['arm']==cfg['arm']==arm and r['seed']==cfg['seed']==seed and r['physical']==r['positions']==0
          and cfg['initial']!=r['weight_digest'] and r['files']['weights.pt']==r['checkpoint'],'training receipt')
    for file in ('pairs.npz','pairs.json','predictions.npz','start.json'):
        check(r['files'][file]==sha(folder/file),'digest '+file)
    check(read(folder/'start.json')==cfg,'changed training assignment')
    with np.load(folder/'pairs.npz',allow_pickle=False) as p, np.load(folder/'predictions.npz',allow_pickle=False) as labels:
        i,j = p['test_rows'].T
        parent,group = p['test_parent'],p['test_group']
        check(np.all(labels['split'][i]==2) and np.all(labels['split'][j]==2) and
              all(np.array_equal(labels['parent'][idx],parent) and np.array_equal(labels['group'][idx],group)
                  for idx in (i,j)),'holdout mismatch')
        truth = labels['pre_peak'][i]-labels['pre_peak'][j]
        impulse = labels['pre_impulse'][i]-labels['pre_impulse'][j]
        null = p['test_verified_null']
        early = p['test_early_informative']
        check(np.all(truth[null]==0.) and np.all(impulse[null]==0.) and
              np.array_equal(early,p['test_early_change'] & (abs(truth)>=1.)),'reconstructed labels')
        check(len(i)==2316 and int(null.sum())==1824 and int(early.sum())==78,'frozen split counts')
        fp = hashlib.sha256()
        for x in (i,j,parent,group,null,early,truth,impulse):
            fp.update(x.tobytes())
        stamp = fp.hexdigest()
        metrics = {v:score(p['test_'+v],truth,impulse,parent,group,null,early) for v in VIEWS}
    binding = {k:cfg[k] for k in ('initial','corpus','predecessor','schedule','delay_samples','strata',
                                  'packets','batch','steps','code')}
    matched = hashlib.sha256(json.dumps(binding,sort_keys=True).encode()).hexdigest()
    return dict(seed=seed,arm=arm,checkpoint=r['checkpoint'],data=stamp,budget=matched,
                repeated_windows=cfg['samples'],metrics=metrics,forecast=r['test']['peak_mae_N'],
                peak_MiB=r['final']['reserved'],updates=r['optimizer_steps'])


def contrasts(records):
    results = {}
    for u,v in PAIRS:
        comparison = {}
        for view in VIEWS:
            summary = {}
            for metric in PRIMARY:
                by_seed = {}
                for s in SEEDS:
                    a,b = (records[(s,k)]['metrics'][view][metric]['by_parent'] for k in (u,v))
                    check(set(a)==set(b) and len(a),'unmatched parent')
                    by_seed[s] = {p:a[p]-b[p] for p in a}
                parents = sorted(by_seed[SEEDS[0]])
                delta = np.array([[by_seed[s][p] for p in parents] for s in SEEDS])
                summary[metric] = dict(mean=float(delta.mean()),
                    by_seed={s:float(x) for s,x in zip(SEEDS,delta.mean(1))},
                    by_parent={p:float(x) for p,x in zip(parents,delta.mean(0))})
            comparison[view] = summary
        results[u+'_minus_'+v] = comparison
    return results


def report(work):
    folder = work/'P08-contrast'
    state = read(folder/'status.json')
    check(state['registry']==sha(folder/'plan.json') and len(state['tasks'])==12,'registration')
    jobs = state['tasks']
    current,errors,records = {},{},{}
    for seed in SEEDS:
        for arm in ARMS:
            job = f'P04-dev-P8-contrast-{arm}-{seed}'
            task = jobs[job]
            d = work/job
            if task['stage']=='done':
                try:
                    records[(seed,arm)] = endpoint(d,task,state['source'],arm,seed)
                except (OSError,ValueError,TypeError,KeyError) as e:
                    errors[job] = str(e)
            elif task['stage'] in ('failed','blocked'):
                errors[job] = task.get('error',task.get('reason',task['stage']))
            elif (d/'live.json').is_file():
                q = read(d/'live.json')
                current[job] = {k:q.get(k) for k in ('phase','step','reserved','allocated','samples_s','at')}
    check(len(set(x['data'] for x in records.values()))<=1,'test pairing or labels changed')
    for s in SEEDS:
        check(len({v['budget'] for (i,u),v in records.items() if i==s})<=1,'seed assignment mismatch')
    return dict(source=state['source'],at=state.get('at'),stages=Counter(r['stage'] for r in jobs.values()),
        matched_complete=len(records),interim=current,errors=errors,
        completed_updates=sum(r['updates'] for r in records.values()),
        repeated_windows=sum(r['repeated_windows'] for r in records.values()),endpoints=list(records.values()),
        contrasts=contrasts(records) if len(records)==12 else None,
        interpretation='Fixed final weights. Six previously used J6 test parents. Informative 78 pairs in four parents. '
            'Within each parent average pairs within group then groups equally. Compare by matched seed and parent. '
            'Lower null discrepancy and regret are preferable. No closed loop. No new physical data. '
            'Joint minus delta includes both the gate and null regularizer. No inference beyond development.')


if __name__=='__main__':
    print(json.dumps(report(Path(sys.argv[1]) if len(sys.argv)>1 else Path.cwd()/'work/p04'),allow_nan=False))
