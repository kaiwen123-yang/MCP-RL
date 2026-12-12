"""P1 frozen difficult windows and counterfactual pair-sum veto counts.
This module does not enter the training or physical controller path.
The caller provides loaded networks and an independent output directory.
"""
from collections import Counter,defaultdict
import csv,hashlib,json
from pathlib import Path
import numpy as np
import torch
from force_data import load_branch, native, read, require, save, sha, table
from medium_eval import FIRST, BATCH, RULES, common

ROOT=Path('/root/autodl-tmp')
P1=ROOT/'MCP-RL-p04-e6b0bda33554/work/p04/P1'
FROZEN=ROOT/'MCP-RL-p04-5216d819b086/work/p04/P04-dev-force-negative-r1'
PIN='d56e40d2cd8be16ecee7dd1bff9f3925444e9336c43c69a175677547bd42ce1f'
PROBES={'hard_negative':96,'hard_positive':106,'pre_release':128,'touch_plus_40ms':84}

def csv_read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def window_id(r):
    return (r['parent'],r['branch'],r['probe'],r['pair'],int(r['ordinal']),int(r['k']))

def roster(frozen):
    require(sha(frozen/'summary.json')==PIN,'frozen P1 summary changed')
    q=read(frozen/'summary.json')
    require(q['ok'] and q['status']=={'scored':64},'P1 source not complete')
    for name in ('branches.csv','windows.csv','gate.csv','predictions.csv'):
        require(q['artifacts'][name]==sha(frozen/name),'P1 table signature '+name)
    branches={(a['parent'],a['branch']):a for a in csv_read(frozen/'branches.csv')}
    labels=defaultdict(list);keys=set();counts=Counter()
    for a in csv_read(frozen/'windows.csv'):
        if a['status']!='observed':continue
        i=window_id(a);require(i[:2] in branches and i not in keys,'P1 probe identity')
        require(i[-1]>=FIRST+20 and a['label'] in ('False','True'),'probe outside common history')
        a.update(k=i[-1],ordinal=i[-2],label=a['label']=='True',threshold_N=float(a['threshold_N']))
        labels[i[:2]].append(a);keys.add(i);counts[a['probe']]+=1
    require(counts==Counter(PROBES) and len(branches)==len(labels)==64,'frozen probe loss')
    return branches,labels,q['artifacts']

def validate_labels(probes,m,z,raw):
    rows=[]
    for r in probes:
        pair=list(map(int,r['pair'].split('+')));k=r['k'];th=r['threshold_N']
        require(k<m['n'] and th==m['threshold'],'window clock')
        v=raw[10*k-201:10*k,pair]
        require(v.shape==(201,2) and hashlib.sha256(v.tobytes()).hexdigest()==r['window_sha'],'raw bytes changed')
        actual=bool(v.min()>=th)
        require(actual==r['label']==bool(z['sustained'][k,pair].all()),'window label mismatch')
        if r['probe'].startswith('hard_'):
            require((v[-1]>=th).all() and (z['y'][k,pair]>=th).all(),'challenge lacks instantaneous support')
        rows.append(dict(**r,first_raw=10*k-201,stop_exclusive=10*k,observed_terminal_tick=k,
            raw_pair_min_N=v.min(),duration_ms=40.,observed_low_samples=int((v.min(1)<th).sum()),
            first_prediction_tick=k-20,last_prediction_tick=k,latest_sensor_tick=k-1))
    return rows

def gate_inputs(m,doc,gate,meas):
    n=m['n'];b=m['release'];origin=doc['window'][0];ticks=np.arange(n)
    require(gate.shape==(n,16) and np.array_equal(np.rint(gate[:,0]*500),origin+ticks),'gate timing')
    legs=gate[:,1:3].astype(int);checks=gate[:,6:].astype(bool)
    limit=.65*m['threshold']/.1
    require(np.allclose(meas[ticks[:,None],legs].sum(1),gate[:,3],atol=1.e-6,rtol=0.) and
            np.array_equal(checks[:,3],gate[:,3]>=limit),'native force alignment')
    base=(ticks>=b)&checks[:,[0,1,2,4,5,6,7,8,9]].all(1)
    native_gate=base&checks[:,3]
    observed={round(e['time_s']*500)-origin:e for e in doc['contacts'] if e['kind']=='liftoff_committed'
              and doc['window'][1]<=round(e['time_s']*500)<n+origin}
    require(np.array_equal(np.flatnonzero(native_gate),sorted(observed)) and not base[:FIRST].any(),'gate coverage')
    return legs,limit,base,native_gate,observed

def iter_sources(p1=P1,frozen=FROZEN):
    index,labels,_=roster(frozen)
    for i in range(8):
        folder=Path(p1)/f'parent-{i:02d}';state=read(folder/'result.json')
        par=read(folder/'parent.json');digest=sha(folder/'parent.json');receipt=sha(folder/'result.json')
        require(state['status']=='complete' and len(state['rows'])==8,'P1 parent incomplete')
        for name,src in state['rows'].items():
            key=(f'P1-{i:02d}',name);ref=index.pop(key);path=folder/name
            require(ref['parent_result_sha']==receipt and ref['status']=='scored','parent identity')
            m,z=load_branch(path,par,digest,src,'stress');m['parent']=key[0]
            require((m['clock'],m['trajectory'],m['result'],m['n'],m['release'])==
                    (ref['clock_sha'],ref['trajectory_sha'],ref['result_sha'],int(ref['n']),int(ref['release'])),'P1 signal provenance')
            probes=labels[key]
            with np.load(path/'signals.npz',allow_pickle=False) as f:
                truth=validate_labels(probes,m,z,f['raw_fz'])
                gate=gate_inputs(m,read(path/'result.json'),f['gate'][:m['n']],f['measured'][:m['n']])
            query=gate[2].copy()
            for r in truth:query[r['k']-20:r['k']+1]=True
            yield m,z,truth,gate,np.flatnonzero(query)
    require(not index,'missing P1 source')

@torch.inference_mode()
def infer(net,method,z,ticks,history,device):
    require(len(ticks) and ticks[0]>=FIRST and ticks[-1]<len(z['x']) and np.all(np.diff(ticks)>0),'invalid sparse clocks')
    if net is None:
        require(method in common.BASES,'unknown reference')
        return common.ref_prediction(z,method)[:,:,:3]
    require(not net.training and history in (9,33,65),'frozen network and known history required')
    out=np.full((len(z['x']),4,3),np.nan,dtype=np.float32)
    dev=torch.device(device);step=np.arange(-history,0)
    with torch.autocast(device_type=dev.type,enabled=False):
        for i in range(0,len(ticks),BATCH):
            k=ticks[i:i+BATCH];x=torch.as_tensor(z['x'][k[:,None]+step],device=dev,dtype=torch.float32)
            pd=torch.as_tensor(z['pd'][k],device=dev,dtype=torch.float32)
            q,_=net(x,pd)
            require(q.dtype==torch.float32 and q.shape==(len(k),4,3),'wrong P1 output')
            out[k]=q.cpu().numpy()
    require(np.isfinite(out[ticks]).all() and np.all(np.diff(out[ticks],axis=2)>=0),'invalid P1 readout')
    return out

def confusion(rows):
    counts=Counter(r['outcome'] for r in rows);by=defaultdict(Counter)
    for r in rows:by[r['parent']][r['outcome']]+=1
    def macro(bad,ok):
        vals=[a[bad]/(a[bad]+a[ok]) for a in by.values() if a[bad]+a[ok]]
        return dict(parents=len(vals),mean=float(np.mean(vals)) if vals else None)
    return dict(n=len(rows),parents=len(by),unique_force_windows=len({r['window_sha'] for r in rows}),
        **{k:counts[k] for k in ('tp','fp','tn','fn')},fpr=macro('fp','tn'),fnr=macro('fn','tp'))

def score_p1(nets,device='cpu',p1=P1,frozen=FROZEN):
    """nets maps an output tag to (loaded net or None, method, seed, history)."""
    predictions=[];checks=[];truths=[];branches=[];by=defaultdict(list);gate_by=defaultdict(list)
    for m,z,truth,gate,ticks in iter_sources(p1,frozen):
        truths.extend(truth)
        legs,limit,base,allowed,original=gate;inds=np.flatnonzero(base)
        branches.append(dict(parent=m['parent'],branch=m['branch'],trajectory=m['trajectory'],clock=m['clock'],
            n=m['n'],query_ticks=len(ticks),first_tick=int(ticks[0]),n_windows=len(truth),n_candidates=int(base.sum())))
        for tag,(net,method,seed,history) in nets.items():
            q=infer(net,method,z,ticks,history,device)
            for rule,col in RULES.items():
                if net is None and rule!='median':continue
                y=q[:,:,col];key=tag+'/'+rule
                for r in truth:
                    k=r['k'];pair=[int(i) for i in r['pair'].split('+')]
                    score=y[k-20:k+1,pair]
                    require(score.shape==(21,2) and np.isfinite(score).all(),'prediction window incomplete')
                    passed=bool((score>=r['threshold_N']).all())
                    rec=dict(run=tag,method=method,seed=seed,rule=rule,parent=r['parent'],branch=r['branch'],probe=r['probe'],
                        ordinal=r['ordinal'],pair=r['pair'],k=k,label=r['label'],window_sha=r['window_sha'],
                        pred_min_N=score.min(),predicted=passed,outcome=('t' if r['label']==passed else 'f')+('p' if passed else 'n'))
                    predictions.append(rec);by[key].append(rec)
                force=y[inds[:,None],legs[inds]].sum(1)
                require(np.isfinite(force).all(),'gate data absent')
                veto=(force<limit)&allowed[inds];relax=(force>=limit)&~allowed[inds]
                diff=inds[veto|relax]
                rec=dict(run=tag,method=method,seed=seed,rule=rule,parent=m['parent'],branch=m['branch'],
                    candidates=len(inds),recorded=int(allowed.sum()),rejected_by_pair_sum=int((base&~allowed).sum()),
                    would_veto=int(veto.sum()),would_allow=int(relax.sum()),
                    veto_unbound=sum(original[k]['commit_id'] is None for k in inds[veto]),
                    first_disagreement_ms=None if not len(diff) else 2*int(diff[0]-m['release']))
                checks.append(rec);gate_by[key].append(rec)
    require(len(truths)==sum(PROBES.values()) and len(branches)==64,'challenge coverage')
    results={}
    for key,rows in by.items():
        probes={kind:confusion([q for q in rows if q['probe']==kind]) for kind in PROBES}
        require(all(probes[k]['n']==n for k,n in PROBES.items()),'probe denominator')
        g=gate_by[key]
        values={k:sum(r[k] for r in g) for k in ('candidates','recorded','rejected_by_pair_sum','would_allow','would_veto','veto_unbound')}
        require(len(g)==64 and values['candidates']==values['recorded']==549,'P1 native gate drift')
        results[key]=dict(probes=probes,gate=dict(branches=len(g),**values))
    out=dict(first_tick=FIRST,batch_limit=BATCH,probe_counts=PROBES,negative_source=PIN,branches=64,
        native_gate_candidates=549,negative_pair_sum_opportunities=0,results=results,
        true_clock='raw[10*k-201:10*k] from the registered 5 kHz source, rechecked before prediction.',
        decision_clock='21 successive model estimates, first at k-20. Earliest endpoint k=85.',
        interpretation='Selected challenge cases and shadow vetoes. No closed-loop trajectory, no population-risk estimate.',
        updates=0,new_physics=0,closed_loop=False,precision='float32')
    return json.loads(json.dumps(out,default=native,allow_nan=False)),dict(truth=truths,predictions=predictions,gate=checks,branches=branches)

def evaluate_p1(dest,net,method,seed,device='cpu',history=65):
    """An independent P1 result. dest is separate from the training directory."""
    dest=Path(dest)
    require(dest.is_dir() and not (dest/'summary.json').exists(),'fresh P1 output required')
    out,records=score_p1({method:(net,method,seed,history)},device)
    out.update(method=method,seed=seed,history=history,scorer_sha=sha(__file__),artifacts={})
    for name,rows in records.items():
        path=dest/(name+'.csv');table(path,rows);out['artifacts'][path.name]=sha(path)
    save(dest/'summary.json',out)
    return out
