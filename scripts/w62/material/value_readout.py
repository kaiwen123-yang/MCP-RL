"""Readouts of real F terminal payments and original E event returns in their own units."""
import gzip
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from w62.material.value_observations import ROOT,STORE,SPEC,sha_file
from w62.learning.actions import active_fields,mode_prior
from w62.learning.policy import heads,SPEC as E_SPEC


def nested_weights(names,identities,tids):
    """Equal conditions, equal distinct physical paths, then equal replicas and landmarks."""
    tids=np.asarray(tids)
    result=np.zeros(len(tids))
    selected=sorted(set(map(int,tids)))
    conditions=sorted({names[t] for t in selected})
    for condition in conditions:
        ids=[t for t in selected if names[t]==condition]
        traces=sorted({identities[t] for t in ids})
        for trace in traces:
            duplicate=[t for t in ids if identities[t]==trace]
            for t in duplicate:
                chosen=tids==t
                result[chosen]=1./(len(conditions)*len(traces)*len(duplicate)*sum(chosen))
    return result


def kernels(train,test,weight):
    mean=weight@train
    std=np.sqrt(weight@((train-mean)**2))
    active=std>1.e-8
    a=(train[:,active]-mean[active])/std[active]
    b=(test[:,active]-mean[active])/std[active]
    def kernel(x):
        gram=x@a.T/a.shape[1]
        d=np.maximum(np.mean(x*x,axis=1)[:,None]+np.mean(a*a,axis=1)[None,:]-2*gram,0.)
        return .5*gram+.5*np.exp(-.5*d)
    return kernel(a),kernel(b)


def fit_dual(K,y,w):
    mean=w@y
    base=K@w
    Kc=K-base[:,None]-base[None,:]+w@base
    sw=np.sqrt(w)
    alpha=np.linalg.solve(sw[:,None]*Kc*sw[None,:]+.1*np.eye(len(w)),sw[:,None]*(y-mean))
    return mean,base,sw[:,None]*alpha


def apply_dual(L,w,mean,base,dual):
    centered=L-(L@w)[:,None]-base[None,:]+w@base
    return mean+centered@dual


def readout(K,L,y,w):
    return apply_dual(L,w,*fit_dual(K,y,w))


def stats(z,y,weight):
    wt=weight/weight.sum()
    err=z-y
    return dict(rows=len(y),mean_prediction=float(wt@z),mean_realized=float(wt@y),
                signed_bias=float(wt@err),MAE=float(wt@np.abs(err)),RMSE=float(np.sqrt(wt@(err*err))))


def shuttle():
    d=np.load(STORE/'landmark-rows.npz')
    metadata=json.loads((STORE/'landmark-sources.json').read_text())
    eps=metadata['episodes'];idx=d['trial'].astype(int)
    train=np.array([eps[t]['split']=='train' for t in idx])
    test=np.flatnonzero(~train)
    y=d['target'];cases=[x['condition'] for x in eps];ids=[x['physical_trace_sha256'] for x in eps]
    if set(np.asarray(ids)[idx[train]]) & set(np.asarray(ids)[idx[test]]):
        raise ValueError("A physical trajectory crosses the terminal-value split")
    weights=nested_weights(cases,ids,idx[train]);wtest=nested_weights(cases,ids,idx[test])
    base,kt=kernels(d['state'][train],d['state'][test],weights)
    forecasts={'training_mean':np.tile(weights@y[train],(len(test),1)),
               'causal_state_action':readout(base,kt,y[train],weights)}
    for key,model in [('random','causal_plus_random_response'),('response','causal_plus_frozen_A2')]:
        ka,la=kernels(d[key][train],d[key][test],weights)
        forecasts[model]=readout(.5*(base+ka),.5*(kt+la),y[train],weights)
    # Freeze the actual fitted response/readout before the additional signed-F check.
    coefficients=dict(w=weights,train_state=d['state'][train],train_response=d['response'][train],train_random=d['random'][train],
                      y_mean=weights@y[train],training_physical_ids=np.asarray(ids)[idx[train]])
    for tag,block in [('causal','state'),('response','response'),('random','random')]:
        bk=base
        if block!='state':
            ext,_=kernels(d[block][train],d[block][test],weights);bk=.5*(base+ext)
        _,offset,dual=fit_dual(bk,y[train],weights)
        coefficients['offset_'+tag]=offset;coefficients['dual_'+tag]=dual
    np.savez_compressed(STORE/'frozen-kernel-readout.npz',**coefficients)
    draws=[];scores={};unique_test=len(set(np.asarray(ids)[idx[test]]))
    ctest=np.asarray(cases)[idx[test]]
    for name,z in forecasts.items():
        pred=z[:,0];prob=np.clip(z[:,1],0,1)
        def score(sel):
            w=wtest[sel];w=w/w.sum()
            return dict(terminal_return=stats(pred[sel],y[test[sel],0],w),
                success_Brier=float(w@((prob[sel]-y[test[sel],1])**2)),
                success_rate=float(w@y[test[sel],1]),predicted_success_mean=float(w@prob[sel]))
        scores[name]=dict(all=score(np.ones(len(test),bool)),
                          by_material_entry={key:score(ctest==key) for key in sorted(set(ctest))},
                          by_query_seconds={str(lm):score(d['landmark'][test]==lm) for lm in SPEC['landmark_seconds_after_support']})
    for i,k in enumerate(test):
        episode=eps[idx[k]]
        draws.append(dict(id=episode['id'],case=episode['condition'],specimen=episode['specimen'],
                      physics=episode['physical_trace_sha256'],query_time_s=int(d['landmark'][k]),weight=float(wtest[i]),
                      true_terminal_return=float(y[k,0]),task_success=bool(y[k,1]),
                      predictions={name:dict(terminal_return=float(z[i,0]),success_probability=float(np.clip(z[i,1],0,1)))
                                   for name,z in forecasts.items()}))
    # The full terminal score compares different realized behavior paths; no cloned-state ranking is implied.
    rankings={}
    for case in sorted(set(ctest)):
        for lm in SPEC['landmark_seconds_after_support']:
            items=[q for q in draws if q['case']==case and q['query_time_s']==lm]
            # Repeated physical paths with different case labels or public method IDs form one choice; average their estimates.
            paths=sorted({p['physics'] for p in items})
            truth=np.array([next(q['true_terminal_return'] for q in items if q['physics']==p) for p in paths])
            for method in forecasts:
                predicted=np.array([np.mean([q['predictions'][method]['terminal_return'] for q in items if q['physics']==p]) for p in paths])
                chosen=np.isclose(predicted,predicted.max(),atol=1e-10,rtol=0)
                concordant=ties=pairs=0
                for i in range(len(paths)):
                    for j in range(i):
                        if abs(truth[i]-truth[j])<1e-8:continue
                        pairs+=1
                        pd=predicted[i]-predicted[j]
                        if abs(pd)<1e-8:ties+=1
                        elif (pd>0)==(truth[i]>truth[j]):concordant+=1
                rankings[f'{case}/{lm}/{method}']=dict(distinct_physical_choices=len(paths),
                    predicted_winner_ties=int(chosen.sum()),observed_regret=float(truth.max()-truth[chosen].mean()),
                    non_tied_truth_pairs=pairs,concordant_pairs=concordant,prediction_ties=ties)
    fold={}
    for tag in ("train","test"):
        selected=[e for e in eps if e["split"]==tag]
        unique={e["physical_trace_sha256"]:e for e in selected}
        counts={}
        for row in unique.values():counts[row["terminal_kind"]]=counts.get(row["terminal_kind"],0)+1
        fold[tag]=dict(recorded_episodes=len(selected),distinct_physical_episodes=len(unique),
            outcome_by_distinct_physics=counts,material_instances=sorted({str(e["specimen"]) for e in selected}),
            case_counts={c:len({e["physical_trace_sha256"] for e in selected if e["condition"]==c}) for c in ("A","B")},
            completed_full_windows=sum(e['completed_full_window'] for e in unique.values()))
    return dict(target="Undiscounted terminal payment minus F physical objective of the 16s shuttle. Existing calibration penalty is outside this physical readout.",
        source_manifest_sha256=sha_file(ROOT/'experiments/terrain_memory/w62/material/value-role-sources.json'),
        extracted_row_sha256=sha_file(STORE/'landmark-rows.npz'),folds=fold,heldout_unique_physical_episodes=unique_test,
        landmark_requested=metadata['physical_landmarks_requested'],landmark_observed=metadata['physical_landmarks_observed'],
        known_strip_mask_disagreements=sum(e['strip_mask_disagreements'] for e in eps),
        scores=scores,observed_behavior_rankings=rankings,test_predictions=draws,
        design='Readouts include the entire causal input of A2 in the state/control comparator. The two augmentations use the same feature dimensions, normalizers, ridge, kernels, data and weights. Trial families are known controller settings. Calibration units are distinct whole paths nested in A/B, with only two independent held-out material/entry combinations.')
    

def true_targets(rows):
    returns=np.full(len(rows),np.nan)
    closing=[];start=0
    for i,r in enumerate(rows):
        if i+1<len(rows) and not r['terminated'] and not r['truncated']:continue
        terminal=bool(r['terminated']) and r['end_kind'] in ('success','physical_failure')
        if terminal:
            future=0.
            for j in range(i,start-1,-1):
                z=rows[j];future=z['reward']+E_SPEC['discount_per_0_5s']**(z['dt_s']/.5)*future
                returns[j]=future
        closing.append(dict(first_event=start,last_event=i,kind=r['end_kind'],true_terminal=terminal,
            observed_undiscounted_reward=sum(v['reward'] for v in rows[start:i+1]),end_s=r['end_s']))
        start=i+1
    return returns,closing


def route():
    prefixes=sorted((STORE/'route-events').glob('*/source.json'))
    if len(prefixes)!=8:raise ValueError('Eight closed native E ledgers are required')
    data=[];snap=Path('/root/autodl-tmp/MCP-RL-w62-learning/work/w62/snapshots/93c793039076/work/w62/learning/w62-e-b0-execution-v1')
    for path in prefixes:
        source=json.loads(path.read_text())
        with gzip.open(path.parent/'events.jsonl.gz','rb') as fh:binary=fh.read()
        if hashlib.sha256(binary).hexdigest()!=source['member_sha256']:raise ValueError(source['trial'])
        records=[json.loads(l) for l in binary.splitlines()]
        rt,closing=true_targets(records)
        total=float(sum(r['reward'] for r in records))
        if abs(total-source['return_credit'])>1e-8:raise ValueError('Actor and native reward streams differ')
        data.append(dict(source=source,rows=records,returns=rt,closing=closing))
    seeds=SPEC.get('value_seeds',[6201,6202,6203]);models={}
    for s in seeds:
        p=snap/f"e-fisher-s{s}/policy-001.pt"
        ck=torch.load(p,map_location='cpu',weights_only=True);_,value=heads(s,active_fields(),mode_prior())
        value.load_state_dict(ck['critic']);value.eval()
        models[str(s)]=(value,dict(checkpoint_sha256=sha_file(p),critic_sha256=ck['critic_sha'],used=ck['used'],
                                   source_actor='stochastic E-Fisher version zero exploratory policy, A/B cases'))
    flat=[];targets=[];obs=[];ids=[];splits=[];existing=[]
    trial_summary=[]
    for n,e in enumerate(data):
        s=e['source'];y=e['returns'];q=e['rows'];mask=np.isfinite(y)
        entry=dict(**s,event_rows=len(q),observed_terminal_target_rows=int(mask.sum()),first_event_s=q[0]['start_s'],
                   terminal_segments=e['closing'],all_observed_event_credits=float(sum(r['reward'] for r in q)))
        if mask.any():
            zz=np.array([r['value'] for r in q]);entry['recorded_critic']=stats(zz[mask],y[mask],np.ones(mask.sum()))
        trial_summary.append(entry)
        if s['stage']!='E60':continue
        for j in np.flatnonzero(mask):
            row=q[j];existing.append(row['value']);obs.append(row['obs']);ids.append(n);splits.append(s['case'])
            flat.append(np.r_[np.asarray(row['obs']),np.eye(3)[row['mode']],row['issued_action']])
            targets.append(y[j])
    x=np.asarray(flat);y=np.asarray(targets);oid=np.asarray(ids);splits=np.asarray(splits);test=np.flatnonzero(splits=='B');train=splits=='A'
    names=[z['source']['case'] for z in data]
    physical_ids=[e['source']['trial'] for e in data]
    weights=nested_weights(names,physical_ids,oid[train]);tw=nested_weights(names,physical_ids,oid[test])
    a,b=kernels(x[train],x[test],weights)
    pred=readout(a,b,y[train,None],weights)[:,0]
    state=np.asarray(obs)
    ca,cb=kernels(state[train],state[test],weights)
    state_value=readout(ca,cb,y[train,None],weights)[:,0]
    baselines=dict(recorded_matched_zero_actor_or_fixed_critic=np.asarray(existing)[test],train_weighted_mean=np.full(len(test),weights@y[train]),
                   causal_observation_readout=state_value,causal_state_and_committed_action_readout=pred)
    with torch.no_grad():
        tobs=torch.tensor(np.asarray(obs)[test],dtype=torch.float32)
        for s,(model,_) in models.items():baselines['transferred_E_Fisher_'+s]=model(tobs).numpy()
    scores={name:stats(z,y[test],tw) for name,z in baselines.items()}
    phases={}
    for casehead in sorted(set(oid[test])):
        sel=oid[test]==casehead
        phases[data[casehead]['source']['head']]={name:stats(z[sel],y[test][sel],tw[sel]) for name,z in baselines.items()}
    evaluated={}
    for n in sorted(set(oid[test])):
        sel=oid[test]==n
        source=data[n]["source"]
        evaluated[source["trial"]]=dict(observation_sha256=hashlib.sha256(np.ascontiguousarray(np.asarray(obs)[test][sel],dtype=np.float32).tobytes()).hexdigest(),
            source_event_ids=[r["event_id"] for r,valid in zip(data[n]["rows"],np.isfinite(data[n]["returns"])) if valid],
            measured_G=y[test][sel].tolist(),predicted={k:v[sel].tolist() for k,v in baselines.items()})
    (STORE/"route-calibration-rows.json").write_text(json.dumps(evaluated,separators=(",",":"))+"\n")
    shared={}
    for c in ('A','B'):
        for head in ('zero-actor-s6201','fixed-b0-s6201'):
            e30,e60=(next(ep for ep in data if (ep['source']['case'],ep['source']['head'],ep['source']['stage'])==(c,head,st)) for st in ('E30','E60'))
            pairs=zip(e30['rows'],e60['rows']);n=0
            for u,v in pairs:
                if not (u['start_s']==v['start_s'] and u['mode']==v['mode'] and np.array_equal(u['obs'],v['obs']) and np.array_equal(u['issued_action'],v['issued_action'])):break
                n+=1
            shared[c+'/'+head]=dict(starts_equal_prefix_events=n,E30_rows=len(e30['rows']),E60_rows=len(e60['rows']))
    return dict(target="Original W62 E realized event return with discount 0.99 per 0.5s. A stage pass, partial reward or a horizon cut is not a zero terminal bootstrap.",
                incoming_physics="Previously completed A/B E30 and E60 per zero/fixed control. A2 is evaluated on the separate shuttle score. E policy critic calibration here uses recorded E observations and original E rewards.",
                trials=trial_summary,matched_E30_E60_prefix=shared,E60_fit_A_event_rows=int(train.sum()),
                E60_test_B_event_rows=len(test),E60_test_policy_trajectories=len(set(oid[test])),
                score_on_B60=scores,by_frozen_policy_on_B=phases,transferred_critic_identity={s:meta for s,(_,meta) in models.items()},
                transfer_scope="The trained E-Fisher critics already consumed original A/B on-policy events. They predict returns of a different deterministic frozen action law in this sample; scores measure transfer on these observed routes and are not an independent on-policy critic success.",
                observed_true_physical_failure_terminals=sum(c['kind']=='physical_failure' for d in data for c in d['closing']),
                retrieved_bytes=sum(part['downloaded_bytes'] for d in data for part in d['source']['release_parts']))


def main():
    torch.set_num_threads(1);start=time.monotonic()
    result=dict(schema="W62_A2_E_value_role_v1",protocol=SPEC['id'],protocol_sha256=sha_file(ROOT/'experiments/terrain_memory/w62/material/value-role.json'),
                frozen_A2_sha256=SPEC['frozen_a2_sha256'],shuttle=shuttle(),original_E=route(),
                frozen_readout_sha256=sha_file(STORE/'frozen-kernel-readout.npz'),new_robot_physics=0,
                new_E_used=0,new_actor_updates=0,new_formal_F_queries=0,offline_readout_wall_s=time.monotonic()-start)
    result['offline_readout_wall_s']=time.monotonic()-start
    out=ROOT/'results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w62/material/value-role.json'
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    s=result['shuttle'];e=result['original_E']
    print(s['folds']);print({k:(round(v['all']['terminal_return']['RMSE'],5),round(v['all']['terminal_return']['signed_bias'],5),round(v['all']['success_Brier'],5)) for k,v in s['scores'].items()})
    print('original E',e['E60_fit_A_event_rows'],e['E60_test_B_event_rows'],[(k,round(v['RMSE'],5)) for k,v in e['score_on_B60'].items()],e['retrieved_bytes'])


if __name__=="__main__":
    main()

