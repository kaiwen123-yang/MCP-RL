"""Apply a fixed readout to genuine cloned F states and both realized policy continuations."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from w62.joint.campaign import objective
from w62.material.value_observations import (
    ROOT,STORE,FAMILIES,SPEC,sha_file,motion_rows,legal_sole_samples,
    frozen_models,response_features,task_features,CELL)
from w62.material.value_readout import kernels,apply_dual,stats

REG=json.loads((ROOT/"experiments/terrain_memory/w62/material/value-role-paired-F.json").read_text())
FSTORE=Path("/root/autodl-tmp/MCP-RL-w62/work/w62")
HEADS=("causal_state_action","causal_plus_random_response","causal_plus_frozen_A2")


def read(p):return json.loads(p.read_text())


def infer(parameters,x,random_response,measured_response):
    w=parameters["w"]
    _,base=kernels(parameters["train_state"],x,w)
    output={"training_mean":np.tile(parameters["y_mean"],(len(x),1))}
    for name,tag,feature,key in (
            (HEADS[0],"causal",None,None),
            (HEADS[1],"random",random_response,"train_random"),
            (HEADS[2],"response",measured_response,"train_response")):
        query=base
        if feature is not None:
            _,extended=kernels(parameters[key],feature,w)
            query=.5*(base+extended)
        output[name]=apply_dual(query,w,parameters["y_mean"],parameters["offset_"+tag],parameters["dual_"+tag])
    return output


def prefix_key(trace,index):
    now=trace[index]
    h=hashlib.sha256(np.ascontiguousarray(trace[:index]).tobytes())
    # Recording includes first issued control on this row; hash current measured robot state only.
    h.update(np.ascontiguousarray(np.r_[now[1:38],now[62:86],now[98:106]]).tobytes())
    return h.hexdigest()


def branch(group,label,support,models,protocol):
    d=group/label;result=read(d/"result.json");candidate=read(d/"candidate.json")
    actual=objective(result,None)[0]
    if abs(actual-candidate['physical_cost'])>1e-8:raise ValueError(f"Scored action branch disagrees with F: {d}")
    q=motion_rows(d);tr=np.concatenate([support,q]);start=result["query_start_s"]
    support_events=read(group/'support/b0-decisions.json');events=read(d/'b0-decisions.json')
    previous=[r for r in support_events if r["time_s"]<start+1.e-8]
    future=[r for r in events if r['time_s']>=start-1e-8]
    home=np.asarray(read(group/'support/support-result.json')['home'])
    points=[];method={}
    if previous and len(q):
        points.append(('common_prebranch',len(support),float(q[0,0]),previous[-1]))
        method['common_prebranch']='library'
    for tag,at,ev in [('first_issued',future[0]['time_s'],future[0])] if future else []:
        i=int(np.searchsorted(tr[:,0].astype(float),at-1e-6))
        if i<len(tr):
            points.append((tag,i,float(tr[i,0]),ev))
            method[tag]='library' if label=='fixed_B0' else 'hybrid'
    for offset in (4,8,12):
        i=int(np.searchsorted(tr[:,0].astype(float),start+offset-1.e-6))
        if i>=len(tr):continue
        t=float(tr[i,0]);current=[r for r in events if r["time_s"]<=t+1.e-7]
        if current:
            tag=f"observed_{offset}s";points.append((tag,i,t,current[-1]))
            method[tag]='library' if label=='fixed_B0' else 'hybrid'
    points.sort(key=lambda row:row[2])
    wp,net,null,prior=models;material=legal_sole_samples(group/'support',d)
    generated,digest,mismatch=response_features(tr,material,points,prior,wp,net,null)
    target=(np.asarray(protocol["world_key"])+.5)*CELL;rows=[]
    for tag,i,t,ev in points:
        state,feat,rnd=generated[tag]
        task=task_features(tr,i,len(support),home,target,method[tag],int(ev["mode"]),np.asarray(ev["action"]))
        rows.append(dict(tag=tag,clock_s=t,pre_action_measured_physical_prefix=prefix_key(tr,i),
                         causal_input=np.r_[state,task],response=feat,random=rnd,mode=ev["mode"],
                         SI_action=ev["action"],query_time_s=t-start))
    return dict(label=label,rows=rows,true_terminal_return=-actual,complete=bool(result['completed_query_window']),
                task_success=bool(result['success']),reason=result['reason'],route_returned=result['route_returned'],
                matches=result['history']['matches'],regime=result['history']['gap_class'],query_steps=result['query_steps'],
                observation_sha256=digest,strip_disagreements=mismatch,support_signal_sha256=candidate['support_array_digest'],
                query_rng=candidate['query_rng'],source_candidate_sha256=sha_file(d/'candidate.json'),
                query_trajectory_sha256=sha_file(d/'trajectory.npz'),physical_outcome_sha256=sha_file(d/'result.json'))


def evaluate(version,wait):
    torch.set_num_threads(1)
    registered=next(r for r in REG["development_pairs"] if r["source"].endswith("-"+version))
    base=FSTORE/registered["source"]
    folders=[base/"development"/str(REG['seed'])/f"development-{i:02d}" for i in registered["indices"]]
    while not all((p/"outcome.json").is_file() for p in folders):
        if not wait:return
        gate=base/"eligibility.json"
        if gate.exists() and read(gate).get("state")=="blocked":break
        time.sleep(25)
    params_path=STORE/'frozen-kernel-readout.npz'
    if sha_file(params_path)!=REG['frozen_kernel_readout_sha256']:
        raise ValueError("Fork scoring requires the previously frozen readout")
    params=np.load(params_path)
    models=frozen_models();protocol=read(ROOT/"experiments/terrain_memory/w62/motion/history-dev-v1.json")
    records=[];all_rows=[]
    for i,group in enumerate(folders):
        out=group/'outcome.json'
        if not out.exists():
            records.append(dict(index=i,case=registered['cases'][i],regime=registered['gap'][i],status="unrun_after_development_block",
                          branches=[]));continue
        receipt=read(out)
        before=group/'support/support-end.npz'
        rec=dict(index=i,case=registered['cases'][i],regime=registered['gap'][i],specimen=receipt['specimen'],
                status=receipt['status'],physics_runtime=receipt.get('source'),support_steps=receipt.get('support_steps'),
                physical_support_archive_sha256=sha_file(before) if before.exists() else None,
                source_outcome_sha256=sha_file(out),branches=[],paired={})
        records.append(rec)
        for label in registered['branches']:
            if not (group/label/'candidate.json').exists():
                rec['branches'].append(dict(label=label,reason='unavailable_real_query',rows=[]));continue
            b=branch(group,label,motion_rows(group/'support'),models,protocol)
            if b['regime']!=rec['regime']:raise ValueError("Frozen split and actual F scoring disagree")
            for row in b['rows']:all_rows.append(row)
            rec['branches'].append(b)
    if all_rows:
        x=np.stack([r.pop('causal_input') for r in all_rows]);f=np.stack([r.pop('response') for r in all_rows]);n=np.stack([r.pop('random') for r in all_rows])
        scores=infer(params,x,n,f)
        np.savez_compressed(STORE/(version+'-fork-rows.npz'),state=x,response=f,random=n,
            **{name:values for name,values in scores.items()})
        for i,row in enumerate(all_rows):
            row['feature_row']=i
            row['predictions']={k:dict(terminal_return=float(z[i,0]),success_p=float(np.clip(z[i,1],0,1))) for k,z in scores.items()}
    stats_rows=[];by_method={}
    for g in records:
        branches=g['branches']
        if len(branches)!=2 or any('true_terminal_return' not in b for b in branches):continue
        a,b=branches
        if a['support_signal_sha256']!=b['support_signal_sha256'] or a['query_rng']!=b['query_rng']:
            raise ValueError("Branches lack the same support or common random numbers")
        true=[v['true_terminal_return'] for v in branches];diff_true=true[1]-true[0]
        for tag in ('common_prebranch','first_issued'):
            found=[next((row for row in o['rows'] if row['tag']==tag),None) for o in branches]
            if None in found:continue
            aligned=found[0]['pre_action_measured_physical_prefix']==found[1]['pre_action_measured_physical_prefix']
            clock_equal=abs(found[0]['clock_s']-found[1]['clock_s'])<1e-7
            pair=dict(same_measured_pre_action_prefix=aligned,same_clock=clock_equal,branch_order=[a['label'],b['label']],
                  clock_s=[row['clock_s'] for row in found],realized_returns=true,second_minus_first_true_return=diff_true,
                  actual_return_mean=float(np.mean(true)),absolute_realized_future_spread=abs(diff_true),methods={})
            if tag=='common_prebranch' and (not aligned or not clock_equal):
                raise ValueError("Fork common prefix is not aligned")
            for method in found[0]['predictions']:
                pred=[r['predictions'][method]['terminal_return'] for r in found];delta=pred[1]-pred[0]
                tied=abs(delta)<1.e-8;actual_tie=abs(diff_true)<1.e-8
                if tag=='common_prebranch' and abs(delta)>1e-8:raise ValueError("Unpublished branch leaked into common-prefix readout")
                if aligned and clock_equal:
                    direction='realized_tie' if actual_tie else 'prediction_tie' if tied else 'agrees' if delta*diff_true>0 else 'disagrees'
                    regret=float(max(true)-(np.mean(true) if tied else true[int(delta>0)]))
                else:direction='nonaligned_no_direction';regret=None
                pair['methods'][method]=dict(predicted=pred,predicted_difference=delta,
                    prediction_minus_realized_pair_mean=float(np.mean(pred)-np.mean(true)),direction=direction,observed_regret=regret)
            g['paired'][tag]=pair
        for o in branches:
            for row in o['rows']:
                stats_rows.append((row,o['true_terminal_return'],float(o['task_success']),g['index']))
    for tag in ('common_prebranch','first_issued','observed_4s','observed_8s','observed_12s'):
        subset=[r for r in stats_rows if r[0]['tag']==tag]
        if not subset:continue
        groups={r[3] for r in subset}
        w=np.array([1/(len(groups)*sum(v[3]==r[3] for v in subset)) for r in subset])
        truth=np.array([r[1] for r in subset]);succ=np.array([r[2] for r in subset])
        by_method[tag]={}
        for method in subset[0][0]['predictions']:
            pred=[r[0]['predictions'][method] for r in subset]
            by_method[tag][method]=dict(return_calibration=stats(np.array([p['terminal_return'] for p in pred]),truth,w),
                success_Brier=float(w@((np.array([p['success_p'] for p in pred])-succ)**2)))
    for g in records:
        for b in g['branches']:
            if 'rows' in b:b['landmarks']=b.pop('rows')
    result=dict(protocol=REG['id'],F_version=version,frozen_readout_sha256=sha_file(params_path),weights_updated=0,
        source_protocol_sha256=sha_file(ROOT/'experiments/terrain_memory/w62/material/value-role-paired-F.json'),
        registered_pairs=len(folders),evaluated_common_starts=sum('common_prebranch' in r.get('paired',{}) for r in records),
        real_queries_with_scores=sum('true_terminal_return'in b for r in records for b in r['branches']),
        reused_support_steps=sum(r.get('support_steps',0) for r in records),reused_query_steps=sum(b.get('query_steps',0) for r in records for b in r['branches']),
        distinct_material_instances=sorted({r['specimen'] for r in records if 'specimen' in r}),
        matched_priority_outcomes=Counter(b['reason'] for r in records for b in r['branches']),
        results=records,by_landmark_equal_start_calibration=by_method,
        role_scope=REG['inference'],new_physical_steps=0,new_F_queries=0,new_E_used=0)
    p=ROOT/'results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w62/material'/('value-role-fork-'+version+'.json')
    p.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(version,result['evaluated_common_starts'],result['real_queries_with_scores'],dict(result['matched_priority_outcomes']),flush=True)
    for g in records:
        t=g['paired'].get('first_issued',{})
        print(g['index'],t.get('second_minus_first_true_return'),[(k,q['direction'],q['predicted_difference']) for k,q in t.get('methods',{}).items()],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('version',choices=['v3','v4']);p.add_argument('--wait',action='store_true')
    a=p.parse_args();evaluate(a.version,a.wait)

