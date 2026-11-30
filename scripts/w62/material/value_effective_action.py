"""Localize real candidate action divergence after the frozen F value comparison."""
from collections import Counter
import json

import numpy as np
import torch

from w62.material.value_forks import read,REG,FSTORE,ROOT,STORE,infer,prefix_key
from w62.material.value_observations import (
    frozen_models,motion_rows,legal_sole_samples,response_features,task_features,CELL,sha_file)
from w62.material.value_readout import stats


def equal_action(a,b):
    return a["mode"]==b["mode"] and np.array_equal(a["action"],b["action"])


def first_change(records,start):
    events=[[r for r in rs if r['time_s']>=start-1e-8] for rs in records]
    for k in range(min(map(len,events))):
        a,b=[e[k] for e in events]
        if abs(a["time_s"]-b["time_s"])>1e-8:
            return "different_publication_times",k,[a,b]
        if not equal_action(a,b):
            return "different_issued_action",k,[a,b]
    return ("identical_entire_issued_sequence" if len(events[0])==len(events[1]) else "unpaired_publication"),min(map(len,events)),None


def model_pred(models,params,support,stage,query,event,method,clock,home,target):
    q=motion_rows(query)
    tr=np.concatenate([support,q]);idx=int(np.searchsorted(tr[:,0].astype(float),clock-1e-6))
    t=float(tr[idx,0]);wp,network,random,prior=models
    point=[('effective',idx,t,event)]
    f,digest,_=response_features(tr,legal_sole_samples(stage,query),point,prior,wp,network,random)
    state,short,sham=f['effective']
    pred={}
    for family_tag,controller_family in [('deployed_family',method),('same_known_family','library')]:
        task=task_features(tr,idx,len(support),home,target,controller_family,event['mode'],np.asarray(event['action']))
        x=np.r_[state,task]
        all_scores=infer(params,x[None],sham[None],short[None])
        pred[family_tag]={k:float(z[0,0]) for k,z in all_scores.items()}
    return dict(t=t,observed_prefix_sha256=prefix_key(tr,idx),sole_observations_sha256=digest,mode=event['mode'],
                SI_action=event['action'],predictions=pred),short


def sign(dhat,actual):
    if abs(actual)<1e-8:return "realized_tie"
    if abs(dhat)<1e-8:return "prediction_tie"
    return "agrees" if dhat*actual>0 else "disagrees"


def main():
    torch.set_num_threads(1)
    p=ROOT/"experiments/terrain_memory/w62/material/value-role-effective-action.json"
    rule=read(p);root=ROOT/'results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w62/material'
    if sha_file(STORE/'frozen-kernel-readout.npz')!=REG['frozen_kernel_readout_sha256']:
        raise ValueError('Frozen value parameters changed')
    params=np.load(STORE/'frozen-kernel-readout.npz');models=frozen_models()
    protocol=read(ROOT/'experiments/terrain_memory/w62/motion/history-dev-v1.json')
    target=(np.asarray(protocol['world_key'])+.5)*CELL
    reports=[];features=[];calibration={}
    for registration in REG['development_pairs']:
        version=registration['source'].rsplit('-',1)[-1]
        prior=read(root/f'value-role-fork-{version}.json')
        old=np.load(STORE/(version+'-fork-rows.npz'))
        for regime in sorted(set(g['regime'] for g in prior['results'])):
            for kind in ('common_prebranch','first_issued'):
                vals=[]
                for g in prior['results']:
                    if g['regime']!=regime:continue
                    for b in g['branches']:
                        lm=next((r for r in b['landmarks'] if r['tag']==kind),None)
                        if lm:vals.append((g['index'],lm['predictions'],b['true_terminal_return']))
                if vals:
                    unique={v[0] for v in vals};w=np.array([1/(len(unique)*sum(o[0]==v[0] for o in vals)) for v in vals])
                    calibration[f'{version}/{regime}/{kind}']={k:stats(np.array([v[1][k]['terminal_return'] for v in vals]),
                        np.array([v[2] for v in vals]),w) for k in vals[0][1]}
        for group in prior['results']:
            g_dir=FSTORE/registration['source']/'development'/str(REG['seed'])/f"development-{group['index']:02d}"
            labels=registration['branches']
            rec=dict(version=version,index=group['index'],case=group['case'],regime=group['regime'],specimen=group.get('specimen'),
                     branch_labels=labels,support_array_sha256=group['branches'][0].get('support_signal_sha256') if group['branches'] else None)
            reports.append(rec)
            if not all((g_dir/l/'candidate.json').exists() for l in labels):
                rec['localization']='missing_real_query';continue
            br=group['branches'];roots=[g_dir/l for l in labels]
            initial=[next((v for v in b['landmarks'] if v['tag']=='first_issued'),None) for b in br]
            if None not in initial:
                r0,r1=initial
                rec['first_publication']=dict(same_control_mode_and_action=r0['mode']==r1['mode'] and np.array_equal(r0['SI_action'],r1['SI_action']),
                    same_pre_action_measured_physics=(r0['pre_action_measured_physical_prefix']==r1['pre_action_measured_physical_prefix']),
                    frozen_A2_96_outputs_max_abs_difference=float(np.max(np.abs(old['response'][r0['feature_row']]-old['response'][r1['feature_row']]))))
            stage=g_dir/'support';support=motion_rows(stage);home=np.array(read(stage/'support-result.json')['home'])
            start=read(roots[0]/'result.json')['query_start_s']
            terms=[b['true_terminal_return'] for b in br];delta=terms[1]-terms[0]
            rec.update(realized_returns=terms,realized_second_minus_first=delta,terminal_reasons=[b['reason'] for b in br])
            status,k,events=first_change([read(q/'b0-decisions.json') for q in roots],start)
            rec['localization']=status;rec['earlier_matched_query_publications']=k
            if events is None or status!='different_issued_action':
                if events is not None:rec['unaligned_publication_times']=[e['time_s'] for e in events]
                continue
            branches=[];forecasts=[]
            for label,query,e in zip(labels,roots,events):
                family='library' if label=='fixed_B0' else 'hybrid'
                r,short=model_pred(models,params,support,stage,query,e,family,e['time_s'],home,target)
                branches.append(r);forecasts.append(short)
            aligned=branches[0]['observed_prefix_sha256']==branches[1]['observed_prefix_sha256']
            rec.update(effective_actions=branches,common_physical_prefix=aligned,
                frozen_A2_96_outputs_max_abs_difference=float(np.max(np.abs(forecasts[1]-forecasts[0]))),
                output_rows=[len(features),len(features)+1],contrasts={})
            features.extend(forecasts)
            for axis in ('same_known_family','deployed_family'):
                m={}
                for method in branches[0]['predictions'][axis]:
                    pred=[b['predictions'][axis][method] for b in branches]
                    change=pred[1]-pred[0]
                    if not aligned:verdict="nonaligned_physical_prefix";regret=None
                    else:
                        verdict=sign(change,delta)
                        regret=float(max(terms)-(np.mean(terms) if abs(change)<1e-8 else terms[int(change>0)]))
                    m[method]=dict(second_minus_first_return_estimate=change,sign=verdict,regret=regret)
                rec['contrasts'][axis]=m
    np.savez_compressed(STORE/'effective-action-outputs.npz',frozen_model_96=np.asarray(features))
    result=dict(protocol=rule['id'],source_protocol_sha256=sha_file(p),kernel_sha256=REG['frozen_kernel_readout_sha256'],
                comparisons=reports,per_regime_primary_calibration=calibration,
                localization_counts=dict(Counter(g['localization'] for g in reports)),
                scope="Localization is secondary to the registered common-root and first-publication results. Even a first divergent action at a shared physical state is followed by a changing candidate policy; the remaining terminal difference is an observed policy-continuation contrast.",
                new_fit_updates=0,additional_physical_steps=0)
    (root/'value-role-effective-action.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    for g in reports:
        print(g['version'],g['index'],g['localization'],g['earlier_matched_query_publications'],g.get('common_physical_prefix'),
              (g.get('effective_actions') or [{}])[0].get('t'),
              [(k,v['sign']) for k,v in g.get('contrasts',{}).get('same_known_family',{}).items()])


if __name__=="__main__":
    main()

