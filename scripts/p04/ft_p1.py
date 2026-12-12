"""Frozen P1 challenge windows and pair-force vetoes. No new window or gate selection."""
import sys
import csv
import hashlib
from collections import Counter, defaultdict
from p04.ft_frozen import (setup,finish,verify_job,read,sha,save,require,FIRST,np,torch)
from p04 import force_negative as prior
from force_data import load_branch,table,FIRST as OLD
from transformer_eval import RULES as COLUMNS,BATCH

NEGATIVE_SHA='d56e40d2cd8be16ecee7dd1bff9f3925444e9336c43c69a175677547bd42ce1f'
PROBES=dict(hard_negative=96,hard_positive=106,pre_release=128,touch_plus_40ms=84)
RULES=dict(prior.RULES,
    scope='P1 shadow-only snapshots. Use every preselected window from P04-dev-force-negative-r1 unchanged. '
          'Only the 65% pair-force gate is swapped in the shadow trace. No counterfactual trajectory.',
    history='Every FT method uses k>=33. Predictions read x[k-H:k] and pd[k], never a future observation. '
            'The former k=21..32 prefix is excluded and tabulated separately, including all affected probe and '
            'gate candidates. The first complete 21-readout window ends at k=53.',
    comparisons='All windows have the same IDs and 201 native force endpoints as the original ledger. '
                'No ranking by retrospective window error. Hard-negative and hard-positive rates are conditional '
                'challenge diagnostics, not population risks. Only recorded candidate ticks are used for vetoes.',
    computation='FP32 single CPU thread. Sparse batch inference only on complete 21-readout windows and actual '
                'gate candidates. Independent causal histories within each branch. No event timing inferred '
                'from the sparse output. Compare archived baselines on these same windows and rules.')


def read_csv(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def identity(row):
    return (row['parent'],row['branch'],row['probe'],row['pair'],int(row['ordinal']),int(row['k']))


def selected(folder):
    require(sha(folder/'summary.json')==NEGATIVE_SHA,'wrong P1 challenge source')
    record=read(folder/'summary.json')
    require(record['ok'] and record['status']=={'scored':64},'P1 coverage')
    for name in ('branches.csv','windows.csv','gate.csv','predictions.csv'):
        require(sha(folder/name)==record['artifacts'][name],'P1 file changed '+name)
    branches={(v['parent'],v['branch']):v for v in read_csv(folder/'branches.csv')}
    roster=defaultdict(list)
    observed=set()
    counts=Counter()
    for row in read_csv(folder/'windows.csv'):
        if row['status']!='observed':
            continue
        key=identity(row)
        require(key not in observed and key[:2] in branches,'duplicate or unregistered window')
        observed.add(key)
        counts[row['probe']]+=1
        require(row['label'] in ('True','False'),'missing target')
        row.update(k=int(row['k']),ordinal=int(row['ordinal']),threshold_N=float(row['threshold_N']),
                   label=row['label']=='True')
        roster[key[:2]].append(row)
    require(len(branches)==len(roster)==64 and counts==Counter(PROBES),'window counts')
    reference=defaultdict(dict)
    for r in read_csv(folder/'predictions.csv'):
        k=identity(r)
        kind=(r['method'],r['rule'])
        require(k in observed and k not in reference[kind],'archived prediction mismatch')
        reference[kind][k]=r['outcome']
    require(len(reference)==27 and all(set(v)==observed for v in reference.values()),'reference denominator')
    gate_ref={(v['parent'],v['branch']):v for v in read_csv(folder/'gate.csv')
              if v['method']=='pd1' and v['rule']=='median'}
    require(set(gate_ref)==set(branches),'gate coverage')
    return branches,roster,reference,gate_ref


def check_windows(probes,m,z,raw):
    for row in probes:
        k=row['k']
        pair=[int(s) for s in row['pair'].split('+')]
        require(k<m['n'] and k>=OLD+20 and row['threshold_N']==m['threshold'],'probe clock')
        force=raw[10*k-201:10*k,pair]
        require(force.shape==(201,2) and hashlib.sha256(force.tobytes()).hexdigest()==row['window_sha']
                and bool(force.min()>=m['threshold'])==row['label']==bool(z['sustained'][k,pair].all()),
                '5 kHz window mismatch')


def query_ticks(probes,base):
    retained=[r for r in probes if r['k']-20>=FIRST]
    query=base.copy()
    query[:FIRST]=False
    for r in retained:
        k=r['k']
        query[k-20:k+1]=True
    return retained,np.flatnonzero(query)


def infer(net,z,ticks):
    n=len(z['x'])
    require(len(ticks)>0 and ticks[0]>=FIRST and ticks[-1]<n and np.all(np.diff(ticks)>0),'query range')
    output=np.full((n,4,3),np.nan,dtype='f')
    history=net.history
    offsets=np.arange(-history,0)
    for j in range(0,len(ticks),BATCH):
        k=ticks[j:j+BATCH]
        obs=torch.from_numpy(z['x'][k[:,None]+offsets])
        pd=torch.from_numpy(z['pd'][k])
        q,_=net(obs,pd)
        require(q.dtype==torch.float32 and q.shape==(len(k),4,3),'FP32 quantile layout')
        output[k]=q.numpy()
    chosen=output[ticks]
    require(np.isfinite(chosen).all() and (np.diff(chosen,axis=2)>=0).all(),'invalid quantiles')
    return output


def paired(rows,reference,seed,rule):
    methods=[('pd1','median'),('pd9','median'),('privileged_grf1','median')]
    methods.extend((f'{m}-{seed}',rule) for m in ('now','history','residual_now','residual'))
    results={}
    for name,kind in methods:
        baseline=reference[name,kind]
        pairs=Counter()
        for r in rows:
            prev=baseline[identity(r)].startswith('t')
            current=r['outcome'].startswith('t')
            pairs['both_correct' if prev and current else 'lost' if prev else 'gained' if current else 'both_wrong']+=1
        results[name+'/'+kind]=dict(n=len(rows),**{k:pairs[k] for k in ('both_correct','gained','lost','both_wrong')})
    return results


def summarize(preds,gates,seed):
    by_pred=prior.by_method(preds)
    by_gate=prior.by_method(gates)
    require(len(by_pred)==8 and set(by_pred)==set(by_gate),'four methods, two rules')
    result={}
    for key,rows in by_pred.items():
        g=prior.gate_summary(by_gate[key])
        require(g['branches']==64 and g['candidates']==g['recorded']==549 and g['rejected_by_pair_sum']==0,
                'native pair gate drift')
        item=dict(gate=g,probes={})
        for kind,count in PROBES.items():
            group=[r for r in rows if r['probe']==kind]
            require(len(group)==count,'lost frozen window')
            item['probes'][kind]=prior.confusion(group)
        result[key]=item
    return result


@torch.inference_mode()
def run(seed):
    out,cache,nets,meta=setup('p1',seed,__file__)
    old=verify_job('negative-r1','summary.json')
    branches,roster,reference,gate_ref=selected(old)
    meta.update(rules=RULES,negative_source=NEGATIVE_SHA,window_sha=sha(old/'windows.csv'),
                gate_sha=sha(old/'gate.csv'),reference_predictions_sha=sha(old/'predictions.csv'),
                planned=64,probe_counts=PROBES,old_first_tick=OLD,scorer_sha=sha(prior.__file__))
    save(out/'issued.json',meta)
    answers,checks,prefix=[],[],[]
    for i,path,state in prior.sources():
        par=read(path/'parent.json')
        parent_sha=sha(path/'parent.json')
        result_sha=sha(path/'result.json')
        for branch,row in state['rows'].items():
            key=(f'P1-{i:02d}',branch)
            frozen=branches.pop(key)
            require(frozen['parent_result_sha']==result_sha and frozen['status']=='scored','parent identity')
            p=path/branch
            m,z=load_branch(p,par,parent_sha,row,'stress')
            m['parent']=key[0]
            require(m['clock']==frozen['clock_sha'] and m['trajectory']==frozen['trajectory_sha']
                    and m['result']==frozen['result_sha'] and m['release']==int(frozen['release'])
                    and m['n']==int(frozen['n']),'P1 source drift')
            probes=roster[key]
            with np.load(p/'signals.npz',allow_pickle=False) as sig:
                check_windows(probes,m,z,sig['raw_fz'])
                protocol=prior.gates(m,read(p/'result.json'),sig['gate'][:m['n']],sig['measured'][:m['n']])
            base,allowed=protocol[2:4]
            require(int(base.sum())==int(gate_ref[key]['candidates']) and
                    int(allowed.sum())==int(gate_ref[key]['recorded']),'native gate drift')
            keep,ticks=query_ticks(probes,base)
            removed=len(probes)-len(keep)
            old_only=base[OLD:FIRST]
            prefix.append(dict(parent=key[0],branch=branch,old_eligible=m['n']-OLD,new_eligible=m['n']-FIRST,
                  excluded_ticks=FIRST-OLD,excluded_foot_samples=4*(FIRST-OLD),
                  excluded_transition_ticks=int(z['transition'][OLD:FIRST].sum()),
                  excluded_sustained_foot_labels=int(z['sustained'][OLD:FIRST].sum()),
                  excluded_probes=removed,excluded_gate_candidates=int(old_only.sum()),
                  old_first_window_end=OLD+20,new_first_window_end=FIRST+20,queried_ticks=len(ticks)))
            require(not removed and not base[:FIRST].any(),'frozen challenge overlaps excluded prefix')
            for method,net in nets.items():
                q=infer(net,z,ticks)
                for rule,col in COLUMNS.items():
                    pred=q[:,:,col]
                    answers.extend(prior.probe_rows(keep,method,rule,pred))
                    checks.append(prior.gate_row(m,method,rule,pred,protocol))
        print('P1',seed,i,'branches',len(prefix),flush=True)
    require(not branches and len(prefix)==64 and len(answers)==8*sum(PROBES.values()),'P1 denominator')
    results=summarize(answers,checks,seed)
    for key,rows in prior.by_method(answers).items():
        rule=rows[0]['rule']
        for kind,panel in results[key]['probes'].items():
            subset=[r for r in rows if r['probe']==kind]
            panel['paired']=paired(subset,reference,seed,rule)
    for name,rows in [('predictions',answers),('gate',checks),('prefix',prefix)]:
        table(out/(name+'.csv'),rows)
    counts={field:sum(r[field] for r in prefix) for field in prefix[0]
            if field.startswith('excluded_') or field in ('queried_ticks','old_eligible','new_eligible')}
    finish(out,meta,results=results,prefix=counts,branches=len(prefix),prediction_rows=len(answers),
           native_gate_candidates=549,negative_pair_sum_opportunities=0)


if __name__=='__main__':
    run(int(sys.argv[1]))
