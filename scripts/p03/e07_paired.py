"""Post-hoc checks on sealed predictions and plant outcomes. No optimizer or dynamics."""
import os,json,collections
from pathlib import Path
import numpy as np
from p03.e07_score import RUN,get,scores,avg,CUTS,SEEDS,sha,read,put,head,FLAGS
from p03.e07_data import B,F03,F04,OPTIONS
S=B/'MCP-RL-p03-c1c33731894c/work/p03/P03-dev-E07-score-r1'
OUT=Path('work/p03/P03-dev-E07-paired')
ARMS=('full','no_load','no_command','encoder_history','no_action','decoy')
MOVES=('quick','protect','lateral')
RULES=('no_wait','wait500','wait500_creep')
def phase():
    assert sha(F04/'physical.jsonl')=='758e9d39e9c4b7a09940ceb8f14ba559bf32c47b1eb84da44b84373273a61059'
    rec,x=get()
    n=int((x['fold']>0).sum());assert n==3474
    t=x['load_ms'][:n];act=x['act'][:n];parent=x['parent'][:n]
    nxt=np.array([v['next_issue_ms'] for v in rec[:n]])
    touch={(r['arm'],r['serial']):r['force_onset_ms'] for r in map(json.loads,(F04/'physical.jsonl').read_bytes().splitlines())}
    physical=np.array([touch[r['track'],r['serial']] for r in rec[:n]],float)
    assert np.isfinite(physical).all()
    windows={'at300_lead20':(nxt>=320)&(t>300),'at240_lead40':(nxt>=280)&(t>240)}
    assert [int(m.sum()) for m in windows.values()]==[1271,3430]
    for c in [240,300]:
        mask=(nxt>=c+20)&(t>c)
        for name,w in [('neither',physical.min(1)>c-2),('both',physical.max(1)<=c-2),
                       ('one',(physical.min(1)<=c-2)&(physical.max(1)>c-2))]:
            if (mask&w).any():windows[f'force{c}_{name}']=mask&w
    np.savez_compressed(OUT/'windows.npz',**windows)
    fits=read(RUN/'fits.json')
    predictions={}
    for arm in ARMS:
        p=np.full((3,n,len(CUTS),3),np.nan)
        for fit in fits:
            if fit['arm']!=arm:continue
            h=fit['fold'];idx=np.load(RUN/f'index-{h}.npy')
            assert sha(RUN/fit['pred'])==fit['pred_sha']
            chosen=idx<n;idx=idx[chosen]
            assert np.array_equal(idx,np.flatnonzero(x['fold']==h))
            p[SEEDS.index(fit['seed']),idx]=np.load(RUN/fit['pred'])[chosen][np.arange(len(idx)),:,act[idx]]
        assert np.isfinite(p).all()
        predictions[arm]=p
    summary={};details={}
    for name,mask in windows.items():
        last=240 if '240' in name else 300
        counts=collections.Counter(parent[mask]);r=dict(n=int(mask.sum()),n_parent=len(counts),positive350=int((t[mask]<=350).sum()),
            positive400=int((t[mask]<=400).sum()),base_rate350=float((t[mask]<=350).mean()),scores={})
        detail={}
        for j,cut in enumerate(CUTS):
            if cut>last:continue
            arm_scores={};pr={}
            for arm,p in predictions.items():
                values=p[:,mask,j]
                pool=avg([scores(t[mask],v) for v in values])
                parents={}
                for k in sorted(counts):
                    m=mask&(parent==k)
                    parents[k]=avg([scores(t[m],v) for v in p[:,m,j]])
                    parents[k]['n']=counts[k]
                pr[arm]=parents
                arm_scores[arm]=dict(pooled=pool,macro=avg(list(parents.values())))
            for arm,entries in pr.items():
                for k,row in entries.items():
                    ref=pr['no_load'][k];initial=(detail['0'] if j else pr)[arm][k]
                    row['delta_vs_no_load']=row['brier350']-ref['brier350']
                    row['delta_vs_issue']=row['brier350']-initial['brier350']
                arm_scores[arm]['better_than_no_load']=sum(a['delta_vs_no_load']<0 for a in entries.values())
                arm_scores[arm]['better_than_issue']=sum(a['delta_vs_issue']<0 for a in entries.values())
            detail[str(cut)]=pr
            r['scores'][str(cut)]=arm_scores
        summary[name]=r;details[name]=detail
    put(OUT/'per_parent.json',details)
    return summary
def stress():
    assert sha(S/'transfer.json')=='a2b633542e1447f2406cb5d4f6e46ac7b09909f8077ce6d2b797a122bc6892c3'
    transfer=read(S/'transfer.json')
    rows=[];missing=[]
    for j in range(4):
        folder=F03/f'parent-{j}'
        parent=read(folder/'result.json')
        for rule in RULES:
            entries=[parent['branches'].get(f'plant-{rule}-{a}') for a in MOVES]
            if not all(e and e['valid'] for e in entries):
                missing.append([j,rule]);continue
            for e in entries:assert e['parent_sha256']==sha(folder/'parent.json')
            cost=np.array([e['endpoint'][-1] for e in entries])
            load=np.array([e['clock_ms']['load'] for e in entries])
            row=dict(parent=j,rule=rule,cost=cost.tolist(),load_ms=load.tolist(),
                cost_ties=[MOVES[i] for i in np.flatnonzero(cost<=cost.min()+.001)],
                quick_regret=float(cost[0]-cost.min()),methods={})
            for key in ('observed','full','no_load','encoder_history','no_action'):
                ts=load if key=='observed' else np.array(transfer[key][j]['predicted'])
                pick=int(ts.argmin())
                ids=np.flatnonzero(ts<=ts.min()+2.)
                regret=cost-cost.min()
                row['methods'][key]=dict(fastest=MOVES[pick],time_ms=ts.tolist(),ties=[MOVES[i] for i in ids],
                   regret=float(regret[pick]),priority_regret=float(regret[ids[0]]),
                   possible_regret=[float(regret[ids].min()),float(regret[ids].max())],
                   delta_vs_quick=float(cost[pick]-cost[0]),within_task_tie=bool(regret[pick]<=.001))
            rows.append(row)
    put(OUT/'actual_groups.json',rows)
    summary={}
    for rule in (*RULES,'all'):
        sub=[r for r in rows if rule=='all' or r['rule']==rule]
        if not sub:continue
        out=dict(n=len(sub),quick=float(np.mean([r['quick_regret'] for r in sub])))
        for key in sub[0]['methods']:
            m=[r['methods'][key] for r in sub]
            out[key]=dict(exact=float(np.mean([a['regret'] for a in m])),
                priority=float(np.mean([a['priority_regret'] for a in m])),
                within_tie=sum(a['within_task_tie'] for a in m),
                range=np.mean([a['possible_regret'] for a in m],axis=0).tolist(),
                better_quick=sum(a['delta_vs_quick']<-.001 for a in m),
                worse_quick=sum(a['delta_vs_quick']>.001 for a in m))
        summary[rule]=out
    return dict(groups=summary,missing=missing,planned=12,completed=len(rows))
if __name__=='__main__':
    assert os.getenv('W61_SLOTS') and os.environ['CODEX_HOOK']=='0'
    OUT.mkdir(exist_ok=False,parents=True)
    report=dict(id=OUT.name,source=head(),state='done',passed=False,new_updates=0,new_physics=0,
        W63=phase(),F03=stress(),scope='Retrospective fixed lead population, 3 N force onset by last available sample. '
        'Exact fastest or 2 ms tie priority quick, protect, lateral. Task ties 0.001. Original nominal outcomes only.',**FLAGS)
    put(OUT/'summary.json',report)
    print(report['F03']['groups']['all'])
