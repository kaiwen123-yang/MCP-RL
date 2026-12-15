"""P7/P7X descriptive paired contrasts. Reads local sealed summaries; no launches."""
from pathlib import Path
import csv, json
from collections import Counter
import numpy as np

D=Path(__file__).resolve().parents[2]/'results/terrain_memory/p07/final/decision'
CARDS=['short_brake','hidden_hold']
GROUPS=[('core',700,732),('extra1',732,748),('extra2',748,764),('all',700,764)]
REPS=20000
def read(n):
    with (D/(n+'.csv')).open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))
def write(n,rows):
    with (D/(n+'.csv')).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)
def stats(a):
    x=np.array(a,float)
    return dict(n=len(x),mean=x.mean(),median=np.median(x),positive=int((x>0).sum()),zero=int((x==0).sum()),negative=int((x<0).sum()))
def arm_map(arms,policies):
    b={};p={}
    for r in arms:
        if not r['arm']:continue
        k=int(r['parent']),r['card']
        assert r['physical']=='1' and r['hard']==r['port']=='True'
        score=1+float(r['m'])-.002*float(r['work'])-2*float(r['slip'])-.08*float(r['j20'])-.0004*float(r['postpeak'])if r['success']=='True'else -2.
        assert abs(score-float(r['score']))<1.e-12
        b.setdefault(k,{})[r['arm']]=r
    for r in policies:
        k=int(r['parent']),r['card']
        p.setdefault(k,{})[r['policy']]=r
    assert set(p)==set(b) and len(b)==126 and all(len(t)==12 for t in b.values()) and all(len(t)==10 for t in p.values())
    return b,p
def contrast(k,b,p):
    s=lambda arm:float(b[arm]['score'])
    val=lambda policy:float(p[policy]['expected_score'])
    t=p['both'];pr=float(t['p_wait'])
    w=s('w1')-s('i1');w0=s('w0')-s('i0')
    delta=val('both')-val('untrained')
    gate=val('both')-val('conditional_only')
    action=val('conditional_only')-val('untrained')
    interaction=gate-(val('gate_only')-val('untrained'))
    det=t['deterministic']
    assert det==('mean_w1'if pr>.5 else 'mean_i1')
    assert abs(gate-(pr-.5)*w)<1.e-12 and abs(interaction-(pr-.5)*(w-w0))<1.e-12
    assert abs(delta-action-gate)<1.e-12
    assert abs(float(t['gate_policy_interaction'])-interaction)<1.e-12
    assert all(abs(float(z['expected_success'])-int(b['w1']['success']=='True'))<1.e-12 for z in p.values())
    return dict(parent=k[0],card=k[1],medium=t['medium'],profile=t['profile'],route=t['route'],load_kg=t['load'],
        mu=t['mu'],p_wait=pr,choice=det,common_draw=t['common_draw'],gate_changed=int(t['common_draw']!=p['conditional_only']['common_draw']),
        joint=delta,conditional_at_half=action,gate_at_trained=gate,
        gate_at_initial=val('gate_only')-val('untrained'),conditional_at_trained=val('both')-val('gate_only'),
        interaction=interaction,trained_minus_always_wait=val('both')-s('w1'),
        trained_minus_always_commit=val('both')-s('i1'),trained_minus_fixed_wait0=val('both')-s('w0'),
        w1_i1=w,w0_i0=w0,w1_w0=s('w1')-s('w0'),i1_i0=s('i1')-s('i0'),
        fresh_bit0=s('w1')-s('stale'),fresh_bit1=s('marker')-s('m1'),
        marker_fresh=s('marker')-s('w1'),marker_stale=s('m1')-s('stale'),
        info_plus_marker=s('w1')-s('m1'),bit_x_info=s('marker')-s('m1')-s('w1')+s('stale'),
        gate_weighted_fresh=val('both')-val('stale_without_bit'),
        common_gate_gain=s(t['common_draw'])-s(p['conditional_only']['common_draw']),
        deterministic_vs_fixed=s(det)-s('fixed'),deterministic_vs_mean_w0=s(det)-s('mean_w0'),
        deterministic_vs_mean_w1=s(det)-s('mean_w1'),deterministic_vs_mean_i1=s(det)-s('mean_i1'),
        deterministic_vs_i0=s(det)-s('i0'),hindsight_wait_loss=max(0.,-w))
def summarize():
    arms=read('P7X-rows'); b,p=arm_map(arms,read('P7X-policies'))
    proof=json.loads((D/'P7X-proof.json').read_bytes()); p7proof=json.loads((D/'P7-proof.json').read_bytes())
    assert len(proof['delivery'])==64 and len(p7proof['received'])==54
    assert sum(int(r['unissued'] or 0)for r in arms)==24 and len(b)*12==1512
    assert len({c['weights']for c in proof['state']['ready']['batches'][3:]})==1
    pref={(int(r['parent']),r['card']):r for r in read('P7X-prefix')}
    assert set(pref)==set(b) and all(r['nominal_wait_ms']=='76'for r in pref.values())
    raw={k:contrast(k,b[k],p[k])for k in sorted(p)}
    write('paired',list(raw.values()))
    main=[];units=[];cost=[];gates=[];sensitivity=[];coverage=[];average=[]
    rng=np.random.default_rng(20261215)
    names=list(raw[next(iter(raw))]);keys=names[names.index('joint'):]
    metrics={'first_ms':1,'fourth_ms':1,'postpeak':1,'j20':1,'work':1,'slip':1000,'m':1000,'score':1}
    comps=[('w1','i1'),('w1','stale'),('marker','m1'),('w1','w0'),('i1','i0'),('mean_w1','fixed'),
           ('mean_w1','mean_w0'),('mean_w1','mean_i1'),('mean_w1','i0')]
    for name,lo,hi in GROUPS:
        parents=[i for i in range(lo,hi)if(i,CARDS[0]) in b]
        assert parents==[i for i in range(lo,hi) if i!=715] and all((i,CARDS[1])in b for i in parents)
        # Draw same parent indices for both cards. Never treat the two cards as independent.
        idx=rng.integers(len(parents),size=(REPS,len(parents)))
        joint=[]
        for card in CARDS:
            seq=[(i,card)for i in parents]; records=[raw[k]for k in seq]
            prob=np.array([r['p_wait']for r in records]);wait=np.array([r['w1_i1']for r in records])
            initial=(prob.mean()-.5)*wait.mean()
            assignment=np.mean((prob-prob.mean())*wait)
            assert abs(initial+assignment-np.mean([r['gate_at_trained']for r in records]))<1.e-12
            gates.append(dict(cohort=name,card=card,n=len(seq),min_p=prob.min(),mean_p=prob.mean(),max_p=prob.max(),
                greedy_wait=sum(prob>.5),draw_wait=sum(r['common_draw']=='w1'for r in records),
                draw_flips=sum(r['gate_changed']for r in records),wait_better=sum(wait>0),equal=sum(wait==0),commit_better=sum(wait<0),
                same_rate_base_minus_half=initial,learned_minus_same_rate=assignment,prob_gain_corr=np.corrcoef(prob,wait)[0,1]))
            hits=[r for r in arms if lo<=int(r['parent'])<hi and r['card']==card]
            coverage.append(dict(cohort=name,card=card,planned=(hi-lo)*12,issued=len(hits),passed=sum(t['success']=='True'for t in hits),
                failed=sum(t['success']=='False'for t in hits),unissued=(hi-lo)*12-len(hits),parents=len(seq),
                wait_over_76_ms=sum(float(pref[k]['wait_ms'])>76 for k in seq)))
            joint.append(np.array([[r[tag]for tag in keys]for r in records]))
            for k in keys:
                a=np.array([r[k]for r in records]); conf=np.quantile(a[idx].mean(1),[.025,.975])
                main.append(dict(cohort=name,card=card,contrast=k,**stats(a),p025=conf[0],p975=conf[1]))
            for l,r in comps:
                for field,scale in metrics.items():
                    a=np.array([(float(b[k][l][field])-float(b[k][r][field]))*scale for k in seq])
                    cost.append(dict(cohort=name,card=card,comparison=l+'-'+r,metric={'m':'net_mm','slip':'slip_mm'}.get(field,field),**stats(a)))
            if name=='all':
                for attr,val in [('medium','rigid'),('medium','all_patch'),('route','forward'),('route','reverse'),('profile','wire'),('profile','clean'),('except','745'),('except','713')]:
                    sub=[r for r in records if str(r['parent'])!=val] if attr=='except' else [r for r in records if r[attr]==val]
                    for k in ('joint','gate_at_trained','w1_i1','fresh_bit0','fresh_bit1','deterministic_vs_mean_w0'):
                        sensitivity.append(dict(card=card,subset=attr+'='+val,contrast=k,**stats([r[k]for r in sub])))
            for arm in sorted(b[seq[0]]):
                x=[b[k][arm]for k in seq]
                units.append(dict(cohort=name,card=card,arm=arm,n=len(x),passed=sum(t['success']=='True'for t in x),
                    **{{'m':'net_mm','slip':'slip_mm'}.get(field,field):np.mean([float(t[field])*scale for t in x]) for field,scale in metrics.items()}))
        pair=np.mean(joint,axis=0)
        for j,k in enumerate(keys):
            a=pair[:,j];conf=np.quantile(a[idx].mean(1),[.025,.975])
            average.append(dict(cohort=name,card='within_parent_equal',contrast=k,**stats(a),p025=conf[0],p975=conf[1]))
    for key,z in [('contrasts',main),('gate',gates),('arm-means',units),('cost',cost),('sensitivity',sensitivity),('coverage',coverage),('paired-card-mean',average)]:write(key,z)
    print('recomputed',len(raw),'paired cards, groups',len(GROUPS),'bootstrap replicates per group',REPS)
if __name__=='__main__':summarize()
