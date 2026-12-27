"""Separate information resolution, physical consequences, and feasible menus on frozen trees.

This is a descriptive, post-hoc analysis. No controller, gate, dataset split, or job is modified.
With --replay, Python and NumPy suffice. Collection is limited to signed training trajectories.
"""
import argparse
from collections import Counter
import csv
from itertools import combinations
import io
import json
from math import comb
from pathlib import Path
import numpy as np
if __package__:
    from . import information_bounds as info
else:
    import information_bounds as info

check=info.check
ROOT=Path(__file__).resolve().parents[2]/'results/terrain_memory/p14/motion-20261227'
LEVELS=('natural','normal','tangential','choose')
METHODS=('old','retain','conditional')
METRICS=('pass','utility')


def labels(x):
    """Canonical partition, invariant to relabeling or lexicographic order of observations."""
    parts=sorted(info.partition(x),key=lambda a:a[0])
    out=np.empty(len(x),int)
    for k,group in enumerate(parts):
        out[group]=k
    return out.tolist()


def latent(labels_table,utility):
    """Best post action within each information class. The last axis is outcome."""
    classes=np.asarray(labels_table)
    check(utility.ndim==3 and utility.shape[0]==len(classes) and np.isfinite(utility).all(),'payoffs')
    return sum(utility[classes==l].sum(0).max(0) for l in np.unique(classes))/len(classes)


def separate(old,passive,active,u0,ua):
    """Symmetric descriptive decomposition, not a realizable hybrid controller."""
    g0=latent(old,u0)
    ga=latent(old,ua)
    p0=latent(passive,u0)
    pa=latent(passive,ua)
    a0=latent(active,u0)
    aa=latent(active,ua)
    information=.5*((a0-p0)+(aa-pa))
    payoffs=.5*((pa-p0)+(aa-a0))
    check(np.allclose(information+payoffs,aa-p0,atol=1.e-12,rtol=0.),'decomposition')
    return dict(packet_difference=aa-p0,prior_difference=ga-g0,interaction=(aa-ga)-(p0-g0),
                partition=information,payoff=payoffs,interaction_payoff=payoffs-(ga-g0))


def subset_opportunity(x,keep,k=2):
    """Expectation of the best retained payoff among k uniform labels, no extrapolation."""
    u=np.asarray(x)
    n=len(u)
    check(1<=k<=n and len(keep)==n and np.isfinite(u).all()and min(u)>=0,'sampling')
    best=np.where(keep,u,0.)
    ok=int((best>0.).sum())
    prob=1.-comb(n-ok,k)/comb(n,k)
    q=np.sort(best)
    expected=sum(q[i]*comb(i,k-1)for i in range(k-1,n))/comb(n,k)
    return ok,prob,float(expected)


def ordering(utility,risk,keep):
    """Compare only pairs accepted at this state; one pair per unordered pair of actions."""
    stats=Counter()
    for a,b in combinations(np.flatnonzero(keep),2):
        if (utility[a]>0)==(utility[b]>0):continue
        preferred=a if utility[a]>0 else b
        other=b if preferred==a else a
        d=float(risk[preferred]-risk[other])
        stats['tie' if d==0. else 'right'if d<0. else 'wrong']+=1
    return [int(stats[k])for k in ('right','wrong','tie')]


def design(lane):
    from p14 import j4,u5
    return j4 if lane=='j4'else u5


def support_variants(rows):
    """Reprice exactly one criterion only. Keep the original primary endpoint."""
    schedules=[('endpoint','actual_load_count'),('previous','impulse_pass'),('both','both_pass'),
               ('motion_tracking',None)]
    from p14.w4 import score
    passes=[]
    for r in rows:
        ok=bool(r['success']and r['rmse']<=.1*r['speed'])
        p=[int(ok and (name is None or r[name]==r['lift_requests']))for _,name in schedules]
        price=1.-.5*score(dict(r,qualified=True)) if ok else 0.
        check(bool(p[0])==r['qualified']and r['utility']==p[0]*price,'endpoint')
        check(r['both_pass']<=min(r['actual_load_count'],r['impulse_pass']),'clock')
        passes.append([price,*p])
    result=np.array(passes).reshape(4,3,6,-1)
    return dict(lifts={k:sum(z[k]for z in rows)for k in
                ('lift_requests','actual_load_count','impulse_pass','both_pass','previous_only','current_only')},
                price=result[...,0].tolist(),motion={label:result[...,t+1].astype(int).tolist()
                                                     for t,(label,_) in enumerate(schedules)})


def support_review(dataset):
    result=[]
    for name in dataset[0]['motion']:
        totals=Counter();records=[];cuts=Counter()
        for item in dataset:
            x=np.zeros((4,3,101))
            x[:,:,0]=np.array(item['pre'])[:,None]
            x[:,:,100]=np.array(item['packet']).T
            y=np.asarray(item['motion'][name])
            original=np.asarray(item['utility'])
            u=np.asarray(item['price'])*y
            if name=='endpoint':check(np.array_equal(u,original),'reference')
            totals.update(success=int(y.sum()),gain=int(((original==0)&(y==1)).sum()),
                          harm=int(((original>0)&(y==0)).sum()))
            for mode,g in item['modes'].items():
                m=np.asarray(g['mask'],bool)
                cuts[mode]+=int(np.sum(y.any(-1)&~(y*m).any(-1)))
            v=np.zeros((4,3,6,8))
            v[...,6]=1
            a=info.parent_values(x,np.stack([y,u],axis=-1),v)
            records.append([list(z['perfect']-z['constant'])+list(z['fresh_value'])for z in a])
        for j,probe in enumerate(LEVELS):
            values=np.asarray(records)[:,j,:].mean(0)
            result.append(dict(definition=name,probe=probe,**totals,**cuts,
                gap_pass=float(values[0]),gap_utility=float(values[1]),
                fresh_pass=float(values[2]),fresh_utility=float(values[3])))
    return result


def collect(lane,n):
    from p14 import c6_choice,b4_table as table,c6,u5,j4,b5_learn
    from p14.common import sha,BASE,read,POOL
    from p14.motion_export import SOURCES
    from p14 import j2
    source=SOURCES[lane];mod=design(lane)
    work=BASE/('MCP-RL-p04-'+source[:12])/'work/p04'
    status=read(work/mod.LABEL/'status.json')
    check(status['source']==source and status['registry']==sha(mod.REG),'frozen registry')
    def accepted(k):
        check(status['tasks'][k]['stage']=='done','waiting on '+k)
        a=read(work/mod.LABEL/'accepted'/(k+'.json'))
        check(a['source']==source and a['lease']==sha(POOL/(k+'.json'))and
              a['result']==sha(work/k/'result.json'),'signature')
        return j2.signed(work,source,k)
    parents=list(mod.TRAIN)[:n]
    check(n in (32,64,96) and len(parents)==n,'training blocks')
    history=[]
    for i in parents:
        key=u5.panel(i)if lane=='u5'else j4.entry(i)
        v=accepted(key)
        check(v['entered']and v['state']==sha(work/key/'integration.npz'),'start')
        if lane=='u5':
            check(c6.UP==work and v['phase']=='tree'and len(v['groups'])==4,'group')
            groups=v['groups']
            raw=[u5.block_reader(work,i,h,g)for h,g in enumerate(groups)]
        else:
            check(table.UP==work,'owner')
            groups=[accepted(j4.job(i,h))for h in range(4)]
            raw=[table.read_tree(i,h)for h in range(4)]
        records=[r for joined,_ in raw for r in joined]
        history.extend(records)
        x,y,v0,u,legal,_=[np.stack(q)for q in zip(*(r[1]for r in raw))]
        check(x.shape==(4,3,199)and np.all(x[:,:,:100]==x[:,0:1,:100]),'prefix')
        modes={}
        for h in (range(3)if lane=='u5'else (0,)):
            f=(np.stack([c6_choice.revise(z,h)for z in v0.reshape(-1,6,8)]).reshape(v0.shape)
               if h else v0.copy())
            mask=f[...,6]>.5
            mask[~legal]=False
            mask[...,0]|=~mask.any(-1)
            risk=np.where(legal[...,None],f[...,7],0.)
            if h==2:
                b,q=b5_learn.conditional(v0,legal)
                check(np.array_equal(b,mask)and np.array_equal(q,risk),'B5 operator')
            modes[METHODS[h]]=dict(mask=mask.astype(int).tolist(),risk=risk.tolist())
        item=dict(parent=i,lane=lane,source=source,start=v['state'],files=[g['digest']for g in groups],
            pre=labels(x[:,0,:100]),early=[labels(x[:,h,:148])for h in range(3)],
            packet=[labels(x[:,h])for h in range(3)],legal=legal.astype(int).tolist(),
            on_time=sum(bool(r['on_time'])for r in records),at_strip=sum(bool(r.get('contact_on_strip'))for r in records),
            distinct=sum(bool(r['distinct_before_release'])for r in records),
            timely=sum(bool(r['timed_action'])for r in records),
            triggered=sum(r['event']>=0 for r in records),invalid=sum(not r['numerical_ok']for r in records),
            utility=u.tolist(),readiness=np.where(y[...,0]>.5,(y[...,8]==0.).astype(int),-1).tolist(),
            modes=modes)
        item.update(support_variants(records))
        yield item
    # Cross-check against the actual gate functional without publishing a gate decision.
    actual=j4.review(history)
    check(actual['parents']==n,'parent denominator')

def evaluate(item):
    u=np.asarray(item['utility'],float)
    check(u.shape==(4,3,6) and np.isfinite(u).all()and np.min(u)>=0 and np.max(u)<=1.,'returns')
    endpoints=np.stack((u>0,u),axis=-1)
    pre=item['pre'];packet=item['packet'];early=item['early']
    legal=np.array(item['legal'],bool)
    readiness=np.array(item['readiness'],int)
    check(readiness.shape==(4,3,6,3) and np.isin(readiness,[-1,0,1]).all(),'readiness')
    check(legal.shape==(4,3)and (np.ptp(u[~legal],axis=-1)==0.).all(),'invalid window')
    old=np.broadcast_to(np.asarray(pre)[:,None],(4,3))
    x=np.zeros((4,3,102));x[:,:,0]=old;x[:,:,100]=np.asarray(early).T;x[:,:,101]=np.asarray(packet).T
    for a in range(3):
        check(early[a]==labels(x[:,a,:101])and packet[a]==labels(x[:,a]),'not nested')
    d=dict(parent=item['parent'],pre_classes=len(set(pre)),at_2ms=[len(set(k))for k in early],
           full_classes=[len(set(k))for k in packet],legal=int(legal.sum()),
           active_changes=[packet[j]!=packet[0]for j in (1,2)])
    rows=[];menus=[];parts=[];horizons=[]
    for a in (1,2):
        sep=separate(pre,packet[0],packet[a],endpoints[:,0],endpoints[:,a])
        for t,target in enumerate(METRICS):
            parts.append(dict(parent=item['parent'],probe=LEVELS[a],target=target,
                              **{k:float(s[t])for k,s in sep.items()}))
    for mode,g in item['modes'].items():
        v=np.zeros((4,3,6,8))
        v[...,6]=g['mask'];v[...,7]=g['risk']
        check((v[...,6]>.5).any(2).all(),'empty menu')
        values=info.parent_values(x,endpoints,v)
        at_two=info.parent_values(x[:,:,:101],endpoints,v)if early!=packet else values
        for a,body in enumerate(values):
            if a<3:
                check(np.allclose(body['packet'],latent(packet[a],endpoints[:,a]),atol=1e-12,rtol=0.),'lookup')
            for t,target in enumerate(METRICS):
                rows.append(dict(parent=item['parent'],menu=mode,probe=LEVELS[a],target=target,
                                 **{k:float(val[t])for k,val in body.items()},
                                 early_value=float(at_two[a]['fresh_value'][t]),
                                 late_value=float(body['packet'][t]-at_two[a]['packet'][t])))
        for h in range(4):
            for a in range(3):
                util=u[h,a];allowed=v[h,a,:,6]>.5;cost=v[h,a,:,7]
                pairs=ordering(util,cost,allowed)
                for t,horizon in enumerate((1,2,4)):
                    target=readiness[h,a,:,t]
                    usable=allowed & (target>=0) & legal[h,a]
                    right,wrong,tie=ordering(target,cost,usable)
                    horizons.append(dict(parent=item['parent'],field=h,probe=LEVELS[a],menu=mode,steps=horizon,
                        usable=int(usable.sum()),not_reached=int(np.sum(allowed & (target<0) & legal[h,a])),
                        unready=int(np.sum(usable & (target==0))),right=right,wrong=wrong,tie=tie))
                ok,prob,expected=subset_opportunity(util,allowed)
                good=float(util.max())>0.
                menus.append(dict(parent=item['parent'],field=h,probe=LEVELS[a],menu=mode,
                    legal=int(legal[h,a]),size=int(allowed.sum()),viable=int(good),
                    pass_count=int((util>0).sum()),allowed_pass=ok,excludes_all=int(good and not ok),
                    strict_best=float(util.max()),allowed_best=float(util[allowed].max()),
                    prob_pass_in_two=prob,expected_best_in_two=expected,
                    right=pairs[0],wrong=pairs[1],tie=pairs[2]))
    return d,rows,menus,parts,horizons


def calc(dataset):
    N=len(dataset)
    check(len({r['start']for r in dataset})==len({r['parent']for r in dataset})==N,'unique inputs')
    mode_names=tuple(dataset[0]['modes'])
    ids=[];rows=[];menus=[];parts=[];horizons=[]
    for item in dataset:
        check(tuple(item['modes'])==mode_names,'plan')
        d,b,z,c,r=evaluate(item)
        horizons+=r
        ids.append(d);rows+=b;menus+=z;parts+=c
    def mean(data,key):
        return float(np.mean([q[key]for q in data]))
    summary=dict(lane=dataset[0]['lane'],training_prefix=N,starts=[d['parent']for d in dataset],
           formal=False,no_fit_in_analysis=True,positions=N*72,
           signed_legal=sum(t['legal']for t in ids),
           changes=[sum(t['active_changes'][i]for t in ids)for i in range(2)],
           visibility=dict(Counter(str([t['pre_classes'],*t['at_2ms'],*t['full_classes']])for t in ids)),
           timing={k:sum(t[k]for t in dataset)for k in ('on_time','at_strip','distinct','timely','triggered','invalid')})
    groups=[];menu_groups=[];effects=[]
    for target in METRICS:
        for mode in mode_names:
            for probe in LEVELS:
                s=[r for r in rows if (r['menu'],r['probe'],r['target'])==(mode,probe,target)]
                check(len(s)==N,'group')
                metrics={k:mean(s,k)for k in list(s[0])[4:]}
                groups.append(dict(target=target,menu=mode,probe=probe,n=N,**metrics,
                    fresh_parents=sum(r['fresh_value']>1e-12 for r in s),
                    risk_parents=sum(r['risk_value']>1e-12 for r in s)))
        for probe in LEVELS[1:3]:
            s=[r for r in parts if (r['target'],r['probe'])==(target,probe)]
            effects.append(dict(target=target,probe=probe,n=N,**{k:mean(s,k)for k in list(s[0])[3:]}))
    for mode in mode_names:
        s=[r for r in menus if r['menu']==mode]
        check(len(s)==N*12,'menus')
        menu_groups.append(dict(menu=mode,n=len(s),**{k:sum(r[k]for r in s)
            for k in ('legal','viable','excludes_all','right','wrong','tie')},
            singletons=sum(r['size']==1 for r in s),complete=sum(r['size']==6 for r in s),
            single_success=sum(r['allowed_pass']==1 for r in s),
            prob_pass_in_two=mean(s,'prob_pass_in_two'),expected_best_in_two=mean(s,'expected_best_in_two'),
            allowed_best=mean(s,'allowed_best')))
    timing=[]
    for mode in mode_names:
        for h in (1,2,4):
            s=[v for v in horizons if v['steps']==h and v['menu']==mode]
            diff=Counter()
            informative=set()
            for t in s:
                diff[t['parent']]+=t['right']-t['wrong']
                if t['right']+t['wrong']+t['tie']:informative.add(t['parent'])
            timing.append(dict(menu=mode,steps=h,**{k:sum(v[k]for v in s)
                  for k in ('usable','not_reached','unready','right','wrong','tie')},
                  informative_parents=len(informative),net_positive=sum(x>0 for x in diff.values()),
                  net_negative=sum(x<0 for x in diff.values())))
    summary['lifts']=dict(sum((Counter(t['lifts'])for t in dataset),Counter()))
    return {'clock.csv':support_review(dataset),'readiness.csv':timing,'counts.json':summary,'ceilings.csv':groups,'menu_summary.csv':menu_groups,'decomposition.csv':effects,
            'observations.csv':ids,'values.csv':rows,'menus.csv':menus,'terms.csv':parts}


def encode(table):
    if isinstance(table,dict):return json.dumps(table,sort_keys=True,allow_nan=False,indent=2)+'\n'
    s=io.StringIO()
    w=csv.DictWriter(s,fieldnames=list(table[0]),lineterminator='\n')
    w.writeheader()
    for t in table:w.writerow({k:json.dumps(x,separators=(',',':'))if isinstance(x,list)else x for k,x in t.items()})
    return s.getvalue()


def release_review(lane,n):
    """Locate every failing load witness against decision and transfer times."""
    from p14 import u5_early as e, b4_table as t, j4
    from p14.common import sha
    missed=[];scanned=0
    for i in list(design(lane).TRAIN)[:n]:
        groups=e.prior(i)['groups']if lane=='u5'else [t.signed(j4.job(i,h))for h in range(4)]
        for h,g in enumerate(groups):
            for r in g['rows']:
                if not r['unverified_lifts']:continue
                job=e.m.panel(i)if lane=='u5'else j4.job(i,h)
                w=e.ROOT5/job/('field-'+str(h)) if lane=='u5'else t.UP/job
                f=w/(r['saved_as']+'.npz')
                check(r['trajectory_sha256']==sha(f),'trace digest')
                with np.load(f)as z:
                    L=z['lifts'];xy=z['loads'];events=z['events']
                check(len(L)==r['lift_requests']and np.count_nonzero(L[:,7]==0)==r['unverified_lifts'],'lift count')
                scanned+=1
                for q in L[L[:,7]==0]:
                    k=int(q[0]);feet=np.flatnonzero(events[k,3:7]==0)
                    check(len(feet)==2 and k>=2 and feet[0]==q[1],'actual stance')
                    loads=xy[k-2:k+1,feet].astype(float)
                    check(abs(loads.min()-q[2])<1e-3 and abs(loads[-1].sum()-q[3])<1e-3,'stance force')
                    j=r['decision']
                    relative=int(np.sum((L[:,0]>=j)&(L[:,0]<=k)))if 0<=j<=k else 0
                    missed.append(dict(parent=i,field=h,arm=r['key'],event=r['event'],decision=j,tick=k,
                        transfer=relative,passed_prior=int(q[8]),mission_and_tracking=int(r['success']and r['rmse']<=.1*r['speed']),
                        on_time=int(r['on_time']),feet=feet.tolist(),force_N=loads.tolist(),end_min=float(q[2]),
                        end_sum=float(q[3]),previous_min=float(q[4]),previous_sum=float(q[5]),trajectory=sha(f),
                        job=job,saved=r['saved_as']))
    return missed,scanned


def witness():
    from p14 import u5_early as e,c6_choice
    tr=e.prior(14944)
    paths=[e.original(tr,1,'p0_k'+str(z))for z in range(6)]
    group=tr['groups'][1]
    _,(_,_,old,_,_,_)=e.m.block_reader(e.ROOT5,14944,1,group)
    v=c6_choice.revise(old[0],2)
    control=paths[0]['command']
    check(c6_choice.effective(v)==(0,) and [i for i,z in enumerate(paths)if z['row']['qualified']]==[4],'witness')
    out=[]
    for j,t in enumerate(paths):
        r=t['row']
        check(r['input_sha']==paths[0]['row']['input_sha']and r['event']==1832 and r['decision']==r['consumed']==1836,'match')
        q=min(len(control),len(t['command']))
        diff=np.flatnonzero(np.any(control[:q]!=t['command'][:q],axis=1))
        keys=['key','qualified','rmse','slip_m','work_J','projection_fraction','on_time','support_events',
              'ctrl_hash','trajectory_sha256','unverified_lifts','first_unloading','decision','event']
        out.append(dict(**{k:r[k]for k in keys},first_different_command=int(diff[0])if len(diff)else -1,
                        feedback=v[j].tolist(),allowed=int(v[j,6]>.5),group=group['digest']))
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('lane',choices=('j4','u5'))
    p.add_argument('--prefix',type=int,choices=(32,64,96),default=32)
    p.add_argument('--replay',action='store_true')
    args=p.parse_args()
    dest=ROOT/args.lane/('train-'+str(args.prefix))
    cases=dest/'replay.jsonl'
    if args.replay:
        dataset=[json.loads(l)for l in cases.read_text().splitlines()]
    else:
        dataset=list(collect(args.lane,args.prefix))
    check(len(dataset)==args.prefix and all(q['lane']==args.lane for q in dataset),'cohort')
    output=calc(dataset)
    if not args.replay:
        from p14 import j4
        u=np.asarray([q['utility']for q in dataset])
        for variable,target in [(u>0,'pass'),(u,'utility')]:
            actual=j4.bounds(variable)
            for a,probe in enumerate(LEVELS[:3]):
                row,=[r for r in output['ceilings.csv']if r['target']==target and r['menu']=='old'and r['probe']==probe]
                check(abs(row['perfect']-row['constant']-actual['conditional_gap'][a])<1.e-12,'opportunity')
        misses,total=release_review(args.lane,args.prefix)
        totals=output['counts.json']['lifts']
        check(len(misses)==totals['lift_requests']-totals['actual_load_count'],'all misses')
        dest.mkdir(exist_ok=True,parents=True)
        if misses:(dest/'missing_load.csv').write_text(encode(misses))
        if args.lane=='u5':(dest/'14944.csv').write_text(encode(witness()))
        print('raw load traces',total,'transfer indices',Counter(v['transfer']for v in misses))
        cases.write_text(''.join(json.dumps(x,separators=(',',':'),allow_nan=False)+'\n'for x in dataset))
    for name,table in output.items():
        if args.replay:check((dest/name).read_text()==encode(table),'mismatch '+name)
        else:(dest/name).write_text(encode(table))
    print(args.lane,args.prefix,output['counts.json']['changes'],output['counts.json']['timing'])
    for g in output['menu_summary.csv']:
        print(g['menu'],g['n'],g['excludes_all'],g['complete'],g['right'],g['wrong'],g['tie'])


if __name__=='__main__':
    main()
