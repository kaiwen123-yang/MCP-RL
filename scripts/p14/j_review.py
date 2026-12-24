"""Development gates. Only a real alternative with paired physical consequences counts."""
from collections import Counter,defaultdict
from statistics import mean,median
from .common import *
from . import j
import numpy as np

def results(keys):
    records=[]
    for k in keys:
        path,z=verified_job(k)
        f=path/'control.json'
        check(path==W/k and z['report_sha']==sha(f),'control evidence')
        records.append((k,read(f)))
    return records

def loss(m):
    if not m['scored'] or not m['success']:return 4.
    return m['rmse']+m['slip_m']/m['target_m']+4*m['depth_m']+.1*abs(1.-m['attainment'])
def timing(out):
    rows,_=j.load()
    data=results(rows[j.name('06')]['needs'])
    cuts=(20,26,34,46);bins=Counter();table=[]
    for k,d in data:
        for a in d['arms']:
            e=read(W/k/('run-'+a['key'])/'event.json')
            check(a['event_digest']==sha(W/k/('run-'+a['key'])/'event.json'),'clock source')
            with np.load(W/k/('run-'+a['key'])/'motion.npz')as z:
                tail=float(np.percentile(z['costs'][:,-1]*1e-6,95))
            event=a['selection']
            for cut in cuts:
                for mode in ('ideal','measured','tail'):
                    usable=False;after=0
                    if event:
                        delay={'ideal':0.,'measured':event['delay_ms'],'tail':tail}[mode]
                        ts=event['start']
                        after=len({src for t,src,*v in e['evidence'] if a['effect']is not None
                              and .002*src>a['effect'] and 2*t<=ts*1000+cut+1e-6})
                        usable=bool(4+delay<=cut and any(2*r[0]<=ts*1000+cut+1e-6 for r in e['evidence']))
                    if a['hidden']and d['family']!='U':
                        bins[cut,mode]+=int(usable and after>=2)
                    table.append([k,a['key'],cut,mode,after,usable])
    put(out/'clock.json',table)
    eligible=[t for t in cuts if bins[t,'measured']>=96]
    return dict(passed=bool(eligible and len(table)==6144),cut=min(eligible,default=46),windows=len(table),
                counts={str(t):[bins[t,m]for m in ('ideal','measured','tail')]for t in cuts})

def opportunity(stage,data):
    by=defaultdict(set);learn=defaultdict(lambda:defaultdict(list));meanloss=defaultdict(lambda:defaultdict(list))
    contrasts=[];gains=defaultdict(list)
    for k,d in data:
        a=d['arms'];fam=d['family'];p=d['parent']
        if len(a)!=8:continue
        changed=[u['command_first'] is not None and u['grf_first'] is not None for u in d['pairs']if u['kind']=='move']
        def valid(m):return m['stop']not in ('numerical_iteration_failure','reference_material_infeasible','physical_material_domain_exit','j6_input_rejected')
        if not all(valid(m)and m['selection']and m['entered']for m in a)or not all(any(changed[s:s+3])for s in (0,3)):continue
        y=np.array([loss(m)for m in a]).reshape(2,4)
        diff=float(y.mean(0).min()-y.min(1).mean())
        swap=bool(diff>.005 and y[0].argmin()!=y[1].argmin())
        if swap:by[fam].add(p)
        gains[d['block']].append(diff)
        contrasts.append([p,d['block'],diff,swap])
        for m in a:
            x=m['selection']['scores'];key=str(int(x[0]>.75))+str(int(x[1]>.75))
            learn[key][m['mode']].append(loss(m));meanloss[m['front']][m['mode']].append(loss(m))
    cut=1 if stage=='05a' else 4
    def best(m):return min(m,key=lambda a:mean(m[a]))if m else 0
    return dict(passed=all(len(by[f])>=cut for f in ('N','T','NT')),
       useful={f:len(by[f])for f in j.FAMILY},front=max((1,2),key=lambda z:mean(gains[z])if gains[z]else -1),
       preset={str(z):best(meanloss[z])for z in range(3)},
       table={s:best(learn[s])for s in ('00','01','10','11')},differences=contrasts)

def detection(data):
    normal=hit=wrong=0;witness=set();diagnostics=defaultdict(Counter)
    for k,d in data:
        for m in d['arms']:
            v=m['selection'];event=bool(m['hidden'])
            if not event and v:normal+=1
            for scheme in ('time','pd9','kinematic','force_motion','history'):
                decisions=[];past=0.
                if v:
                    for tick,src,n,dz,dv,gap in v['history']:
                        val=max(gap/.05+max(0.,dz/.0015),dv/.28)
                        past=.6*past+.4*val
                        test={'time':tick*.002>=v['start']+.020,'pd9':gap>.05,
                          'kinematic':dz>.0015 or dv>.28,'force_motion':val>1.,'history':past>1.}[scheme]
                        if test:decisions.append(src)
                key=scheme+'/'+m['profile'];c=diagnostics[key]
                timely=bool(decisions and m['effect']is not None and decisions[0]*.002>m['effect'])
                c['event' if event else 'normal']+=1
                c['timely']+=int(timely);c['false']+=int(not event and bool(decisions))
                if scheme=='force_motion':
                    wrong+=int(not event and bool(decisions))
                    if timely and d['family']!='U':
                        hit+=1;witness.add(d['parent'])
    return dict(passed=normal>=240 and wrong<=.05*normal and len(witness)>=12,normal=normal,wrong=wrong,
                hits=hit,timely_parents=len(witness),methods={k:dict(v) for k,v in diagnostics.items()})

def feedback(data):
    counts=defaultdict(Counter);causes=Counter()
    for k,d in data:
        arms=d['arms']
        for i in range(0,len(arms),3):
            f,s,m=arms[i:i+3];z=counts[str(m['delay'])]
            z['groups']+=1
            if not all(a['selection']for a in (f,s,m)):z['no_decision']+=1;continue
            causes[m['selection']['why']]+=1
            if any(a['stop'] not in (None,'physical_fall/nonfoot')for a in (f,s,m)):
                z['technical']+=1;continue
            z['different']+=int(m['ctrl_hash']!=s['ctrl_hash'])
            z['rescued']+=int(not s['success']and m.get('recovered')and m['success']or 0)
            z['new_loss']+=int(s['success']and not m['success'])
            z['physical_failures']+=int(not s['success'])
            z['win']+=int(loss(m)+.005<loss(s));z['loss']+=int(loss(s)+.005<loss(m))
    v=counts['-1']
    return dict(passed=bool(v['different'] and v['win']>v['loss'] and v['rescued']>=v['new_loss'] and not v['technical']),
       timing={k:dict(v)for k,v in counts.items()},causes=dict(causes))
def joint(data):
    by=defaultdict(list)
    for k,d in data:
        if d['arms']:by[d['family']].append([-loss(a)for a in d['arms']])
    effect={}
    for f,v in by.items():
        a,b,c,d=np.array(v).mean(axis=0)
        effect[f]=dict(interaction=float(d-c-b+a),net=float(d-max(a,b)))
    return dict(effects=effect,passed=all(len(by[s])==24 and effect[s]['interaction']>0 and effect[s]['net']>0 for s in ('N','T','NT')))
def route(data):
    complete=[d['arms']for k,d in data if len(d['arms'])==4]
    if not complete:return dict(passed=False,count=0)
    valid=[a for a in complete if all(m['success']and m['decision_count']>=2 for m in a)]
    success=[sum(a[i]['success']for a in complete)for i in range(4)]
    if not valid:return dict(passed=False,success=success,count=0)
    means=lambda key:[mean(x[i][key]for x in valid)for i in range(4)]
    slip,rmse,rate=map(means,('slip_m','rmse','attainment'))
    best=min(range(3),key=lambda i:slip[i])
    return dict(success=success,slip=slip,rmse=rmse,rate=rate,count=len(valid),
        passed=bool(len(valid)>=36 and len(complete)==48 and success[3]>=max(success[:3])-1 and slip[3]<=.85*slip[best]
          and rmse[3]<=rmse[best]+.02 and rate[3]>=rate[best]-.05))
def reduce(s,row,out):
    if s=='07':return timing(out)
    data=results(row['needs'])
    if s=='05b':
        rows,_=j.load()
        data=results(rows[j.name('05a')]['needs'])+data
    n=sum(len(d['arms'])for _,d in data)
    bad=sum(not d.get('matched',False)for _,d in data)
    numerics=sum(m['stop']=='numerical_iteration_failure'for _,d in data for m in d['arms'])
    if s.startswith('05'):r=opportunity(s,data)
    else:r={'06':detection,'08':feedback,'09':joint,'10':route}[s](data)
    r.update(total=n,unmatched_or_no_entry=bad,numerical=numerics)
    if bad or numerics:r['passed']=False
    return r
