"""Mechanism diagnostics on the first complete, fixed blocks. Never read a held-out deployment."""
from .common import BASE, POOL, read, sha, check
from .motion_export import SOURCES, OUT, write
from . import j2, motion_stats as stats
import importlib
import numpy as np
from collections import Counter, defaultdict


# Taking the first two W4 randomized 4x4 blocks, the first 16 independent
# parents for each other trial. Do not change these after observing outcomes.
STARTS={'w4':(14400,32,108),'l4':(14768,16,78),'g4':(14832,16,72),'e5':(14720,16,48)}


class Opening:
    def __init__(self,name):
        self.lane=name
        self.m=m=importlib.import_module('p14.'+name)
        self.rev=rev=SOURCES[name]
        self.w=BASE/('MCP-RL-p04-'+rev[:12])/'work/p04'
        self.folder=self.w/m.LABEL
        self.doc=doc=read(self.folder/'status.json')
        check(doc['source']==rev and doc['registry']==sha(m.REG) and
              set(m.load()[0])==set(doc['tasks']),'identity')
        self.done={k for k,v in doc['tasks'].items() if v['stage']=='done'}

    def get(self,k):
        check(k in self.done,'not finished '+k)
        p=read(self.folder/'accepted'/(k+'.json'))
        check(p['source']==self.rev and p['result']==sha(self.w/k/'result.json')
              and p['lease']==sha(POOL/(k+'.json')),'receipt')
        return j2.signed(self.w,self.rev,k)

    def data(self):
        m=self.m
        start,n,size=STARTS[self.lane]
        seen=set()
        for i in range(start,start+n):
            t=self.get(m.entry(i))
            check(t['entered'] and t['parent']==i and t['state']not in seen and
                  t['state']==sha(self.w/m.entry(i)/'integration.npz'),'entry state')
            seen.add(t['state'])
            jobs=[m.job(i)] if self.lane=='e5' else [m.job(i,j) for j in
                 (range(3) if self.lane=='w4' else m.parts(i))]
            rows=[];sources=[]
            for job in jobs:
                group=self.get(job)
                check(group['parent']==i and group['entered'] and group['physical']==len(group['rows']),'physical')
                root=self.w/job
                sources.append(dict(lane=self.lane,parent=i,commit=self.rev,state=t['state'],job=job,
                    lease=sha(POOL/(job+'.json')),acceptance=sha(self.folder/'accepted'/(job+'.json')),
                    record=sha(root/'data.json'),n=group['physical']))
                for r in group['rows']:
                    check(r['parent']==i and r['qualified']==(r['success'] and
                        r['unverified_lifts']==0 and r['rmse']<=r['speed']*.1),'strict')
                    for suffix,col in [('.npz','trajectory_sha256'),('-pd.npz','pd_sha'),('-axis.npz','projection_sha'),
                                       ('-estimate.npz','estimate_sha256')]:
                        if col in r:check(sha(root/(r['key']+suffix))==r[col],'runtime digest')
                    rows.append(dict(stats.enrich(r),lane=self.lane))
            check(len({r['input_sha']for r in rows})==1 and len(rows)==size,'complete parent')
            check(len({(r['clock'],r['profile'],r['variant'])for r in rows})==size,'unique panel')
            yield rows,sources


FIELDS=['rmse','slip_m','per_m','energy_per_m','projection_fraction','joint_margin','mismatch',
        'max_wait_ms','base_rp_rate','tilt_sd_deg','torque_start_rmse','rms_requested_Nm','rms_revised_Nm',
        'applied_force','applied_velocity','vxy_rmse','force_rmse']


def contrast(key,p0,p1):
    """Same parent, same assigned surface and different interventions. Keep early stops."""
    def get(tup):
        d={(r['parent'],r['profile']):r for r in tup}
        check(len(d)==len(tup) and len(d)>0,'unpaired')
        return d
    u,v=get(p0),get(p1)
    check(set(u)==set(v),'unbalanced comparison')
    pairs=[(u[h],v[h])for h in sorted(u)]
    check(all(a['input_sha']==b['input_sha'] and a['speed']==b['speed']for a,b in pairs),'different start')
    win=sum(b['qualified'] and not a['qualified'] for a,b in pairs)
    loss=sum(a['qualified'] and not b['qualified'] for a,b in pairs)
    common=[(a,b)for a,b in pairs if a['completed'] and b['completed']]
    unit=defaultdict(list)
    for a,b in pairs:
        unit[a['parent']].append(int(b['qualified'])-int(a['qualified']))
    d=np.array([np.mean(w)for w in unit.values()])
    check(np.isclose(d.mean(),(win-loss)/len(pairs),atol=1.e-12),'parent balance')
    r=dict(**key,n=len(pairs),parents=len(unit),baseline_pass=sum(a['qualified'] for a,b in pairs),
           intervention_pass=sum(b['qualified'] for a,b in pairs),gains=win,losses=loss,common_complete=len(common),
           same_commands=sum(a['ctrl_hash']==b['ctrl_hash']for a,b in pairs),positive_parents=int((d>0).sum()),
           negative_parents=int((d<0).sum()),strict_pp=100.*float(d.mean()))
    for label,idx in [('gained',0),('lost',1)]:
        failed=[q[idx]for q in pairs if q[1-idx]['qualified'] and not q[idx]['qualified']]
        r[label+'_joint']=sum(q['failure_joint']for q in failed)
        r[label+'_trunk_or_nonfoot']=sum(q['failure_body']for q in failed)
        r[label+'_other_stop']=sum(not q['completed'] and not q['failure_body'] and
                                  not q['failure_joint']for q in failed)
        r[label+'_finished']=sum(q['completed']for q in failed)
        r[label+'_before_surface_record']=sum(q['before_exposure']for q in failed)
        check(sum(r[label+'_'+suffix]for suffix in ['joint','trunk_or_nonfoot','other_stop','finished'])
              ==(loss if idx else win),'discordant decomposition')
    for f in FIELDS:
        if common and all(a.get(f)is not None and b.get(f)is not None for a,b in common):
            left,right=np.array([(a[f],b[f])for a,b in common],dtype=float).T
            check(np.isfinite(left).all()and np.isfinite(right).all(),'finite response')
            r[f+'_base_median']=float(np.median(left))
            r[f+'_intervention_median']=float(np.median(right))
            r[f+'_delta_median']=float(np.median(right-left))
    return r

def views(rows):
    yield 'all',rows
    for f in ['speed','profile']:
        for v in sorted({r[f]for r in rows}):
            yield f+'='+str(v),[r for r in rows if r[f]==v]


def compare(lane,rows):
    for split,subset in views(rows):
        g=defaultdict(list)
        for r in subset:g[(r['clock'],r['variant'])].append(r)
        for clock,variant in sorted(g):
            if clock!='clean' and ('clean',variant) in g:
                base='fifo' if clock=='band_fifo' and ('fifo',variant) in g else 'clean'
                yield contrast(dict(lane=lane,split=split,change='clock',held=variant,baseline=base,intervention=clock),
                               g[base,variant],g[clock,variant])
            for base in {'w4':['short'],'e5':['shadow'],'l4':['raw'],
                         'g4':['compact_0' if variant.startswith('compact')else 'period_0']}[lane]:
                if variant==base:continue
                yield contrast(dict(lane=lane,split=split,change='program',held=clock,baseline=base,intervention=variant),
                               g[clock,base],g[clock,variant])


def counts(lane,rows):
    for split,ss in views(rows):
        bins=defaultdict(list)
        for r in ss:bins[(r['clock'],r['variant'])].append(r)
        for (clock,act),q in sorted(bins.items()):
            yield dict(lane=lane,split=split,clock=clock,program=act,n=len(q),
                       parents=len({v['parent']for v in q}),strict=sum(v['qualified']for v in q),
                       completed=sum(v['completed']for v in q),success=sum(v['success']for v in q),
                       release_errors=sum(v['unverified_lifts']for v in q),
                       strict_with_slip_cap_3cm_per_m=sum(v['strict_3cm']for v in q),
                       numerical_rejects=sum(not v['numerical_ok']for v in q))


def factorial(rows):
    order=['short','swing','overlap','period']
    for split,ss in views(rows):
        for clock in ['clean','fifo']:
            groups=defaultdict(dict)
            for r in ss:
                if r['clock']==clock and r['variant'] in order:
                    groups[r['parent'],r['profile']][r['variant']]=r
            for metric in ['qualified','completed','rmse','slip_m','base_rp_rate','mismatch','projection_fraction']:
                x=[]
                for arms in groups.values():
                    check(set(arms)==set(order),'factorial coverage')
                    if metric not in ('qualified','completed')and not all(r['completed']for r in arms.values()):continue
                    x.append([arms[a][metric]for a in order])
                if not x:continue
                a,b,c,d=np.asarray(x,dtype=float).mean(0)
                yield dict(split=split,clock=clock,metric=metric,assigned=len(groups),counted=len(x),short=a,
                    swing=b,overlap=c,period=d,swing_effect=((b-a)+(d-c))/2,
                    overlap_effect=((c-a)+(d-b))/2,interaction=d-b-c+a)


def main():
    counter=[];paired=[];sources=[];fac=[]
    for lane in STARTS:
        rows=[]
        for r,p in Opening(lane).data():
            rows+=r;sources+=p
        counter+=list(counts(lane,rows));paired+=list(compare(lane,rows))
        if lane=='w4':fac=list(factorial(rows))
        print(lane,len(rows),len(paired),len(sources),flush=True)
    check(sum(r['n']for r in sources)==6624 and
          len({r['state']for r in sources})==80,'fixed prefix')
    write('opening/sources.csv',sources)
    write('opening/counts.csv',counter)
    write('opening/pairs.csv',paired)
    write('opening/factors.csv',fac)


if __name__=='__main__':main()
