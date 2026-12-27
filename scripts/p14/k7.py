"""K7. One compiled observer on nine previously examined Go2 logs. Fixed external data and clocks."""
from .common import *
from . import k7_replay as rec,k5,k6,observer_bound as prior,motion_stats as stats,s
import numpy as np
from collections import defaultdict

LABEL='P14K7';D=W/LABEL;PREFIX='P04-dev-PX14K7-';GPU=False
PLAN=rec.PLAN;REG=PLAN.with_name('k7.json');CFG=rec.CFG;SCOPE=CFG['scope']
IDS=CFG['records'];END=PREFIX+'summary'


def job(i):return PREFIX+'observer-'+str(i)


def build():
    r={}
    for i in IDS:add(r,job(i),'report',['record',i],0,ram=4,disk=3)
    add(r,END,'summary',['summary'],0,list(r),ram=2,disk=1)
    return r


def load(write=False):return registry(sys.modules[__name__],write)


def binding():
    return dict(protocol=sha(PLAN),K5=CFG['K5'],K6=CFG['K6'],K6_registry=sha(k6.REG),M=sha(k5.motion_library()),
         original=k5.binding(),lib=sha(rec.LIB),observer=sha(ROOT/'scripts/p14/k7_pair.hpp'))


def verify(t):check(t==dict(t,**binding()),'K7 identity')


def await_inputs(t):
    from .motion_export import SOURCES
    check(t['K5']==SOURCES['k5']==k6.CFG['K5']and t['K6']==SOURCES['k6'],'reference versions')
    check(IDS==k5.IDS and t['original']['lib']==read(k6.UP/k5.LABEL/'boundary.json')['lib'],'old sensor')
    b=read(BASE/('MCP-RL-p04-'+t['K6'][:12])/'work/p04/P14K6/boundary.json')
    check(b['source']==t['K6']and b['original']==t['original']and b['registry']==t['K6_registry'],'original raw')
    check(len(list(rec.variants(True)))+6*len(list(rec.variants(False)))==41,'readout count')
    k6.accepted(7)
    for i in IDS:check(prior.external(i)['trial']==i,'signed prior')


def priority(r):return r['args']
def admit(row,active,tasks,rows):return len(active)<int(os.environ.get('P14_CPU_WORKERS','2'))


def measure(out,i):
    q=prior.external(i)
    d=rec.k.go.read_trial(rec.k.g2.RAW,i,out,handler=lambda bag:rec.evaluate(bag,i,q,out))
    check(all(d[k]==q[k]for k in ['bytes','path','crc32']),'raw reference')
    return dict(trial=i,role=q['role'],gait=q['gait'],terrain=q['terrain'],route=q['route'],base_sha=q['windows'],**d)


def targets(d):
    return {(a['phase_ns'],a['case'],a['ticks'],a['method']):a for a in d['metrics']}


def combine(data):
    check([r['trial']for r in data]==IDS,'all recordings')
    by=defaultdict(dict);seals=[]
    for v in data:
        i=v['trial'];q=prior.external(i)
        check(v['base_sha']==q['windows']and q['crc32']==v['crc32'],'same reference')
        baseline=targets(q)
        new=targets(v)
        check(len(new)==82 and not set(new).intersection(baseline),'unique outputs')
        seals.append([i,v['base_sha'],v['added']])
        for key,row in baseline.items():
            if i!=1 and row['valid']:by[key][i]=row
        for (phase,case,ticks,name),r in new.items():
            check(r['valid']==baseline[(phase,case,ticks,'right')]['valid'],'same paired eligibility')
            if i!=1 and r['valid']:by[phase,case,ticks,name][i]=r
    contrasts=[];groups=[]
    keys=['rmse','heading_vector_rmse','vertical_rmse','mae','p95']
    for (p,c,n,name),rows in sorted(by.items()):
        ids=IDS[1:]if n==100 else [i for i in IDS[1:]if i!=7]
        check(sorted(rows)==ids,'conditional coverage')
        t=dict(phase_ns=p,case=c,ticks=n,method=name,records=len(ids),
               windows=sum(r['valid']for r in rows.values()))
        for k in keys:
            values=np.array([r[k]for r in rows.values()])
            t[k]=float(values.mean());t[k+'_median']=float(np.median(values));t[k+'_worst']=float(values.max())
        groups.append(t)
        if name==rec.primary:continue
        for k in keys:
            primary=by[p,c,n,rec.primary]
            change={i:[primary[i][k]-rows[i][k]]for i in ids}
            item=stats.paired_values(change,len(ids),k,rec.primary,name,str(n),'same recordings')
            contrasts.append(dict(item,phase_ns=p,case=c,ticks=n))
    return dict(groups=groups,contrasts=contrasts,original_and_extra=seals,main=rec.primary,
                formal=False,simulation=False,hardware_run=False,credit=CFG['credit'],source=CFG['source'])


def run(out,row,rev):
    if row['kind']=='report':obj=measure(out,row['args'][1])
    else:obj=combine([s.get(job(i))for i in IDS])
    put(out/'data.json',obj)
    return dict(status='measured',positions=0,physical=0,digest=sha(out/'data.json'))
