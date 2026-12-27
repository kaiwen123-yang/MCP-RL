"""Recover missing K5 record-level output under exactly the original Vicon exclusion rules."""
from .common import *
from . import k5 as old, k5_replay as k, s, j2
from p09.reward import scoped
import numpy as np, types

PLAN=ROOT/'experiments/terrain_memory/p14/k6-protocol.json'
CFG=read(PLAN);REG=PLAN.with_name('k6.json')
SCOPE=CFG['scope'];D=W/'P14K6';LABEL='P14K6';GPU=False
PREFIX='P04-dev-PX14K6-'
REPAIR=PREFIX+'recover-7';END=PREFIX+'summary'
ID=CFG['trial']
UP=BASE/('MCP-RL-p04-'+CFG['K5'][:12])/'work/p04'


def build():
    r={}
    add(r,REPAIR,'report',['repair',ID],0,ram=4,disk=3)
    add(r,END,'summary',['summary'],0,[REPAIR],ram=2,disk=1)
    return r


def load(write=False):return registry(sys.modules[__name__],write)
def binding():return dict(protocol=sha(PLAN),original=old.binding(),K5=CFG['K5'],K5_registry=sha(old.REG))
def verify(t):check(t==dict(t,**binding()),'K6 source')


def accepted(i):
    key=old.job(i)
    p=read(UP/old.LABEL/'accepted'/(key+'.json'))
    summary=UP/key/'result.json'
    check(p['source']==CFG['K5']and p['id']==key and p['result']==sha(summary)
          and p['lease']==sha(POOL/(key+'.json')),'accepted K5')
    result=read(summary)
    check(result['id']==key and result['source']==CFG['K5'] and result['arguments']==['external',i],'assignment')
    if i==ID:
        check(result['blocked'] and 'ValueError: no Vicon targets'in result['error'],'specific failure')
    else:check(not result['blocked'],'unrelated error')
    return {k:p[k]for k in ['source','id','lease','result']}


def await_inputs(t):
    old.await_inputs(t['original'])
    v=read(UP/old.LABEL/'boundary.json')
    check(v['source']==t['K5']and v['registry']==t['K5_registry']and all(v[k]==s for k,s in t['original'].items()),'sensor identity')
    check(ID==7 and old.CFG['windows_ticks']==[CFG['primary_ticks'],CFG['secondary_ticks']]==[100,1000],'frozen windows')
    accepted(ID)


def admit(row,active,tasks,rows):
    return row['kind']!='summary'or all((UP/old.LABEL/'accepted'/(old.job(i)+'.json')).exists() for i in old.IDS)


def outcomes(clock,x,vel,reference,win,case,phase):
    # All nonempty outcomes must go through the exact original implementation.
    try:return k.outcomes(clock,x,vel,reference,win,case,phase)
    except ValueError as err:
        if str(err)!='no Vicon targets':raise
    starts,ok,target,pred=k.score(clock,vel,reference,win)
    check(win==CFG['secondary_ticks']and len(starts)>0 and not np.any(ok),'secondary complete-window gap')
    empty=dict.fromkeys(['marker_mps','estimate_mps','rmse','mae','p95','bias','max_error','vertical_rmse','heading_vector_rmse'])
    rows=[dict(case=case,phase_ns=phase,ticks=win,method=name,candidates=len(ok),valid=0,invalid=len(ok),
               tail_s=(len(clock)-1-starts[-1]-win)*.002,**empty) for name in vel]
    traces={}
    if case=='as_recorded'and phase==0:
        traces={name:np.empty((0,4)) for name in vel}
        traces['observed']=np.empty((0,5))
    return rows,traces


def coverage(t,v,clock,window):
    starts=np.arange(500,len(clock)-window,window)
    j=np.searchsorted(t,clock,side='left')
    hi=np.clip(j,1,len(t)-1);lo=hi-1
    gap=t[hi]-t[lo]
    x={ 'no_bracket':(j==0)|(j>=len(t)), 'gap':(gap<=0)|(gap*1.e-6>25.),
        'jump':np.linalg.norm(v[hi,:3]-v[lo,:3],axis=1)>80.}
    x['nonfinite']=~(np.isfinite(v[lo]).all(1)&np.isfinite(v[hi]).all(1))
    x['quaternion']=np.logical_or.reduce([~(abs(np.linalg.norm(v[i,3:7],axis=1)-1.)<.05)for i in [hi,lo]])
    x['any_invalid']=np.logical_or.reduce(list(x.values()))
    check(np.array_equal(~x['any_invalid'],k.truth(t,v,clock)[1]),'window mask')
    result=dict(ticks=window,candidates=len(starts))
    for tag,z in x.items():
        cs=np.r_[0,np.cumsum(z)]
        result[tag]=int(np.sum(cs[starts+window+1]-cs[starts]>0))
    result['valid']=len(starts)-result['any_invalid']
    return result


def repair(out):
    def analyze(bag,cfg):
        meta,items=scoped(k.analyze,outcomes=outcomes)(bag,cfg)
        meta['reasons']=[]
        for phase in cfg['phase_ns']:
            clock=k.sample(bag[1:],phase)[0]
            for n in cfg['windows_ticks']:
                r=coverage(*bag[0],clock,n)
                subset=[d for d in meta['metrics']if d['ticks']==n and d['phase_ns']==phase]
                check(subset and all(d['valid']==r['valid']and d['candidates']==r['candidates']for d in subset),'common eligibility')
                meta['reasons'].append(dict(r,phase_ns=phase))
        return meta,items
    return scoped(old.evaluate,sensor=types.SimpleNamespace(analyze=analyze))(out,ID)


def prior(i):
    accepted(i)
    rec=j2.signed(UP,CFG['K5'],old.job(i))
    check(rec['trial']==i and rec['windows']==sha(UP/old.job(i)/'windows.npz'),'unchanged data')
    return rec


def combine(bag):
    check([r['trial']for r in bag]==old.IDS,'all records')
    outcome={};all_means=[];all_tests=[]
    for win in old.CFG['windows_ticks']:
        working=[];ids=[]
        for q in bag:
            rows=[r for r in q['metrics']if r['ticks']==win]
            eligible=[r for r in rows if r['phase_ns']==0 and r['case']=='as_recorded']
            check(len(eligible)==20 and len({a['valid']for a in eligible})==1,'equal trials')
            if eligible[0]['valid']>0:
                working.append(dict(q,metrics=rows))
                ids.append(q['trial'])
        check(ids==([i for i in old.IDS if i!=ID] if win==1000 else old.IDS),'coverage')
        table=scoped(old.combine,IDS=ids,CFG=dict(old.CFG,windows_ticks=[win]))(working)
        if win==100:outcome=table.copy()
        for q in table['contrasts']:q.update(condition='recordings '+','.join(str(i)for i in ids[1:]))
        all_means+=table['methods'];all_tests+=table['contrasts']
    return dict(outcome,methods=all_means,contrasts=all_tests,
        eligible_by_horizon={'100':old.IDS[1:],'1000':[i for i in old.IDS[1:]if i!=ID]},
        source_receipts=[accepted(i)for i in old.IDS],recovery=ID,upstream=CFG['K5'])


def run(out,row,rev):
    if row['kind']=='report':obj=repair(out)
    else:obj=combine([prior(i)if i!=ID else s.get(REPAIR)for i in old.IDS])
    put(out/'data.json',obj)
    return dict(status='measured',physical=0,positions=0,digest=sha(out/'data.json'))
