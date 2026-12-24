"""Recover only P14U post-processing. No simulation, fitting or selection."""
from .common import *
from . import u,b,audit
from .e import bind
from p08.v3_barrier import verify_publication

LABEL='P14F'
PREFIX='P04-dev-PX14F-'
D=W/LABEL
REG=PLAN.with_name('f.json')
SCOPE='Read the 216 frozen U controls. Rebuild missing reports, GPU diagnostics and accounting only.'
UREV='8f8f702d400d0173ee001d5f98753c1b388ab907'
USTAMP='bdc641524160750de2b508db6ddf894d8137d6e112f3580596e44c2966c82c4b'
UW=BASE/('MCP-RL-p04-'+UREV[:12])/'work/p04'
UD=UW/u.LABEL
SOURCE=u.build()
RESTORE={k for k,row in SOURCE.items() if row['kind']in ('packet','report','summary','accounting')}

def rename(k):return k.replace(u.PREFIX,PREFIX,1)
def build():
    rows={}
    for k,s in SOURCE.items():
        if k not in RESTORE:continue
        check(s['positions']==0,'no physical permissions')
        needs=[rename(d)for d in s['needs']if d in RESTORE]
        add(rows,rename(k),s['kind'],s['args'],0,needs,gpu=s['cost'][2],
            ram=3 if s['kind']=='packet' else 1,disk=1)
    check(len(rows)==15,'recovery cardinality')
    return rows
def load(write=False):return registry(sys.modules[__name__],write)
def binding():
    check(sha(u.REG)==USTAMP,'wrong U registry')
    return dict(**base_binding(),upstream=UREV,upstream_registry=USTAMP)
def verify(x):check(all(x[k]==v for k,v in binding().items()),'identity')
def upstream(k):
    p,j=verified_job(k)
    a=read(UD/'accepted'/(k+'.json'))
    check(p==UW/k and j['source']==a['source']==UREV and j['registry']==USTAMP
          and not a['blocked'] and a['id']==k and a['lease']==sha(POOL/(k+'.json'))
          and j['predecessor']==sha(UD/'boundary.json') and a['result']==sha(p/'result.json')
          and j['group']==SOURCE[k]['kind'] and j['arguments']==SOURCE[k]['args']
          and j['positions']==SOURCE[k]['positions'],'changed U receipt '+k)
    return p,j,a

def gate():
    p,j,a=upstream(u.GATE)
    check(j['proceed'] and sha(p/'summary.json')==j['summary'],'01 not accepted')
    verify_publication(u.GATE,UREV,a['lease'])

def await_inputs(report):
    gate()
    state=read(UD/'status.json')
    check(state['source']==UREV and state['registry']==USTAMP,'source')
    tasks=state['tasks']
    check(set(tasks)==set(SOURCE) and {k for k,t in tasks.items() if t['stage']!='done'}==RESTORE,
          'different failed set')
    for k in RESTORE:
        t=tasks[k]
        if t['stage']=='error':
            j=read(UW/k/'result.json')
            check(j['id']==k and j['status']=='technical_error' and sha(UW/k/'result.json')==t['result']
                  and str(UW/u.GATE/'control.json') in j['error'],'unexpected error')
        else:check(t['stage']=='blocked','upstream still running')
    check(sum(SOURCE[k]['positions']for k in tasks if k not in RESTORE)==1866,'U coverage')

def run(out,row,rev):
    gate()
    old=row['cmd'][-1].replace(PREFIX,u.PREFIX,1)
    check(old in RESTORE and SOURCE[old]['kind']==row['kind'],'non-postprocessing work')
    task=SOURCE[old]
    kind=row['kind']
    if kind=='accounting':
        items={}
        for k in task['needs']:
            if k in RESTORE:
                p,j=verified_job(rename(k))
                check(p.parent==W and j['source']==rev,'changed F profile')
            else:p,j,_=upstream(k)
            info=read(p/'memory.json')
            check(info['job']==j['id'] and info['source']==j['source'],'wrong profile')
            items[k]=info
        check(len(items)==249,'accounting coverage')
        put(out/'classes.json',dict(records=items,rule=u.mem.RULE,
            note='Logical U slots. Failed or blocked post-processing is linked to the actual F replacement.'))
        return dict(status='profiled',jobs=len(items),physical=0)
    keys=b.payload(task,u.GATE)['needs']
    if kind=='summary':
        check(row['needs']==[rename(k) for k in keys],'summary coverage')
        return b.run_pilot(out,row)
    evidence={}
    for k in keys:
        p,j,a=upstream(k)
        check(j['group']=='control' and j['arguments'][0]==row['args'][0],'non-control input')
        evidence[k]=dict(result=a['result'],lease=a['lease'],contrasts=j.get('contrasts'))
    put(out/'inputs.json',dict(upstream=UREV,gate=u.GATE,records=evidence))
    record=bind(audit.record,W=UW)
    if kind=='packet':return bind(audit.packets,W=UW,record=record)(out,keys)
    check(kind=='report','unknown post-processing kind')
    return bind(audit.report,W=UW,record=record)(out,row['args'][0],keys)
